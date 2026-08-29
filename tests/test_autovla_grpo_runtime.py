from __future__ import annotations

import importlib
import queue
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.models.autovla.trainer import AutoVLATrainer


def _entry():
    return importlib.import_module("cwmdrivevla.models.autovla.autovla")


def _config(stage: str) -> dict[str, Any]:
    return {
        "MODEL": {
            "NAME": "AutoVLA",
            "STAGE": stage,
            "INTERVAL_SECONDS": 0.5,
            "COORDINATE_SYSTEM": "x_forward_y_left_z_up",
        },
        "TRAINER": {"AMP": False, "MODEL_DTYPE": "float32"},
    }


def _official() -> dict[str, Any]:
    return {"training": {"accumulate_grad_batches": 1}}


class _BridgeNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.calls: list[dict[str, torch.Tensor]] = []
        self.gathered: torch.Tensor | None = None

    def training_step(self, batch):
        self.calls.append(batch)
        self.gathered = self.all_gather(batch["value"])
        self.log("synced", batch["value"].mean(), sync_dist=True, prog_bar=True)
        self.log("local", batch["value"].mean(), sync_dist=False)
        loss = self.weight * batch["value"].mean()
        return {"loss": loss, "native_scalar": batch["value"].mean() + 10.0}

    def configure_optimizers(self):
        return torch.optim.SGD([self.weight], lr=0.1)


def _model(stage: str, native: torch.nn.Module, context: DistributedContext):
    entry = _entry()
    return entry.AutoVLAModel(
        _config(stage),
        native_module=native,
        inference_core=native,
        official_config=_official(),
        distributed=context,
    )


def test_one_rank_sft_bridge_preserves_gather_shape_dtype_device_and_logs():
    native = _BridgeNative()
    context = DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)
    model = _model("sft", native, context)
    model.train()
    value = torch.tensor([3.0, 5.0], dtype=torch.float64)

    output = model({"value": value})
    result = model.get_loss(output, {"value": value})

    assert native.calls == [{"value": value}]
    assert native.gathered is not None
    assert native.gathered.shape == value.shape
    assert native.gathered.dtype == value.dtype
    assert native.gathered.device == value.device
    assert torch.equal(native.gathered, value)
    assert result.loss == 8.0
    assert set(result.metrics) == {"synced", "local", "native_scalar"}
    assert result.metrics["synced"] == 4.0
    assert result.metrics["local"] == 4.0
    assert result.metrics["native_scalar"] == 14.0
    assert all(not metric.requires_grad for metric in result.metrics.values())


def test_full_one_rank_grpo_training_fails_before_native_unbiased_std():
    native = _BridgeNative()
    context = DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)
    model = _model("grpo", native, context)
    model.train()

    with pytest.raises(ValueError, match="GRPO.*two ranks.*unbiased"):
        model({"value": torch.tensor([1.0])})

    assert native.calls == []
    value = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    gathered = model.lightning_all_gather(value)
    assert gathered.shape == value.shape
    assert gathered.dtype == value.dtype
    assert gathered.device == value.device


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _disabled_one_rank_backend_worker(port: int, result_queue) -> None:
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        context = DistributedContext(
            False, 0, 1, 0, torch.device("cpu"), "nccl"
        )
        model = _model("sft", _BridgeNative(), context)
        mismatch = None
        try:
            model.lightning_all_gather(torch.tensor([1.0]))
        except Exception as exc:  # exercised in a child process
            mismatch = f"{type(exc).__name__}: {exc}"
        result_queue.put({"mismatch": mismatch})
    except Exception as exc:
        result_queue.put({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="PyTorch Gloo distributed backend is unavailable",
)
def test_disabled_one_rank_context_rejects_live_backend_mismatch():
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_disabled_one_rank_backend_worker,
        args=(_free_tcp_port(), result_queue),
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    assert process.exitcode == 0
    try:
        result = result_queue.get(timeout=5)
    except queue.Empty as exc:
        raise AssertionError(
            "one-rank AutoVLA backend worker produced no result"
        ) from exc
    assert "error" not in result, result.get("error")
    assert result["mismatch"] is not None, (
        "disabled one-rank context accepted live Gloo with declared NCCL"
    )
    assert result["mismatch"].startswith("RuntimeError:")
    assert "backend" in result["mismatch"]
    assert "gloo" in result["mismatch"]
    assert "nccl" in result["mismatch"]


def _two_rank_worker(rank: int, port: int, result_queue) -> None:
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=2,
        )
        context = DistributedContext(
            True, rank, 2, rank, torch.device("cpu"), "gloo"
        )
        native = _BridgeNative()
        model = _model("grpo", native, context)
        value = torch.tensor([float(rank + 1)], dtype=torch.float64)
        trainer = AutoVLATrainer(
            _config("grpo"),
            model=model,
            processor=BaseProcessor({}),
            train_loader=[{"value": value}],
            distributed=context,
        )
        summary = trainer.train(epochs=1)

        wrong = DistributedContext(
            True, 1 - rank, 2, rank, torch.device("cpu"), "gloo"
        )
        wrong_model = _model("sft", _BridgeNative(), wrong)
        wrong_model.train()
        mismatch = None
        try:
            wrong_model({"value": value})
        except Exception as exc:  # exercised in a child process
            mismatch = f"{type(exc).__name__}: {exc}"

        result_queue.put(
            {
                "rank": rank,
                "gathered": native.gathered.detach().cpu().tolist(),
                "gathered_shape": list(native.gathered.shape),
                "gathered_dtype": str(native.gathered.dtype),
                "synced": float(model._logged_metrics["synced"]),
                "local": float(model._logged_metrics["local"]),
                "native_calls": len(native.calls),
                "global_step": trainer.global_step,
                "mean_loss": summary.mean_loss,
                "weight": float(native.weight.detach()),
                "mismatch": mismatch,
            }
        )
    except Exception as exc:
        result_queue.put({"rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="PyTorch Gloo distributed backend is unavailable",
)
def test_two_rank_gloo_bridge_stacks_in_rank_order_and_mean_reduces_logs():
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    port = _free_tcp_port()
    processes = [
        context.Process(target=_two_rank_worker, args=(rank, port, result_queue))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=45)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        assert process.exitcode == 0

    results = []
    for _ in range(2):
        try:
            results.append(result_queue.get(timeout=5))
        except queue.Empty as exc:
            raise AssertionError("two-rank AutoVLA worker produced no result") from exc
    results.sort(key=lambda item: item["rank"])
    assert not [item for item in results if "error" in item]
    for item in results:
        assert item["gathered"] == [[1.0], [2.0]]
        assert item["gathered_shape"] == [2, 1]
        assert item["gathered_dtype"] == "torch.float64"
        assert item["synced"] == pytest.approx(1.5)
        assert item["native_calls"] == 1
        assert item["global_step"] == 1
        assert item["mean_loss"] == pytest.approx(3.0)
        assert item["weight"] == pytest.approx(1.9)
        assert item["mismatch"].startswith("RuntimeError:")
        assert "rank/world size" in item["mismatch"]
    assert [item["local"] for item in results] == [1.0, 2.0]
