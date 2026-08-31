from __future__ import annotations

import json
from pathlib import Path
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.models.base import BaseModel


_SAMPLE_IDS = ("sample-0", "sample-1", "sample-2", "sample-3")


def _canonical_batch(sample_ids: list[str]) -> dict[str, object]:
    return {
        "meta": {"sample_id": sample_ids},
        "sensors": {},
        "ego": {},
        "navigation": {},
        "features": {},
        "targets": {
            "planning": [
                {
                    "trajectory": [[float(sample_id.rsplit("-", 1)[1]), 0.0]],
                    "interval_seconds": 0.5,
                    "coordinate_system": "x_forward_y_left_z_up",
                    "representation": "absolute",
                }
                for sample_id in sample_ids
            ]
        },
    }


class _DistributedDataset:
    sample_ids = _SAMPLE_IDS

    def __len__(self):
        return len(self.sample_ids)


class _DistributedLoader:
    dataset = _DistributedDataset()

    def __init__(self, rank: int) -> None:
        self.rank = rank

    def __iter__(self):
        yield _canonical_batch(list(_SAMPLE_IDS[self.rank :: 2]))


class _DistributedPredictionModel(BaseModel):
    def forward(self, batch):
        return [
            {
                "planning": {
                    "trajectory": [[float(sample_id.rsplit("-", 1)[1]), 0.0]],
                    "interval_seconds": 0.5,
                    "coordinate_system": "x_forward_y_left_z_up",
                    "representation": "absolute",
                }
            }
            for sample_id in batch["meta"]["sample_id"]
        ]


def _distributed_prediction_worker(
    rank: int,
    port: int,
    output_root: str,
    result_queue,
) -> None:
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=2,
        )
        context = DistributedContext(
            enabled=True,
            rank=rank,
            world_size=2,
            local_rank=rank,
            device=torch.device("cpu"),
            backend="gloo",
        )
        rank_output = Path(output_root) / f"rank-{rank}"
        trainer = BaseTrainer(
            {"MODEL": {"NAME": "DistributedPrediction"}},
            model_class=_DistributedPredictionModel,
            eval_loader=_DistributedLoader(rank),
            distributed=context,
        )
        summary = trainer.predict(
            output_dir=rank_output,
            collect_ground_truth=True,
        )
        result_queue.put(
            {
                "rank": rank,
                "sample_count": summary.sample_count,
                "path": str(summary.predictions_path),
                "exists": summary.predictions_path.exists(),
                "ground_truth_ids": [
                    sample["meta"]["sample_id"]
                    for sample in (summary.ground_truth_samples or ())
                ],
            }
        )
    except Exception as exc:
        result_queue.put({"rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="PyTorch Gloo distributed backend is unavailable",
)
def test_two_rank_gloo_gathers_orders_and_only_main_writes(tmp_path):
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_tcp_port()
    processes = [
        context.Process(
            target=_distributed_prediction_worker,
            args=(rank, port, str(tmp_path), queue),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        assert process.exitcode == 0

    results = sorted((queue.get(timeout=5) for _ in range(2)), key=lambda item: item["rank"])
    assert not [result for result in results if "error" in result]
    assert results[0]["sample_count"] == 4
    assert results[0]["exists"] is True
    assert results[0]["ground_truth_ids"] == list(_SAMPLE_IDS)
    assert results[1]["sample_count"] == 0
    assert results[1]["exists"] is False
    assert results[1]["ground_truth_ids"] == []

    lines = (tmp_path / "rank-0" / "predictions.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    records = [json.loads(line) for line in lines]
    assert [record["sample_id"] for record in records] == list(_SAMPLE_IDS)
    assert len({record["sample_id"] for record in records}) == len(_SAMPLE_IDS)
    assert not (tmp_path / "rank-1" / "predictions.jsonl").exists()
