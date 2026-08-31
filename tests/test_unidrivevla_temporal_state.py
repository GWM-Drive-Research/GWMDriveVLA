from __future__ import annotations

import importlib
from pathlib import Path
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _entry():
    try:
        return importlib.import_module("cwmdrivevla.models.unidrivevla.unidrivevla")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Task7 same-name entry is missing: {exc}")


class _Bank(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.resets = 0
        self.cache = ["state"]

    def reset(self):
        self.resets += 1
        self.cache = []


class _Decoder(torch.nn.Module):
    def __init__(self, *, bench2drive=False):
        super().__init__()
        self.det_instance_bank = _Bank()
        self.map_instance_bank = _Bank()
        self.ego_instance_bank = _Bank()
        if bench2drive:
            self.det_instance_bank_list = [self.det_instance_bank, _Bank()]
            self.map_instance_bank_list = [self.map_instance_bank]
            self.ego_instance_bank_list = [self.ego_instance_bank, _Bank()]
            self.run_step = 9
            self._stage1_cache = {"stale": True}
            self.is_init_bank_list = True


class _Native(torch.nn.Module):
    def __init__(self, *, bench2drive=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.planning_head = torch.nn.Module()
        self.planning_head.unified_decoder = _Decoder(bench2drive=bench2drive)
        self.instance_bank = None
        self.calls = 0
        self.fail_next = False

    def forward(self, *, return_loss, **batch):
        self.calls += 1
        decoder = self.planning_head.unified_decoder
        for name in ("det_instance_bank", "map_instance_bank", "ego_instance_bank"):
            getattr(decoder, name).cache.append("forward-state")
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("native forward failed after touching temporal cache")
        if return_loss:
            return {"planning.loss": self.weight.square()}
        return [
            {"img_bbox": {"final_planning": torch.zeros(1, 2)}}
            for _ in batch["img_metas"]
        ]


def _model(*, flavor="nuscenes"):
    native = _Native(bench2drive=flavor == "bench2drive")
    model = _entry().UniDriveVLAModel(
        {
            "RUN": {"MODE": "inference"},
            "DATA": {"NAME": "NuScenesDataset", "TASKS": {"planning": {}}},
            "MODEL": {
                "NAME": "UniDriveVLA",
                "FLAVOR": flavor,
                "INTERVAL_SECONDS": 0.5,
            },
        },
        native_model=native,
        official_config={},
        native_transform=object(),
        configured_num_gpus=None,
        runtime_num_gpus=1,
    )
    model.eval()
    return model, native


def _batch(*items):
    return {
        "img_metas": [
            {
                "scene_token": item[0],
                "timestamp": item[1],
                "token": item[2] if len(item) > 2 else None,
                "prev_token": item[3] if len(item) > 3 else "",
                "next_token": item[4] if len(item) > 4 else "",
                "T_global": torch.eye(4),
            }
            for item in items
        ]
    }


def _counts(native):
    decoder = native.planning_head.unified_decoder
    return tuple(
        getattr(decoder, name).resets
        for name in ("det_instance_bank", "map_instance_bank", "ego_instance_bank")
    )


def test_nuscenes_fresh_first_frame_does_not_redundantly_reset_banks():
    model, native = _model()
    model(_batch(("a", 0.0, "a-0", "", "a-1")))

    assert _counts(native) == (0, 0, 0)


def test_train_forward_then_first_eval_resets_dirty_native_cache():
    model, native = _model()
    model.train()
    model(_batch(("train-scene", 0.0, "train-0", "", "train-1")))
    assert model._previous_temporal_layout is None

    model.eval()
    model(_batch(("eval-scene", 0.0, "eval-0", "", "eval-1")))

    assert _counts(native) == (1, 1, 1)
    assert model._previous_temporal_layout == (
        ("eval-scene", "eval-0", 0.0, "", "eval-1"),
    )


def test_first_eval_failure_forces_reset_before_retry_without_recording_layout():
    model, native = _model()
    batch = _batch(("scene-1", 0.0, "sample-0", "", "sample-1"))
    native.fail_next = True

    with pytest.raises(RuntimeError, match="after touching temporal cache"):
        model(batch)

    assert model._previous_temporal_layout is None
    assert _counts(native) == (0, 0, 0)

    model(batch)

    assert _counts(native) == (1, 1, 1)
    assert model._previous_temporal_layout == (
        ("scene-1", "sample-0", 0.0, "", "sample-1"),
    )


def test_eval_failure_after_carry_forces_reset_before_retry_and_keeps_last_success():
    model, native = _model()
    first = _batch(("scene-1", 0.0, "sample-0", "", "sample-1"))
    second = _batch(("scene-1", 0.5, "sample-1", "sample-0", "sample-2"))
    model(first)
    successful_layout = model._previous_temporal_layout
    native.fail_next = True

    with pytest.raises(RuntimeError, match="after touching temporal cache"):
        model(second)

    assert model._previous_temporal_layout == successful_layout
    assert _counts(native) == (0, 0, 0)

    model(second)

    assert _counts(native) == (1, 1, 1)
    assert model._previous_temporal_layout == (
        ("scene-1", "sample-1", 0.5, "sample-0", "sample-2"),
    )


def test_nuscenes_resets_exact_banks_on_scene_and_batch_layout_boundaries():
    model, native = _model()
    model(_batch(("a", 0.0, "a-0", "", "a-1")))
    baseline = _counts(native)

    model(_batch(("b", 0.5, "b-0", "", "b-1")))
    assert _counts(native) == tuple(value + 1 for value in baseline)
    model(
        _batch(
            ("b", 1.0, "b-1", "b-0", "b-2"),
            ("c", 0.0, "c-0", "", "c-1"),
        )
    )
    assert _counts(native) == tuple(value + 2 for value in baseline)
    assert native.instance_bank is None


def test_nuscenes_temporal_token_chain_preserves_state_across_real_timestamp_jitter():
    model, native = _model()
    model(
        _batch(
            (
                "scene-1",
                1533201470.448696,
                "fd8420396768425eabec9bdddf7e64b6",
                "",
                "6eb8a3ff0abf4f3a9380a48f2a0b87ef",
            )
        )
    )
    baseline = _counts(native)

    model(
        _batch(
            (
                "scene-1",
                1533201470.948018,
                "6eb8a3ff0abf4f3a9380a48f2a0b87ef",
                "fd8420396768425eabec9bdddf7e64b6",
                "next-sample",
            )
        )
    )

    assert _counts(native) == baseline


def test_nuscenes_broken_temporal_token_chain_resets_at_nominal_interval():
    model, native = _model()
    model(_batch(("scene-1", 1.0, "sample-a", "", "sample-b")))
    baseline = _counts(native)

    model(_batch(("scene-1", 1.5, "sample-b", "wrong-prev", "sample-c")))

    assert _counts(native) == tuple(value + 1 for value in baseline)


def test_nuscenes_without_tokens_uses_bounded_cadence_fallback():
    model, native = _model()
    model(_batch(("scene-1", 1.0)))
    baseline = _counts(native)

    model(_batch(("scene-1", 1.51)))
    assert _counts(native) == baseline

    model(_batch(("scene-1", 2.21)))
    assert _counts(native) == tuple(value + 1 for value in baseline)


def test_bench2drive_resets_bank_lists_once_by_identity_and_preserves_list_layout():
    model, native = _model(flavor="bench2drive")
    decoder = native.planning_head.unified_decoder
    original_lists = (
        decoder.det_instance_bank_list,
        decoder.map_instance_bank_list,
        decoder.ego_instance_bank_list,
    )
    unique = {
        id(bank): bank
        for values in original_lists
        for bank in values
    }
    model(_batch(("route-a", 0.0, "route-a-0", "", "route-a-1")))
    model(_batch(("route-b", 0.5, "route-b-0", "", "route-b-1")))
    assert all(bank.resets == 1 for bank in unique.values())
    assert decoder.run_step == 0
    assert decoder._stage1_cache == {}
    assert decoder.is_init_bank_list is True
    assert (
        decoder.det_instance_bank_list,
        decoder.map_instance_bank_list,
        decoder.ego_instance_bank_list,
    ) == original_lists


def _gloo_worker(rank, init_file, queue):
    dist.init_process_group(
        "gloo", init_method=f"file:///{Path(init_file).as_posix()}", rank=rank, world_size=2
    )
    try:
        model, native = _model()
        model(_batch((f"rank-{rank}", 0.0)))
        model(_batch((f"rank-{rank}", 0.5)))
        queue.put((rank, _counts(native), native.calls))
    finally:
        dist.destroy_process_group()


def test_temporal_state_is_process_local_across_two_real_gloo_ranks():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.get_context("spawn")
    queue = context.SimpleQueue()
    with tempfile.TemporaryDirectory() as directory:
        init_file = str(Path(directory) / "gloo-init")
        mp.spawn(_gloo_worker, args=(init_file, queue), nprocs=2, join=True)
        results = sorted(queue.get() for _ in range(2))
    assert results == [(0, (0, 0, 0), 2), (1, (0, 0, 0), 2)]
