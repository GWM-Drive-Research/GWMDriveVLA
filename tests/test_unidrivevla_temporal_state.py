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

    def forward(self, *, return_loss, **batch):
        assert return_loss is False
        self.calls += 1
        return [
            {"img_bbox": {"final_planning": torch.zeros(1, 2)}}
            for _ in batch["img_metas"]
        ]


def _model(*, flavor="nuscenes"):
    native = _Native(bench2drive=flavor == "bench2drive")
    model = _entry().UniDriveVLAModel(
        {
            "RUN": {"MODE": "inference"},
            "MODEL": {
                "NAME": "UniDriveVLA",
                "FLAVOR": flavor,
                "INTERVAL_SECONDS": 0.5,
            },
            "TASKS": {"planning": {}},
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
            {"scene_token": scene, "timestamp": timestamp, "T_global": torch.eye(4)}
            for scene, timestamp in items
        ]
    }


def _counts(native):
    decoder = native.planning_head.unified_decoder
    return tuple(
        getattr(decoder, name).resets
        for name in ("det_instance_bank", "map_instance_bank", "ego_instance_bank")
    )


def test_nuscenes_resets_exact_banks_on_first_frame_scene_layout_and_discontinuity():
    model, native = _model()
    model(_batch(("a", 0.0)))
    assert _counts(native) == (1, 1, 1)
    model(_batch(("a", 0.5)))
    assert _counts(native) == (1, 1, 1)
    model(_batch(("b", 1.0)))
    assert _counts(native) == (2, 2, 2)
    model(_batch(("b", 2.0)))
    assert _counts(native) == (3, 3, 3)
    model(_batch(("b", 2.5), ("c", 0.0)))
    assert _counts(native) == (4, 4, 4)
    assert native.instance_bank is None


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
    model(_batch(("route-a", 0.0)))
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
    assert results == [(0, (1, 1, 1), 2), (1, (1, 1, 1), 2)]

