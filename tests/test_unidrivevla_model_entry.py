from __future__ import annotations

from collections import OrderedDict
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from cwmdrivevla.engine import BaseProcessor, BaseTrainer, DistributedContext
import cwmdrivevla.models as models_package
from cwmdrivevla.utils.config import ModelConfigError


def _entry():
    try:
        return importlib.import_module("cwmdrivevla.models.unidrivevla.unidrivevla")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Task7 same-name entry is missing: {exc}")


def _config(*, flavor: str = "nuscenes", mode: str = "inference", **model):
    return {
        "RUN": {"MODE": mode},
        "MODEL": {
            "NAME": "UniDriveVLA",
            "FLAVOR": flavor,
            "INTERVAL_SECONDS": 0.5,
            **model,
        },
        "TASKS": {"planning": {}},
        "TRAINER": {"AMP": False, "MODEL_DTYPE": "float32"},
    }


class _Native(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.register_buffer("scale", torch.tensor([3.0]))
        self.calls: list[tuple[bool, dict[str, object]]] = []

    def forward(self, *, return_loss, **batch):
        self.calls.append((return_loss, batch))
        if return_loss:
            return {
                "planning.loss_main": torch.tensor([2.0, 4.0], requires_grad=True),
                "planning.loss_aux": torch.tensor(3.0, requires_grad=True),
                "accuracy": torch.tensor(0.5),
            }
        return [{"img_bbox": {"final_planning": torch.zeros(2, 2)}}]


def _model(*, flavor: str = "nuscenes", tasks=("planning",), native=None):
    entry = _entry()
    config = _config(flavor=flavor)
    config["TASKS"] = {name: {} for name in tasks}
    return entry.UniDriveVLAModel(
        config,
        native_model=native or _Native(),
        official_config={
            "runner": {"max_iters": 37},
            "optimizer_config": {"grad_clip": {"max_norm": 5, "norm_type": 2}},
            "class_names": ["car"],
            "map_class_names": ["divider"],
        },
        native_transform=object(),
        configured_num_gpus=8,
        runtime_num_gpus=1,
    )


def test_same_name_entry_is_dependency_light():
    code = r"""
import importlib, json, sys
module = importlib.import_module('cwmdrivevla.models.unidrivevla.unidrivevla')
heavy = (
    'mmcv', 'mmdet', 'mmdet3d', 'deepspeed', 'transformers', 'projects',
    'cwmdrivevla.models.unidrivevla.nuscenes.projects',
    'cwmdrivevla.models.unidrivevla.bench2drive.projects',
)
print(json.dumps({
    'model': module.Model.__name__,
    'processor': module.Processor.__name__,
    'heavy': sorted(name for name in sys.modules if name.startswith(heavy)),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "model": "UniDriveVLAModel",
        "processor": "UniDriveVLAProcessor",
        "heavy": [],
    }


def test_public_discovery_uses_unidrive_convention_without_legacy_dispatch():
    trainer_module = importlib.import_module(
        "cwmdrivevla.models.unidrivevla.trainer"
    )
    components = models_package.resolve_model_components("UniDriveVLA")

    assert components.model_class is _entry().UniDriveVLAModel
    assert components.trainer_class is trainer_module.UniDriveVLATrainer
    assert models_package.trainer_class("UniDriveVLA") is trainer_module.UniDriveVLATrainer


def test_from_config_delegates_runtime_construction_and_keeps_gpu_diagnostics(monkeypatch):
    entry = _entry()
    native = _Native()
    transform = object()
    observed = {}

    def construct(config, *, device, distributed):
        observed.update(config=config, device=device, distributed=distributed)
        return SimpleNamespace(
            native_model=native,
            official_config={"runner": {"max_iters": 11}},
            native_transform=transform,
            configured_num_gpus=16,
            runtime_num_gpus=2,
            flavor="nuscenes",
        )

    monkeypatch.setattr(entry.official_runtime, "construct_official_components", construct)
    distributed = DistributedContext(True, 0, 2, 0, torch.device("cpu"), "gloo")
    config = _config(NUM_GPUS=16)

    model = entry.UniDriveVLAModel.from_config(
        config, device=torch.device("cpu"), distributed=distributed
    )

    assert observed == {
        "config": config,
        "device": torch.device("cpu"),
        "distributed": distributed,
    }
    assert model.native_model is native
    assert model.native_transform is transform
    assert model.configured_num_gpus == 16
    assert model.runtime_num_gpus == 2
    with pytest.raises(AttributeError):
        model.runtime_num_gpus = 9


def test_forward_loss_defaults_and_native_state_proxy_are_exact():
    native = _Native()
    model = _model(native=native)
    batch = {"img": torch.ones(1), "img_metas": [{"scene_token": "s", "timestamp": 0.0}]}

    model.train()
    output = model(batch)
    result = model.get_loss(output, batch)

    assert native.calls == [(True, batch)]
    assert result.loss.item() == pytest.approx(6.0)
    assert set(result.metrics) == {"planning.loss_main", "planning.loss_aux"}
    assert all(not value.requires_grad for value in result.metrics.values())
    assert model.get_trainer_defaults() == {
        "MAX_STEPS": 37,
        "MAX_GRAD_NORM": 5.0,
        "GRAD_NORM_TYPE": 2.0,
    }
    destination = OrderedDict()
    assert model.state_dict(destination=destination, prefix="wrapped.", keep_vars=True) is destination
    assert list(destination) == ["wrapped.weight", "wrapped.scale"]
    assert all(not key.startswith("native_model.") for key in destination)
    replacement = OrderedDict(
        weight=torch.tensor([8.0, 9.0]), scale=torch.tensor([10.0])
    )
    incompatible = model.load_state_dict(replacement, strict=True, assign=False)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    torch.testing.assert_close(native.weight, replacement["weight"])
    torch.testing.assert_close(native.scale, replacement["scale"])


def test_base_trainer_owns_unidrivevla_distributed_device_placement():
    model = _model()
    config = _config()
    config["TRAINER"]["BROADCAST_MODEL_ON_INIT"] = False
    distributed = DistributedContext(
        True, 0, 2, 0, torch.device("meta"), "gloo"
    )
    trainer = BaseTrainer(
        config,
        model=model,
        processor=BaseProcessor({}),
        eval_loader=[],
        distributed=distributed,
    )

    assert trainer.model is model
    assert {value.device.type for value in model.parameters()} == {"meta"}
    assert {value.device.type for value in model.buffers()} == {"meta"}


def test_model_rejects_unsupported_inference_task_sets_before_native_forward():
    with pytest.raises(ModelConfigError, match="occupancy.*training-only"):
        _model(tasks=("planning", "occupancy"))
    with pytest.raises(ModelConfigError, match="Bench2Drive.*planning-only"):
        _model(flavor="bench2drive", tasks=("planning", "detection"))


def test_six_training_recipes_and_two_final_recipes_encode_published_stage_roles():
    root = Path(__file__).parents[1] / "cfgs" / "unidrivevla"
    expected = {
        "nuscenes_stage1_2b.yaml": ("stage2", "stage1", "none"),
        "nuscenes_stage1_8b.yaml": ("stage2", "stage1", "none"),
        "bench2drive_stage1_2b.yaml": ("stage2", "stage1", "none"),
        "nuscenes_stage2_2b.yaml": ("stage3", "stage2", "released_stage2_initializer"),
        "nuscenes_stage2_8b.yaml": ("stage3", "stage2", "released_stage2_initializer"),
        "bench2drive_stage2_2b.yaml": ("stage3", "stage2", "released_stage2_initializer"),
    }
    for name, values in expected.items():
        config = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        model = config["MODEL"]
        assert (
            model["PUBLISHED_STAGE"],
            model["NATIVE_CONFIG_STAGE"],
            model["CHECKPOINT_ROLE"],
        ) == values
        assert model["OFFICIAL_DISTRIBUTED_TRAINING_PARITY"] is False

    final_assets = {
        "2b": (
            "UniDriveVLA_Nusc_Base_Stage1",
            "owl10/UniDriveVLA_Nusc_Base_Stage1",
            "owl10/UniDriveVLA_Nusc_Base_Stage3",
            "UniDriveVLA_Stage3_Nuscenes_2B.pt",
        ),
        "8b": (
            "UniDriveVLA_Nusc_Large_Stage1",
            "owl10/UniDriveVLA_Nusc_Large_Stage1",
            "owl10/UniDriveVLA_Nusc_Large_Stage3",
            "UniDriveVLA_Stage3_Nuscenes_8B_no_ema.pt",
        ),
    }
    for size, (
        stage1_directory,
        stage1_repo,
        stage3_repo,
        stage3_filename,
    ) in final_assets.items():
        config_path = root / f"nuscenes_stage3_{size}_inference.yaml"
        config_text = config_path.read_text(encoding="utf-8")
        config = yaml.safe_load(config_text)
        model = config["MODEL"]
        assert (
            model["PUBLISHED_STAGE"],
            model["NATIVE_CONFIG_STAGE"],
            model["CHECKPOINT_ROLE"],
        ) == ("stage3", "stage2", "released_stage3_overlay")
        assert config["DATALOADER"] == {
            "BATCH_SIZE": 1,
            "NUM_WORKERS": 4,
            "SHUFFLE": False,
            "EVAL_SAMPLER": "scene_contiguous",
        }
        assert set(config["TASKS"]) == {"planning", "detection", "map", "motion"}
        assert "ego_history" in config["INPUTS"]
        assert config["SOURCE"]["CONTEXT_CACHE"].endswith(
            "vad_nuscenes_infos_temporal_val.pkl"
        )
        assert config["SOURCE"]["CONTEXT_FIELDS"] == ["gt_ego_his_trajs"]
        assert config["TRAINER"]["AMP"] is False
        assert config["TRAINER"]["MODEL_DTYPE"] is None
        assert "STAGE1_CHECKPOINT" not in model.get("CONFIG_ENV", {})
        assert "DEEPSPEED_CONFIG" not in model.get("CONFIG_ENV", {})
        assert "NUM_GPUS" not in model.get("CONFIG_ENV", {})
        assert "MOVE_MODEL_TO_DEVICE" not in config["TRAINER"]
        assert model["CONFIG_ENV"]["VLM_PRETRAINED_PATH"].endswith(stage1_directory)
        assert stage1_repo in config_text
        assert stage3_repo in config_text
        assert model["CHECKPOINT"].endswith(stage3_filename)
