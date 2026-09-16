from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from cwmdrivevla.datasets.collate import canonical_collate
from cwmdrivevla.datasets.dataset_template import new_sample
from cwmdrivevla.engine import BaseTrainer
from cwmdrivevla.models import resolve_model_components
from cwmdrivevla.models.minddrive.minddrive import MindDriveModel
from cwmdrivevla.models.minddrive.official_runtime import (
    NATIVE_ROOT,
    activate_native,
    construct_native,
    validate_config,
)
from cwmdrivevla.models.minddrive.processor import CAMERAS, MindDriveProcessor, native_scene_input
from cwmdrivevla.utils.config import ModelConfigError


def sample():
    value = new_sample("bench2drive", "val", "route:00001", "info")
    value["meta"].update(scene_id="route", timestamp=0.1, coordinate_system="x_forward_y_left_z_up")
    value["sensors"]["images"] = {
        name: np.full((4, 6, 3), [1, 2, 3], dtype=np.uint8) for name in CAMERAS
    }
    value["sensors"]["calibration"] = {
        name: {"lidar_to_camera": np.eye(4), "projection_frame": "lidar"} for name in CAMERAS
    }
    value["sensors"]["projection"] = {name: np.eye(4) for name in CAMERAS}
    value["sensors"]["lidar"] = {"lidar_to_ego": np.eye(4)}
    value["ego"]["pose"] = np.eye(4)
    value["navigation"]["command"] = np.array([0, 1, 0, 0, 0, 0], np.float32)
    value["targets"] = {"planning": {"trajectory": np.full((6, 2), np.nan)}}
    return value


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.resets = 0

    def reset_memory(self):
        self.resets += 1


class Native(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.pts_bbox_head = Head()
        self.map_head = Head()
        self.fail = False

    def forward(self, data, return_loss):
        assert return_loss is False
        if self.fail:
            raise RuntimeError("native failure")
        return [
            {
                "pts_bbox": {
                    "ego_fut_preds": torch.tensor([[1.0, 2.0]]).repeat(6, 1),
                    "pw_ego_fut_pred": torch.tensor([[3.0, 4.0]]).repeat(20, 1),
                },
                "text_out": [{"Q": "question", "A": "answer"}],
            }
        ]


def test_discovery_uses_shared_trainer():
    components = resolve_model_components("MindDrive")
    assert components.model_class is MindDriveModel
    assert components.trainer_class is BaseTrainer


def test_processor_keeps_native_calibration_camera_order_and_does_not_read_gt():
    value = sample()
    value["ego"]["pose"][0, 3] = 5
    value["sensors"]["lidar"]["lidar_to_ego"][1, 3] = 2
    fields = native_scene_input(value, box_type=object)
    assert len(fields["img"]) == 6
    assert fields["img"][0][0, 0].tolist() == [3, 2, 1]
    assert fields["command"] == 1
    assert fields["ego_pose"][:2, 3].tolist() == [5, 2]
    assert np.allclose(fields["ego_pose"] @ fields["ego_pose_inv"], np.eye(4))
    assert "ego_fut_trajs" not in fields
    assert "can_bus" not in fields


def test_prediction_positions_are_not_integrated_twice_and_path_is_retained():
    model = MindDriveModel({}, native_model=Native()).eval()
    batch = {"data": {}, "scene_id": "one", "timestamp": 1.0}
    output = model(batch)
    decoded = model.get_predictions(output, batch)[0]
    assert decoded["planning"]["trajectory"].tolist() == [[2, -1]] * 6
    assert decoded["planning"]["representation"] == "absolute"
    assert decoded["aux"]["path_trajectory"].tolist() == [[4, -3]] * 20
    assert decoded["aux"]["path_parameterization"] == "spatial_not_temporal"
    assert decoded["aux"]["native_text_out"] == [{"Q": "question", "A": "answer"}]
    assert "cot_text" not in decoded


def test_temporal_memory_resets_on_scene_change_rewind_and_failed_forward():
    native = Native()
    model = MindDriveModel({}, native_model=native).eval()
    for scene, timestamp in [("a", 1), ("a", 2), ("b", 1), ("b", 1)]:
        model({"data": {}, "scene_id": scene, "timestamp": timestamp})
    assert native.map_head.resets == 3
    native.fail = True
    with pytest.raises(RuntimeError):
        model({"data": {}, "scene_id": "b", "timestamp": 2})
    native.fail = False
    model({"data": {}, "scene_id": "b", "timestamp": 3})
    assert native.map_head.resets == 4


@pytest.mark.parametrize("change", ["camera", "calibration", "pose", "command", "timestamp"])
def test_missing_or_wrong_inputs_do_not_get_synthetic_defaults(change):
    value = sample()
    if change == "camera":
        del value["sensors"]["images"][CAMERAS[0]]
    if change == "calibration":
        value["sensors"]["calibration"][CAMERAS[0]]["projection_frame"] = "ego"
    if change == "pose":
        value["ego"]["pose"] = None
    if change == "command":
        value["navigation"]["command"][:] = 0
    if change == "timestamp":
        value["meta"]["timestamp"] = np.nan
    with pytest.raises(ValueError, match="MindDrive"):
        native_scene_input(value, box_type=object)


def test_processor_rejects_batching_and_unsupported_training():
    processor = MindDriveProcessor({})
    with pytest.raises(ValueError, match="batch size 1"):
        processor.prepare(canonical_collate([sample(), sample()]), training=False)
    with pytest.raises(NotImplementedError, match="Chat-B2D"):
        processor.prepare(canonical_collate([sample()]), training=True)


@pytest.mark.parametrize(
    "config",
    [
        {"RUN": {"MODE": "train"}},
        {"MODEL": {"CONFIG": {"VLM_SIZE": "3b"}}},
        {"DATALOADER": {"BATCH_SIZE": 2}},
        {"DATALOADER": {"SHUFFLE": True}},
    ],
)
def test_unintegrated_recipes_fail_before_loading_assets(config):
    with pytest.raises(ModelConfigError):
        validate_config(config)


def test_foreign_mmcv_is_never_replaced(monkeypatch):
    foreign = SimpleNamespace(__file__="/foreign/mmcv/__init__.py")
    monkeypatch.setitem(sys.modules, "mmcv", foreign)
    with pytest.raises(ModelConfigError, match="Foreign mmcv"):
        activate_native()
    assert sys.modules["mmcv"] is foreign


def test_compatible_loss_is_native_not_a_new_surrogate():
    model = MindDriveModel({}, native_model=Native())
    loss = model.native_model.scale.square()
    result = model.get_loss({"loss": loss}, {})
    assert result.loss is loss
    with pytest.raises(NotImplementedError, match="training"):
        model({"data": {}})


@pytest.mark.parametrize("kind", ["missing", "shape", "nonfinite"])
def test_bad_native_outputs_never_fall_back(kind):
    model = MindDriveModel({}, native_model=Native()).eval()
    batch = {"data": {}, "scene_id": "route", "timestamp": 1}
    output = model(batch)
    if kind == "missing":
        del output[0]["pts_bbox"]["pw_ego_fut_pred"]
    elif kind == "shape":
        output[0]["pts_bbox"]["ego_fut_preds"] = torch.zeros(1, 6, 2)
    else:
        output[0]["pts_bbox"]["ego_fut_preds"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="MindDrive"):
        model.get_predictions(output, batch)


def test_preflight_has_clear_cpu_asset_and_configuration_errors(tmp_path):
    with pytest.raises(ModelConfigError, match="requires CUDA"):
        construct_native({}, device=torch.device("cpu"), distributed=None)
    with pytest.raises(ModelConfigError, match="checkpoint does not exist"):
        construct_native(
            {"MODEL": {"ASSET_ROOT": str(tmp_path)}}, device=torch.device("cuda"), distributed=None
        )
    with pytest.raises(ModelConfigError, match="Unknown MindDrive"):
        validate_config({"MODEL": {"CONFIG": {"CHECKPOINT": "misplaced.pth"}}})


def test_native_import_failure_rolls_back_its_namespace(tmp_path, monkeypatch):
    import cwmdrivevla.models.minddrive.official_runtime as runtime

    root = tmp_path / "mmcv"
    root.mkdir()
    (root / "_ext.test.so").touch()
    (root / "__init__.py").write_text(
        "import sys, types\nsys.modules['mmcv.partial'] = types.ModuleType('mmcv.partial')\n"
        "raise ImportError('test native dependency failure')\n"
    )
    for name in tuple(sys.modules):
        if name == "mmcv" or name.startswith("mmcv."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(runtime, "NATIVE_ROOT", tmp_path)
    with pytest.raises(ImportError, match="test native dependency"):
        activate_native()
    assert not any(name == "mmcv" or name.startswith("mmcv.") for name in sys.modules)


def test_preserved_native_collate_unwraps_containers_for_shared_device_move(monkeypatch):
    import importlib.util
    from types import ModuleType
    from cwmdrivevla.engine.batch import move_to_device

    name = "_test_minddrive_parallel"
    package = ModuleType(name)
    package.__path__ = [str(NATIVE_ROOT / "mmcv" / "parallel")]
    monkeypatch.setitem(sys.modules, name, package)
    modules = {}
    for child in ("data_container", "collate"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{child}", NATIVE_ROOT / "mmcv" / "parallel" / f"{child}.py"
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        modules[child] = module
    container = modules["data_container"].DataContainer
    transformed = {
        "img": [container(torch.ones(6, 3, 4, 4), stack=True)],
        "img_metas": [container({"scene_token": "route"}, cpu_only=True)],
        "input_ids": [container([torch.tensor([1, 2, 3])], stack=False)],
    }
    batch = modules["collate"].collate([transformed], samples_per_gpu=1)
    moved = move_to_device(batch, torch.device("cpu"))
    assert moved["img"][0].shape == (1, 6, 3, 4, 4)
    assert moved["img_metas"][0][0]["scene_token"] == "route"
    assert moved["input_ids"][0][0][0].tolist() == [1, 2, 3]


def test_inference_hook_import_does_not_eagerly_load_carla_runner(monkeypatch):
    import importlib.util
    from types import ModuleType

    name = "_test_minddrive_runner"
    hooks = ModuleType(f"{name}.hooks")
    for key in (
        "DistEvalHook",
        "EvalHook",
        "OptimizerHook",
        "HOOKS",
        "DistSamplerSeedHook",
        "Fp16OptimizerHook",
    ):
        setattr(hooks, key, object())
    monkeypatch.setitem(sys.modules, hooks.__name__, hooks)
    root = NATIVE_ROOT / "mmcv" / "runner"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    assert module.EvalHook is hooks.EvalHook
    assert f"{name}.iter_based_runner" not in sys.modules


def test_shared_predict_exports_path_and_binds_sample_without_ground_truth(tmp_path):
    import json

    processor = MindDriveProcessor(
        {}, pipeline=lambda fields: {}, collate=lambda items, samples_per_gpu: {}, box_type=object
    )
    trainer = BaseTrainer(
        {"RUN": {"MODE": "eval"}, "TRAINER": {"AMP": False}},
        model=MindDriveModel({}, native_model=Native()),
        processor=processor,
        eval_loader=[canonical_collate([sample()])],
        device="cpu",
    )
    trainer.predict(output_dir=tmp_path)
    record = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert record["sample_id"] == "route:00001"
    assert len(record["predictions"]["aux"]["path_trajectory"]) == 20
    assert len(record["predictions"]["planning"]["trajectory"]) == 6
    assert "targets" not in record
