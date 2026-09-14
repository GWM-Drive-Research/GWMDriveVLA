from copy import deepcopy
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from cwmdrivevla.datasets.collate import canonical_collate
from cwmdrivevla.datasets.dataset_template import new_sample
from cwmdrivevla.datasets.navsim.readers.scene import NAVSIMSceneReader
from cwmdrivevla.engine import BaseTrainer
from cwmdrivevla.models import resolve_model_components
from cwmdrivevla.models.recogdrive.processor import ReCogDriveProcessor, build_question
from cwmdrivevla.models.recogdrive.recogdrive import ReCogDriveModel, validate_config
from cwmdrivevla.models.recogdrive.trainer import ReCogDriveTrainer
from cwmdrivevla.utils.config import ModelConfigError


def isolated_native_test(name):
    if os.environ.get("GWM_RECOGDRIVE_TEST_CHILD") == "1":
        return False
    # Existing cold-import tests deliberately install dependency doubles.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", f"{__file__}::{name}"],
        env={**os.environ, "GWM_RECOGDRIVE_TEST_CHILD": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if "1 skipped" in result.stdout:
        pytest.skip("Optional native planner dependencies are unavailable in a clean process")
    return True


def sample():
    value = new_sample("navsim", "train", "token-1", "scene_log")
    value["meta"]["coordinate_system"] = "x_forward_y_left_heading_ccw"
    value["ego"]["history"] = np.array([[-3, 0, 0], [-2, 0, 0], [-1, 0, 0], [0, 0, 0]], np.float32)
    value["ego"]["status"] = {
        "velocity": np.array([1, 0], np.float32),
        "acceleration": np.array([0, 0], np.float32),
    }
    value["navigation"]["command"] = np.array([0, 1, 0, 0], np.float32)
    value["features"]["navsim"] = {"last_hidden_state": torch.ones(2, 1536)}
    value["sensors"]["images"] = {"cam_f0": ["old.jpg", "current.jpg"]}
    value["targets"]["planning"] = {
        "trajectory": np.zeros((8, 3), np.float32),
        "mask": np.ones(8, bool),
        "representation": "absolute",
        "coordinate_system": "x_forward_y_left_heading_ccw",
        "interval_seconds": 0.5,
    }
    return value


def config(cached=True):
    return {
        "MODEL": {"NAME": "ReCogDrive", "CONFIG": {"USE_CACHED_VLM": cached}},
        "TRAINER": {"AMP": False},
        "OPTIMIZATION": {"UPDATES_PER_EPOCH": 2},
    }


class Planner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden, inputs):
        return {"loss": (self.scale - inputs["action"]).square().mean()}

    def get_action(self, hidden, inputs):
        return {"pred_traj": self.scale * torch.ones(len(hidden), 8, 3)}


def test_conventional_discovery_and_lazy_native_imports():
    components = resolve_model_components("ReCogDrive")
    assert components.model_class is ReCogDriveModel
    assert components.trainer_class is ReCogDriveTrainer
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from cwmdrivevla.models import resolve_model_components; "
            "resolve_model_components('ReCogDrive'); resolve_model_components('MindDrive'); "
            "assert not any(x in sys.modules for x in ('mmcv','transformers','timm','navsim'))",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_processor_exact_prompt_last_front_camera_and_no_eval_target_leak():
    seen = []

    def transform(image):
        seen.append(image)
        return torch.zeros(1, 3, 2, 2)

    processor = ReCogDriveProcessor(config(False), image_transform=transform)
    value = sample()
    value["targets"]["planning"]["trajectory"][:] = np.nan
    output = processor.prepare(canonical_collate([value]), training=False)
    assert seen == ["current.jpg"]
    assert "trajectory" not in output
    assert output["history_trajectory"].shape == (1, 4, 3)
    assert output["status_feature"].shape == (1, 8)
    assert output["status_feature"].tolist() == [[0, 1, 0, 0, 1, 0, 0, 0]]
    assert output["questions"][0] == build_question(
        value["ego"]["history"], value["navigation"]["command"]
    )
    assert "[GO STRAIGHT]" in output["questions"][0]
    assert "t-3: (-3.00, 0.0, 0.0)" in output["questions"][0]
    assert "Predict 8 future trajectory points" in output["questions"][0]


@pytest.mark.parametrize("changed_field", ["image", "history", "command"])
def test_online_processor_conditioning_dependencies(changed_field):
    def transform(image):
        return torch.full((1, 3, 2, 2), float(image == "current.jpg"))

    processor = ReCogDriveProcessor(config(False), image_transform=transform)
    original = sample()
    changed = deepcopy(original)
    if changed_field == "image":
        changed["sensors"]["images"]["cam_f0"][-1] = "old.jpg"
    elif changed_field == "history":
        changed["ego"]["history"][0, 0] = -4
    else:
        changed["navigation"]["command"] = np.array([1, 0, 0, 0], np.float32)

    before = processor.prepare(canonical_collate([original]), training=False)
    after = processor.prepare(canonical_collate([changed]), training=False)
    assert before.keys() == after.keys()
    assert "trajectory" not in before
    assert "trajectory" not in after
    assert before["num_patches_list"] == after["num_patches_list"]
    assert torch.equal(before["pixel_values"], after["pixel_values"]) == (changed_field != "image")
    assert (before["questions"] == after["questions"]) == (changed_field == "image")
    assert torch.equal(before["history_trajectory"], after["history_trajectory"]) == (
        changed_field != "history"
    )
    assert torch.equal(before["high_command_one_hot"], after["high_command_one_hot"]) == (
        changed_field != "command"
    )
    assert torch.equal(before["status_feature"], after["status_feature"]) == (
        changed_field != "command"
    )
    torch.testing.assert_close(before["status_feature"][:, 4:], after["status_feature"][:, 4:])


@pytest.mark.parametrize(
    "kind",
    ["history", "command", "fourth_command", "state", "hidden", "mask", "heading", "interval"],
)
def test_processor_rejects_incompatible_native_fields(kind):
    value = sample()
    if kind == "history":
        value["ego"]["history"] = np.zeros((5, 3))
    if kind == "command":
        value["navigation"]["command"] = np.zeros(3)
    if kind == "fourth_command":
        value["navigation"]["command"] = np.array([0, 0, 0, 1])
    if kind == "state":
        value["ego"]["status"]["acceleration"] = np.zeros(3)
    if kind == "hidden":
        value["features"]["navsim"]["last_hidden_state"] = torch.zeros(2, 896)
    if kind == "mask":
        value["targets"]["planning"]["mask"][3] = False
    if kind == "heading":
        value["targets"]["planning"]["trajectory"] = np.zeros((8, 2))
    if kind == "interval":
        value["targets"]["planning"]["interval_seconds"] = 0.1
    with pytest.raises(ValueError, match="ReCogDrive"):
        ReCogDriveProcessor(config()).prepare(canonical_collate([value]), training=True)


def test_cached_native_loss_backward_prediction_and_checkpoint(tmp_path):
    if isolated_native_test("test_cached_native_loss_backward_prediction_and_checkpoint"):
        return
    pytest.importorskip("transformers")
    model = ReCogDriveModel(config(), action_head=Planner())
    processor = ReCogDriveProcessor(config())
    batch = canonical_collate([sample()])
    trainer = BaseTrainer(
        config(), model=model, processor=processor, train_loader=[batch], device="cpu"
    )
    trainer.train(max_steps=1)
    assert model.action_head.scale.item() < 1
    path = trainer.save_checkpoint(tmp_path / "model.pt")
    restored = BaseTrainer(
        config(),
        model=ReCogDriveModel(config(), action_head=Planner()),
        processor=processor,
        train_loader=[batch],
        device="cpu",
    )
    restored.load_checkpoint(path)
    assert restored.global_step == trainer.global_step
    assert restored.model.action_head.scale.item() == model.action_head.scale.item()
    native = processor.prepare(batch, training=False)
    model.eval()
    prediction = model.get_predictions(model(native), native)[0]["planning"]
    assert prediction["trajectory"].shape == (8, 3)
    assert prediction["interval_seconds"] == 0.5
    assert prediction["coordinate_system"] == "x_forward_y_left_heading_ccw"


def test_scheduler_matches_epoch_boundaries_and_resume():
    trainer = object.__new__(ReCogDriveTrainer)
    trainer.config = config()
    trainer.model = ReCogDriveModel(config(), action_head=Planner())
    trainer.optimizer = trainer.build_optimizer()
    scheduler = trainer.build_scheduler()
    rates = [trainer.optimizer.param_groups[0]["lr"]]
    for _ in range(6):
        trainer.optimizer.step()
        scheduler.step()
        rates.append(trainer.optimizer.param_groups[0]["lr"])
    assert rates[:6] == pytest.approx([1e-4 / 3, 1e-4 / 3, 2e-4 / 3, 2e-4 / 3, 1e-4, 1e-4])
    assert rates[6] == pytest.approx(1e-4)
    state = deepcopy(scheduler.state_dict())
    other = trainer.build_scheduler()
    other.load_state_dict(state)
    assert other.last_epoch == 6


@pytest.mark.parametrize("settings", [{"GRPO": True}, {"VLM_SIZE": "8b"}, {"TRAIN_BACKBONE": True}])
def test_unintegrated_recipes_fail(settings):
    with pytest.raises(ModelConfigError):
        validate_config({"MODEL": {"CONFIG": settings}})


@pytest.mark.parametrize("kind", ["path", "array", "preferred_path"])
def test_shared_navsim_reader_accepts_upstream_camera_storage(kind):
    reader = object.__new__(NAVSIMSceneReader)
    image = np.zeros((2, 3, 3), dtype=np.uint8) if kind == "array" else "image.jpg"
    camera = SimpleNamespace(
        image=image, camera_path="preferred.jpg" if kind == "preferred_path" else None
    )
    agent = SimpleNamespace(ego_statuses=[], cameras=[SimpleNamespace(cam_f0=camera)])
    output = reader._agent_fields(agent, {"images"})
    selected = output["images"]["cam_f0"][0]
    if kind == "array":
        assert selected is image
    else:
        assert selected == ("preferred.jpg" if kind == "preferred_path" else "image.jpg")


def test_real_native_planner_small_cpu_forward_backward_and_sampling():
    if isolated_native_test("test_real_native_planner_small_cpu_forward_backward_and_sampling"):
        return
    pytest.importorskip("timm")
    pytest.importorskip("diffusers")
    from cwmdrivevla.models.recogdrive.native.recogdrive_diffusion_planner import (
        ReCogDriveDiffusionPlanner,
        ReCogDriveDiffusionPlannerConfig,
    )

    native_config = ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg={"num_heads": 2, "head_dim": 8, "num_layers": 2, "output_dim": 16},
        input_embedding_dim=16,
        hidden_size=32,
        vlm_size="small",
        num_inference_steps=2,
    )
    planner = ReCogDriveDiffusionPlanner(native_config)
    model = ReCogDriveModel(config(), action_head=planner)
    processor = ReCogDriveProcessor(config())
    batch = processor.prepare(canonical_collate([sample()]), training=True)
    result = model.get_loss(model(batch), batch)
    result.loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in planner.parameters())
    model.eval()
    with torch.no_grad():
        output = model(batch)
    assert output["pred_traj"].shape == (1, 8, 3)
    assert torch.isfinite(output["pred_traj"]).all()


def test_missing_checkpoint_fails_before_native_construction(tmp_path):
    settings = config()
    settings.update(RUN={"MODE": "eval"})
    with pytest.raises(ModelConfigError, match="requires MODEL.CHECKPOINT"):
        ReCogDriveModel.from_config(settings, device=torch.device("cpu"), distributed=None)
    settings["MODEL"].update(ASSET_ROOT=str(tmp_path), CHECKPOINT="missing.ckpt")
    with pytest.raises(ModelConfigError, match="checkpoint does not exist"):
        ReCogDriveModel.from_config(settings, device=torch.device("cpu"), distributed=None)


def test_unknown_settings_are_not_silently_ignored():
    with pytest.raises(ModelConfigError, match="Unknown ReCogDrive"):
        validate_config({"MODEL": {"CONFIG": {"USE_CACHE_VLM": True}}})


def test_online_backbone_stays_frozen_in_train_mode():
    backbone = torch.nn.Linear(2, 2)
    model = ReCogDriveModel(config(False), action_head=Planner(), backbone=backbone)
    model.train()
    assert model.training
    assert not backbone.training
    assert not any(p.requires_grad for p in backbone.parameters())
