from __future__ import annotations

import importlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys

import pytest
import torch

import cwmdrivevla.models as models_package
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.evaluation.cli import main as evaluate_main
from cwmdrivevla.models import build_trainer, resolve_model_components, trainer_class
from cwmdrivevla.utils.config import load_config


FIXTURES = Path(__file__).parent / "fixtures"
MODEL_PACKAGES = FIXTURES / "model_packages"
TRAIN_CONFIG = FIXTURES / "configs" / "toy_train.yaml"
EVAL_CONFIG = FIXTURES / "configs" / "toy_eval.yaml"
CANONICAL_SECTIONS = {
    "meta",
    "sensors",
    "ego",
    "navigation",
    "features",
    "targets",
}


def _canonical_batch() -> dict[str, object]:
    batch = {
        "meta": {"sample_id": ["toy-1", "toy-2"]},
        "sensors": {},
        "ego": {},
        "navigation": {},
        "features": {"value": torch.tensor([1.0, 2.0])},
        "targets": {"target": torch.tensor([2.0, 4.0])},
    }
    assert set(batch) == CANONICAL_SECTIONS
    return batch


class _ToyDataset:
    sample_ids = ("toy-1", "toy-2")

    def __len__(self) -> int:
        return len(self.sample_ids)


class _ToyLoader:
    dataset = _ToyDataset()

    def __iter__(self):
        yield _canonical_batch()


class _LegacySentinelTrainer:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs


@pytest.fixture
def toy_convention_package(monkeypatch):
    prefix = "cwmdrivevla.models.toy"
    missing = object()
    original_toy = getattr(models_package, "toy", missing)
    original_path = models_package.__path__
    try:
        for module_name in tuple(sys.modules):
            if module_name == prefix or module_name.startswith(f"{prefix}."):
                sys.modules.pop(module_name)
        if original_toy is not missing:
            delattr(models_package, "toy")
        monkeypatch.setattr(
            models_package,
            "__path__",
            [*original_path, str(MODEL_PACKAGES)],
        )
        importlib.invalidate_caches()
        yield
    finally:
        try:
            for module_name in tuple(sys.modules):
                if module_name == prefix or module_name.startswith(f"{prefix}."):
                    sys.modules.pop(module_name)
        finally:
            try:
                if original_toy is missing:
                    models_package.__dict__.pop("toy", None)
                else:
                    setattr(models_package, "toy", original_toy)
            finally:
                try:
                    models_package.__path__ = original_path
                finally:
                    importlib.invalidate_caches()


def test_toy_convention_package_teardown_removes_all_import_state(monkeypatch):
    prefix = "cwmdrivevla.models.toy"
    original_path = models_package.__path__
    assert not hasattr(models_package, "toy")
    assert prefix not in sys.modules

    fixture_scope = toy_convention_package.__wrapped__(monkeypatch)
    next(fixture_scope)
    importlib.import_module(f"{prefix}.toy")
    assert hasattr(models_package, "toy")
    assert prefix in sys.modules
    assert f"{prefix}.toy" in sys.modules

    fixture_scope.close()
    monkeypatch.undo()

    assert models_package.__path__ is original_path
    assert not hasattr(models_package, "toy")
    assert not any(
        module_name == prefix or module_name.startswith(f"{prefix}.")
        for module_name in sys.modules
    )
    assert find_spec(prefix) is None


def test_live_legacy_entry_remains_first(monkeypatch):
    spec = f"{__name__}:_LegacySentinelTrainer"
    monkeypatch.setitem(models_package.LEGACY_TRAINER_SPECS, "toy", spec)
    config = {"MODEL": {"NAME": "toy"}}

    trainer = build_trainer(config, marker="legacy")

    assert trainer_class("toy") is _LegacySentinelTrainer
    assert isinstance(trainer, _LegacySentinelTrainer)
    assert trainer.config == config
    assert trainer.kwargs == {"marker": "legacy"}


def test_trainer_free_convention_model_trains_checkpoints_predicts_and_evaluates(
    tmp_path,
    toy_convention_package,
):
    config = load_config(TRAIN_CONFIG)
    assert "EVALUATION" not in config

    components = resolve_model_components("toy")
    assert components.model_class.__name__ == "ToyModel"
    assert components.processor_class is BaseProcessor
    assert components.trainer_class is BaseTrainer
    assert trainer_class("toy") is BaseTrainer

    trainer = build_trainer(
        config,
        train_loader=_ToyLoader(),
        device="cpu",
    )
    assert type(trainer) is BaseTrainer

    train_summary = trainer.train(max_steps=1)
    assert train_summary.steps == 1
    assert train_summary.mean_loss == pytest.approx(2.5)
    assert trainer.model.scale.item() == pytest.approx(1.5)

    checkpoint_path = trainer.save_checkpoint(tmp_path / "checkpoint.pt")
    restored = build_trainer(
        config,
        eval_loader=_ToyLoader(),
        device="cpu",
    )
    restored.load_checkpoint(checkpoint_path)
    assert restored.model.scale.item() == pytest.approx(1.5)

    prediction_summary = restored.predict(output_dir=tmp_path / "predictions")
    records = [
        json.loads(line)
        for line in prediction_summary.predictions_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert records == [
        {
            "sample_id": "toy-1",
            "predictions": {
                "planning": {
                    "trajectory": [[1.5, 0.0]],
                    "interval_seconds": 0.5,
                    "coordinate_system": "ego_x_forward_y_left",
                    "representation": "absolute",
                },
                "action_prediction": {
                    "action": [[1.5, 0.0]],
                    "trajectory": [[1.5, 0.0]],
                    "camera_route": 0,
                    "scenario_route": 0,
                },
            },
        },
        {
            "sample_id": "toy-2",
            "predictions": {
                "planning": {
                    "trajectory": [[3.0, 0.0]],
                    "interval_seconds": 0.5,
                    "coordinate_system": "ego_x_forward_y_left",
                    "representation": "absolute",
                },
                "action_prediction": {
                    "action": [[3.0, 0.0]],
                    "trajectory": [[3.0, 0.0]],
                    "camera_route": 0,
                    "scenario_route": 0,
                },
            },
        },
    ]

    metrics_path = tmp_path / "evaluation" / "metrics.json"
    assert evaluate_main(
        [
            "--config",
            str(EVAL_CONFIG),
            "--predictions",
            str(prediction_summary.predictions_path),
            "--output",
            str(metrics_path),
        ]
    ) == 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["dataset"] == "bench2drive"
    assert metrics["num_predictions"] == 2
    assert metrics["evaluations"] == [
        {"task": "action_prediction", "protocol": "drivemoe", "version": "1"}
    ]
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l1_loss"
    ] == 0.0
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l2_loss"
    ] == 0.0
