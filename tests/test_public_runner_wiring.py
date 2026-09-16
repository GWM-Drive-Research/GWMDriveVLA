from __future__ import annotations

import importlib
from importlib.util import find_spec
import json
from pathlib import Path
import random
import sys

import pytest
import torch
import numpy as np

import cwmdrivevla.datasets as datasets_package
import cwmdrivevla.evaluation.cli as evaluation_cli
import cwmdrivevla.models as models_package
from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.utils.config import load_config
from tools import eval as eval_tool
from tools import train as train_tool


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
        "targets": {
            "target": torch.tensor([2.0, 4.0]),
            "action_prediction": [
                {
                    "action": [[1.0, 0.0]],
                    "trajectory": [[1.0, 0.0]],
                    "camera_route": 0,
                    "scenario_route": 0,
                },
                {
                    "action": [[2.0, 0.0]],
                    "trajectory": [[2.0, 0.0]],
                    "camera_route": 0,
                    "scenario_route": 0,
                },
            ],
        },
    }
    assert set(batch) == CANONICAL_SECTIONS
    return batch


class _ToyDataset:
    sample_ids = ("toy-1", "toy-2")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int):
        batch = _canonical_batch()
        return {
            "meta": {"sample_id": batch["meta"]["sample_id"][index]},
            "sensors": {},
            "ego": {},
            "navigation": {},
            "features": {"value": batch["features"]["value"][index]},
            "targets": {
                "target": batch["targets"]["target"][index],
                "action_prediction": batch["targets"]["action_prediction"][index],
            },
        }


class _ToyLoader:
    # An iterable need not implement __len__; progress logging must not prevent
    # a valid bounded training run from consuming it.
    dataset = _ToyDataset()

    def __iter__(self):
        yield _canonical_batch()


@pytest.fixture
def toy_public_runtime(monkeypatch):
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

        context = DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)
        lifecycle: list[tuple[str, object]] = []
        loader_calls: list[tuple[object, bool]] = []

        def initialize_distributed():
            lifecycle.append(("initialize", context))
            return context

        def finalize_distributed(value):
            lifecycle.append(("finalize", value))

        def build_dataloader(config, *, distributed, training):
            loader_calls.append((distributed, training))
            return _ToyLoader()

        def build_dataset(config):
            return _ToyDataset()

        for runner in (train_tool, evaluation_cli):
            monkeypatch.setattr(runner, "initialize_distributed", initialize_distributed)
            monkeypatch.setattr(runner, "finalize_distributed", finalize_distributed)
        monkeypatch.setattr(datasets_package, "build_dataloader", build_dataloader)
        monkeypatch.setattr(datasets_package, "build_dataset", build_dataset)

        yield context, lifecycle, loader_calls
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


def test_toy_public_runtime_teardown_removes_all_import_state(monkeypatch):
    prefix = "cwmdrivevla.models.toy"
    original_path = models_package.__path__
    assert not hasattr(models_package, "toy")
    assert prefix not in sys.modules

    fixture_scope = toy_public_runtime.__wrapped__(monkeypatch)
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


def test_ground_truth_dataset_skips_model_input_transforms(monkeypatch):
    dataset = _ToyDataset()
    monkeypatch.setattr(datasets_package, "build_dataset", lambda _config: dataset)

    def fail_if_built(*_args, **_kwargs):
        raise AssertionError("ground-truth loading must not build model input transforms")

    monkeypatch.setattr(
        datasets_package, "build_dataset_transforms", fail_if_built
    )

    assert datasets_package.build_ground_truth_dataset(
        {"DATA": {"NAME": "ToyDataset", "INPUTS": ["images"]}}
    ) is dataset


@pytest.mark.parametrize("mode", ["train", "prediction"])
def test_public_seed_precedes_dataset_construction_and_is_recorded(
    tmp_path, monkeypatch, toy_public_runtime, mode
):
    original = datasets_package.build_dataloader
    observations = []

    def observe(config, **kwargs):
        observations.append((random.random(), float(np.random.random()), float(torch.rand(()))))
        return original(config, **kwargs)

    monkeypatch.setattr(datasets_package, "build_dataloader", observe)
    for index, seed in enumerate([17, 17, 18]):
        override = tmp_path / f"seed_{index}.yaml"
        override.write_text(f"RUN:\n  SEED: {seed}\n", encoding="utf-8")
        output = tmp_path / f"run_{index}"
        args = [
            "--config", str(TRAIN_CONFIG),
            "--config", str(override),
            "--output-dir", str(output),
        ]
        if mode == "train":
            assert train_tool.main([*args, "--max-steps", "1"]) == 0
        else:
            assert eval_tool.main([*args, "--predict-only"]) == 0
        manifest = json.loads((output / "run_manifest.json").read_text())
        assert manifest["status"] == "completed"
        assert manifest["reproducibility"]["effective_seed"] == seed
        assert manifest["reproducibility"]["rank"] == 0
    assert observations[0] == observations[1]
    assert observations[1] != observations[2]


@pytest.mark.parametrize("configured,cli,expected", [(17, 0, 0), (None, None, 42)])
def test_training_seed_cli_override_and_legacy_default(
    tmp_path, toy_public_runtime, configured, cli, expected
):
    override = tmp_path / "seed.yaml"
    override.write_text(f"RUN:\n  SEED: {configured if configured is not None else 'null'}\n")
    output = tmp_path / "train"
    args = ["--config", str(TRAIN_CONFIG), "--config", str(override),
            "--output-dir", str(output), "--max-steps", "1"]
    if cli is not None:
        args += ["--seed", str(cli)]
    assert train_tool.main(args) == 0
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["reproducibility"]["effective_seed"] == expected


def test_training_rejects_invalid_seed_before_claiming_output(tmp_path, toy_public_runtime):
    override = tmp_path / "seed.yaml"
    override.write_text("RUN:\n  SEED: -1\n")
    output = tmp_path / "train"
    with pytest.raises(ValueError, match="RUN.SEED"):
        train_tool.main(["--config", str(TRAIN_CONFIG), "--config", str(override),
                         "--output-dir", str(output), "--max-steps", "1"])
    assert not output.exists()


def test_ground_truth_dataset_respects_experiment_sample_limit(monkeypatch):
    dataset = _ToyDataset()
    monkeypatch.setattr(datasets_package, "build_dataset", lambda _config: dataset)

    limited = datasets_package.build_ground_truth_dataset(
        {
            "DATA": {"NAME": "ToyDataset", "INPUTS": ["images"]},
            "DATALOADER": {"MAX_SAMPLES": 1},
        }
    )

    assert len(limited) == 1
    assert limited.sample_ids == ("toy-1",)


def test_offline_scoring_records_its_seed_without_claiming_prediction_seed(
    tmp_path, toy_public_runtime
):
    prediction_output = tmp_path / "prediction"
    prediction_args = [
        "--config", str(TRAIN_CONFIG),
        "--predict-only",
        "--output-dir", str(prediction_output),
    ]
    assert eval_tool.main(prediction_args) == 0
    seed = tmp_path / "seed.yaml"
    seed.write_text("RUN:\n  SEED: 7\n")
    output = tmp_path / "score"
    scoring_args = [
        "--config", str(TRAIN_CONFIG),
        "--config", str(seed),
        "--predictions", str(prediction_output / "predictions.jsonl"),
        "--eval-config", str(EVAL_CONFIG),
        "--output-dir", str(output),
    ]
    assert eval_tool.main(scoring_args) == 0
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["run"]["mode"] == "offline_evaluation"
    assert manifest["reproducibility"]["effective_seed"] == 7
    original = json.loads((prediction_output / "run_manifest.json").read_text())
    assert original["reproducibility"]["applied"] is False


def test_public_runners_keep_training_and_evaluation_configs_independent(
    tmp_path,
    toy_public_runtime,
):
    context, lifecycle, loader_calls = toy_public_runtime
    train_config = load_config(TRAIN_CONFIG)
    evaluation_config = load_config(EVAL_CONFIG)
    assert "EVALUATION" not in train_config
    assert "MODEL" not in evaluation_config
    assert train_config["DATA"]["SPLIT"] == "train"

    train_output = tmp_path / "train"
    assert train_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--output-dir",
            str(train_output),
            "--max-steps",
            "1",
        ]
    ) == 0
    checkpoint_path = train_output / "checkpoint.pt"
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["global_step"] == 1
    assert checkpoint["model"]["scale"].item() == pytest.approx(1.5)

    inference_override = tmp_path / "inference_override.yaml"
    inference_override.write_text(
        "OPTIMIZATION:\n  NAME: OptimizerMustNotBeConstructed\n",
        encoding="utf-8",
    )
    assert not hasattr(torch.optim, "OptimizerMustNotBeConstructed")
    evaluation_output = tmp_path / "evaluation"
    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--config",
            str(inference_override),
            "--eval-config",
            str(EVAL_CONFIG),
            "--output-dir",
            str(evaluation_output),
            "--checkpoint",
            str(checkpoint_path),
        ]
    ) == 0
    predictions_path = evaluation_output / "predictions.jsonl"
    records = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["sample_id"] for record in records] == ["toy-1", "toy-2"]
    assert [
        record["predictions"]["planning"]["trajectory"] for record in records
    ] == [[[1.5, 0.0]], [[3.0, 0.0]]]
    assert all(
        set(record["predictions"]["planning"])
        == {
            "trajectory",
            "interval_seconds",
            "coordinate_system",
            "representation",
        }
        for record in records
    )

    metrics_path = evaluation_output / "metrics" / "00_toy_eval.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["num_predictions"] == 2
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l1_loss"
    ] == 0.0

    assert loader_calls == [(context, True), (context, False)]
    assert lifecycle == [
        ("initialize", context),
        ("finalize", context),
        ("initialize", context),
        ("finalize", context),
    ]


@pytest.mark.parametrize(
    ("runner", "mode"),
    ((train_tool, "train"), (eval_tool, "evaluation")),
)
def test_gpu_diagnostics_come_from_trainer_model(
    tmp_path,
    toy_public_runtime,
    monkeypatch,
    runner,
    mode,
):
    components = models_package.resolve_model_components("toy")
    monkeypatch.setattr(components.model_class, "runtime_num_gpus", 2, raising=False)
    monkeypatch.setattr(components.model_class, "configured_num_gpus", 8, raising=False)
    monkeypatch.setattr(BaseTrainer, "runtime_num_gpus", 99, raising=False)
    monkeypatch.setattr(BaseTrainer, "configured_num_gpus", 999, raising=False)
    output_dir = tmp_path / mode
    arguments = ["--config", str(TRAIN_CONFIG), "--output-dir", str(output_dir)]
    if mode == "train":
        arguments.extend(("--max-steps", "1"))
    else:
        arguments.append("--predict-only")

    assert runner.main(arguments) == 0

    manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["run"]["runtime_num_gpus"] == 2
    assert manifest["run"]["configured_num_gpus"] == 8
