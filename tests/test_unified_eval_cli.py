from __future__ import annotations

import json
from pathlib import Path

import torch
import pytest

import cwmdrivevla.evaluation.cli as evaluation_cli
from cwmdrivevla.engine.distributed import DistributedContext
from tools import eval as eval_tool

from tests.test_public_runner_wiring import (
    EVAL_CONFIG,
    TRAIN_CONFIG,
    toy_public_runtime,
)


def _records(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_toy_predictions(path: Path) -> None:
    records = []
    for index, value in ((1, 1.5), (2, 3.0)):
        records.append(
            {
                "sample_id": f"toy-{index}",
                "predictions": {
                    "action_prediction": {
                        "action": [[value, 0.0]],
                        "trajectory": [[value, 0.0]],
                        "camera_route": 0,
                        "scenario_route": 0,
                    }
                },
            }
        )
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _evaluation_without_ground_truth(tmp_path: Path) -> Path:
    path = tmp_path / "toy_eval_without_ground_truth.yaml"
    path.write_text(
        """\
DATA:
  NAME: bench2drive
  VERSION: v1
  SPLIT: val
  GROUND_TRUTH_SOURCE: dataset
EVALUATION:
  TASKS:
    - NAME: action_prediction
      PROTOCOLS:
        - NAME: drivemoe
          VERSION: "1"
          OFFICIAL_BATCH_SIZE: 32
          ACTION_THRESHOLDS: [0.05, 0.1, 0.2, 0.3, 0.5]
""",
        encoding="utf-8",
    )
    return path


def test_dataset_ground_truth_requires_explicit_protocol_opt_in():
    provider = object()
    opted_in = {
        "DATA": {"GROUND_TRUTH_SOURCE": "dataset"},
        "EVALUATION": {"TASKS": [{"NAME": "motion"}]},
    }
    external = {
        "DATA": {},
        "EVALUATION": {"TASKS": [{"NAME": "detection"}]},
    }

    assert evaluation_cli._dataset_ground_truth_context(opted_in, provider) == {
        "motion": provider
    }
    assert evaluation_cli._dataset_ground_truth_context(external, provider) is None


def test_only_dataset_opted_in_evaluations_collect_online_targets(tmp_path):
    dataset_evaluation = _evaluation_without_ground_truth(tmp_path)

    assert evaluation_cli._requires_dataset_ground_truth([dataset_evaluation])
    assert not evaluation_cli._requires_dataset_ground_truth([EVAL_CONFIG])


def test_eval_predicts_and_scores_one_or_more_protocol_configs(
    tmp_path, toy_public_runtime
):
    output = tmp_path / "combined"

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--eval-config",
            str(EVAL_CONFIG),
            "--eval-config",
            str(EVAL_CONFIG),
            "--output-dir",
            str(output),
        ]
    ) == 0

    assert [record["sample_id"] for record in _records(output / "predictions.jsonl")] == [
        "toy-1",
        "toy-2",
    ]
    metric_paths = sorted((output / "metrics").glob("[0-9][0-9]_*.json"))
    assert [path.name for path in metric_paths] == [
        "00_toy_eval.json",
        "01_toy_eval.json",
    ]
    index = json.loads((output / "metrics" / "index.json").read_text(encoding="utf-8"))
    assert index["schema_version"] == 1
    assert len(index["evaluations"]) == 2
    assert all(item["num_predictions"] == 2 for item in index["evaluations"])


def test_eval_predicts_and_scores_from_dataset_targets_without_gt_asset(
    tmp_path, toy_public_runtime
):
    output = tmp_path / "online_dataset_ground_truth"
    evaluation = _evaluation_without_ground_truth(tmp_path)

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--eval-config",
            str(evaluation),
            "--output-dir",
            str(output),
        ]
    ) == 0

    metrics = json.loads(
        (output / "metrics" / "00_toy_eval_without_ground_truth.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l1_loss"
    ] == 0.0
    manifest = json.loads(
        (output / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert [Path(item["path"]).name for item in manifest["config_sources"]] == [
        TRAIN_CONFIG.name,
        evaluation.name,
    ]
    assert all("targets" not in record for record in _records(output / "predictions.jsonl"))


def test_eval_predict_only_exports_canonical_records_without_metrics(
    tmp_path, toy_public_runtime
):
    output = tmp_path / "predict_only"

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--predict-only",
            "--output-dir",
            str(output),
        ]
    ) == 0

    assert len(_records(output / "predictions.jsonl")) == 2
    assert not (output / "metrics").exists()


def test_eval_scores_existing_predictions_without_building_a_dataset(
    tmp_path, toy_public_runtime
):
    _context, lifecycle, loader_calls = toy_public_runtime
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in (
                {
                    "sample_id": "toy-1",
                    "predictions": {
                        "action_prediction": {
                            "action": [[1.5, 0.0]],
                            "trajectory": [[1.5, 0.0]],
                            "camera_route": 0,
                            "scenario_route": 0,
                        }
                    },
                },
                {
                    "sample_id": "toy-2",
                    "predictions": {
                        "action_prediction": {
                            "action": [[3.0, 0.0]],
                            "trajectory": [[3.0, 0.0]],
                            "camera_route": 0,
                            "scenario_route": 0,
                        }
                    },
                },
            )
        ),
        encoding="utf-8",
    )
    output = tmp_path / "offline"

    assert eval_tool.main(
        [
            "--predictions",
            str(predictions),
            "--eval-config",
            str(EVAL_CONFIG),
            "--output-dir",
            str(output),
        ]
    ) == 0

    assert loader_calls == []
    assert lifecycle == []
    metrics = json.loads(
        (output / "metrics" / "00_toy_eval.json").read_text(encoding="utf-8")
    )
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l1_loss"
    ] == 0.0
    assert not (output / "predictions.jsonl").exists()


def test_offline_explicit_gt_skips_experiment_dataset(
    tmp_path, toy_public_runtime, monkeypatch
):
    predictions = tmp_path / "predictions.jsonl"
    _write_toy_predictions(predictions)

    def fail_if_built(_config):
        raise AssertionError("explicit GT evaluation must not build the Dataset")

    import cwmdrivevla.datasets as datasets_package

    monkeypatch.setattr(
        datasets_package, "build_ground_truth_dataset", fail_if_built
    )

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--predictions",
            str(predictions),
            "--eval-config",
            str(EVAL_CONFIG),
            "--output-dir",
            str(tmp_path / "offline_explicit_gt"),
        ]
    ) == 0


def test_eval_scores_existing_predictions_from_experiment_dataset_targets(
    tmp_path, toy_public_runtime
):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in (
                {
                    "sample_id": "toy-1",
                    "predictions": {
                        "action_prediction": {
                            "action": [[1.0, 0.0]],
                            "trajectory": [[1.0, 0.0]],
                            "camera_route": 0,
                            "scenario_route": 0,
                        }
                    },
                },
                {
                    "sample_id": "toy-2",
                    "predictions": {
                        "action_prediction": {
                            "action": [[2.0, 0.0]],
                            "trajectory": [[2.0, 0.0]],
                            "camera_route": 0,
                            "scenario_route": 0,
                        }
                    },
                },
            )
        ),
        encoding="utf-8",
    )
    evaluation = _evaluation_without_ground_truth(tmp_path)
    output = tmp_path / "offline_dataset_ground_truth"

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--predictions",
            str(predictions),
            "--eval-config",
            str(evaluation),
            "--output-dir",
            str(output),
        ]
    ) == 0

    metrics = json.loads(
        (output / "metrics" / "00_toy_eval_without_ground_truth.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["results"][
        "action_prediction/drivemoe@1/trajectory_l1_loss"
    ] == 0.0
    manifest = json.loads(
        (output / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert [Path(item["path"]).name for item in manifest["config_sources"]] == [
        TRAIN_CONFIG.name,
        evaluation.name,
    ]


def test_offline_dataset_ground_truth_still_checks_full_split_coverage(
    tmp_path, toy_public_runtime
):
    predictions = tmp_path / "partial_predictions.jsonl"
    predictions.write_text(
        json.dumps(
            {
                "sample_id": "toy-1",
                "predictions": {
                    "action_prediction": {
                        "action": [[1.0, 0.0]],
                        "trajectory": [[1.0, 0.0]],
                        "camera_route": 0,
                        "scenario_route": 0,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="coverage mismatch"):
        eval_tool.main(
            [
                "--config",
                str(TRAIN_CONFIG),
                "--predictions",
                str(predictions),
                "--eval-config",
                str(_evaluation_without_ground_truth(tmp_path)),
                "--output-dir",
                str(tmp_path / "partial_offline"),
            ]
        )


def test_non_main_prediction_rank_does_not_write_or_score(
    tmp_path, toy_public_runtime, monkeypatch
):
    _context, lifecycle, _loader_calls = toy_public_runtime
    worker = DistributedContext(False, 1, 2, 1, torch.device("cpu"), None)
    monkeypatch.setattr(evaluation_cli, "initialize_distributed", lambda: worker)
    output = tmp_path / "worker"

    assert eval_tool.main(
        [
            "--config",
            str(TRAIN_CONFIG),
            "--eval-config",
            str(EVAL_CONFIG),
            "--output-dir",
            str(output),
        ]
    ) == 0

    assert not output.exists()
    assert lifecycle[-1] == ("finalize", worker)


def test_tools_directory_preserves_train_eval_and_the_sequence_helper():
    tools_dir = Path(__file__).resolve().parents[1] / "tools"

    assert {path.name for path in tools_dir.glob("*.py")} == {
        "train.py", "eval.py", "train_test_sequence.py",
    }
