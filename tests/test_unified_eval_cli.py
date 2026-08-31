from __future__ import annotations

import json
from pathlib import Path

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
