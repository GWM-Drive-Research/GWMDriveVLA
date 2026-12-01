# Modified for GWMDriveVLA: package integration and release scope.
"""Official nuScenes tracking submission and devkit evaluation."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..contracts import EvaluationKey, ProtocolEvaluator
from .detection import _META, _list, _quaternion, _validate_box_contract

TRACKING_CLASSES = {"bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck"}


def format_tracking_submission(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    results = {}
    for record in records:
        sample_id = record.get("sample_id")
        payload = record.get("predictions", {}).get("tracking")
        if not isinstance(sample_id, str) or not isinstance(payload, Mapping):
            raise ValueError("tracking record requires sample_id and tracking prediction")
        _validate_box_contract(payload, sample_id, "tracking")
        boxes = _list(payload.get("boxes_3d", []), f"sample {sample_id} boxes_3d")
        scores = _list(payload.get("scores", []), f"sample {sample_id} scores")
        labels = _list(payload.get("labels", []), f"sample {sample_id} labels")
        track_ids = [
            str(value) for value in _list(payload.get("track_ids", []), f"sample {sample_id} track_ids")
        ]
        if not (len(boxes) == len(scores) == len(labels) == len(track_ids)):
            raise ValueError(f"sample {sample_id!r} tracking field lengths must match")
        if len(set(track_ids)) != len(track_ids):
            raise ValueError(f"sample {sample_id!r} has duplicate tracking_id")
        formatted = []
        for index, (box, score, label, track_id) in enumerate(
            zip(boxes, scores, labels, track_ids, strict=True)
        ):
            values = [float(value) for value in _list(box, f"tracking box {index}")[:9]]
            score = float(score)
            if len(values) != 9 or not all(math.isfinite(value) for value in [*values, score]):
                raise ValueError(f"sample {sample_id!r} tracking box {index} is invalid")
            if label not in TRACKING_CLASSES or not track_id or not 0.0 <= score <= 1.0:
                raise ValueError(f"sample {sample_id!r} tracking class, id, or score is invalid")
            x, y, z, width, length, height, yaw, velocity_x, velocity_y = values
            formatted.append(
                {
                    "sample_token": sample_id,
                    "translation": [x, y, z],
                    "size": [width, length, height],
                    "rotation": _quaternion(yaw),
                    "velocity": [velocity_x, velocity_y],
                    "tracking_id": track_id,
                    "tracking_name": str(label),
                    "tracking_score": score,
                }
            )
        results[sample_id] = formatted
    return {"meta": dict(_META), "results": results}


def parse_tracking_summary(summary: Mapping[str, Any]) -> dict[str, float]:
    names = ("amota", "amotp", "recall", "motar", "mota", "motp", "ids")
    try:
        return {name: float(summary[name]) for name in names}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"incomplete nuScenes tracking summary: {exc}") from exc


class OfficialTrackingScorer:
    def __init__(self, data_config: Mapping[str, Any]) -> None:
        self.root = Path(data_config.get("DATA_ROOT", data_config.get("data_root", "")))
        self.version = str(data_config.get("VERSION", data_config.get("version", "v1.0-trainval")))
        self.split = str(data_config.get("SPLIT", data_config.get("split", "val")))

    def score_submission(self, task: str, submission: Mapping[str, Any]) -> Mapping[str, Any]:
        if task != "tracking":
            raise ValueError(task)
        if not self.root.is_dir():
            raise ValueError(f"nuScenes DATA_ROOT does not exist: {self.root}")
        try:
            from nuscenes.eval.tracking.config import config_factory
            from nuscenes.eval.tracking.evaluate import TrackingEval
        except ImportError as exc:
            raise RuntimeError("nuScenes tracking requires nuscenes-devkit") from exc
        with tempfile.TemporaryDirectory(prefix="gwmdrivevla_tracking_") as directory:
            output = Path(directory)
            submission_path = output / "submission.json"
            submission_path.write_text(json.dumps(submission), encoding="utf-8")
            evaluator = TrackingEval(
                config=config_factory("tracking_nips_2019"),
                result_path=str(submission_path),
                eval_set=self.split,
                output_dir=str(output),
                nusc_version=self.version,
                nusc_dataroot=str(self.root),
                verbose=False,
            )
            evaluator.main(render_curves=False)
            return json.loads((output / "metrics_summary.json").read_text(encoding="utf-8"))


class NuScenesTrackingEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            self.ground_truth = OfficialTrackingScorer(self.data_config)
        if not callable(getattr(self.ground_truth, "score_submission", None)):
            raise TypeError("tracking evaluator requires a submission scorer")

    def evaluate(self, records):
        summary = self.ground_truth.score_submission(
            "tracking", format_tracking_submission(records)
        )
        return parse_tracking_summary(summary)


__all__ = [
    "NuScenesTrackingEvaluator",
    "OfficialTrackingScorer",
    "TRACKING_CLASSES",
    "format_tracking_submission",
    "parse_tracking_summary",
]
