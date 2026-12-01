# Modified for GWMDriveVLA: package integration and release scope.
"""Official nuScenes detection submission and devkit evaluation."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..contracts import EvaluationKey, ProtocolEvaluator

DETECTION_CLASSES = {
    "car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian",
    "motorcycle", "bicycle", "traffic_cone", "barrier",
}
_META = {
    "use_camera": True,
    "use_lidar": False,
    "use_radar": False,
    "use_map": False,
    "use_external": False,
}


def _list(value: Any, context: str) -> list:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{context} must be a sequence")
    return list(value)


def _quaternion(yaw: float) -> list[float]:
    return [float(math.cos(yaw / 2.0)), 0.0, 0.0, float(math.sin(yaw / 2.0))]


def _validate_box_contract(payload: Mapping[str, Any], sample_id: str, task: str) -> None:
    if payload.get("coordinate_system") != "global_nuscenes":
        raise ValueError(f"sample {sample_id!r} {task} requires global_nuscenes coordinates")
    if payload.get("box_format") != "xyz_wlh_yaw_vxy":
        raise ValueError(f"sample {sample_id!r} {task} requires xyz_wlh_yaw_vxy boxes")


def format_detection_submission(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    results = {}
    for record in records:
        sample_id = record.get("sample_id")
        payload = record.get("predictions", {}).get("detection")
        if not isinstance(sample_id, str) or not isinstance(payload, Mapping):
            raise ValueError("detection record requires sample_id and detection prediction")
        _validate_box_contract(payload, sample_id, "detection")
        boxes = _list(payload.get("boxes_3d", []), f"sample {sample_id} boxes_3d")
        scores = _list(payload.get("scores", []), f"sample {sample_id} scores")
        labels = _list(payload.get("labels", []), f"sample {sample_id} labels")
        attributes = _list(
            payload.get("attributes", [""] * len(boxes)), f"sample {sample_id} attributes"
        )
        if not (len(boxes) == len(scores) == len(labels) == len(attributes)):
            raise ValueError(f"sample {sample_id!r} detection field lengths must match")
        formatted = []
        for index, (box, score, label, attribute) in enumerate(
            zip(boxes, scores, labels, attributes, strict=True)
        ):
            values = [float(value) for value in _list(box, f"detection box {index}")[:9]]
            score = float(score)
            if len(values) != 9 or not all(math.isfinite(value) for value in [*values, score]):
                raise ValueError(f"sample {sample_id!r} detection box {index} is invalid")
            if label not in DETECTION_CLASSES or not 0.0 <= score <= 1.0:
                raise ValueError(f"sample {sample_id!r} detection class or score is invalid")
            x, y, z, width, length, height, yaw, velocity_x, velocity_y = values
            formatted.append(
                {
                    "sample_token": sample_id,
                    "translation": [x, y, z],
                    "size": [width, length, height],
                    "rotation": _quaternion(yaw),
                    "velocity": [velocity_x, velocity_y],
                    "detection_name": str(label),
                    "detection_score": score,
                    "attribute_name": str(attribute),
                }
            )
        results[sample_id] = formatted
    return {"meta": dict(_META), "results": results}


def parse_detection_summary(summary: Mapping[str, Any]) -> dict[str, float]:
    try:
        errors = summary["tp_errors"]
        return {
            "nds": float(summary["nd_score"]),
            "map": float(summary["mean_ap"]),
            "mate": float(errors["trans_err"]),
            "mase": float(errors["scale_err"]),
            "maoe": float(errors["orient_err"]),
            "mave": float(errors["vel_err"]),
            "maae": float(errors["attr_err"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"incomplete nuScenes detection summary: {exc}") from exc


class OfficialDetectionScorer:
    def __init__(self, data_config: Mapping[str, Any]) -> None:
        self.root = Path(data_config.get("DATA_ROOT", data_config.get("data_root", "")))
        self.version = str(data_config.get("VERSION", data_config.get("version", "v1.0-trainval")))
        self.split = str(data_config.get("SPLIT", data_config.get("split", "val")))

    def score_submission(self, task: str, submission: Mapping[str, Any]) -> Mapping[str, Any]:
        if task != "detection":
            raise ValueError(task)
        if not self.root.is_dir():
            raise ValueError(f"nuScenes DATA_ROOT does not exist: {self.root}")
        try:
            from nuscenes.eval.detection.config import config_factory
            from nuscenes.eval.detection.evaluate import NuScenesEval
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise RuntimeError("nuScenes detection requires nuscenes-devkit") from exc
        with tempfile.TemporaryDirectory(prefix="gwmdrivevla_detection_") as directory:
            output = Path(directory)
            submission_path = output / "submission.json"
            submission_path.write_text(json.dumps(submission), encoding="utf-8")
            evaluator = NuScenesEval(
                NuScenes(version=self.version, dataroot=str(self.root), verbose=False),
                config=config_factory("detection_cvpr_2019"),
                result_path=str(submission_path),
                eval_set=self.split,
                output_dir=str(output),
                verbose=False,
            )
            evaluator.main(plot_examples=0, render_curves=False)
            return json.loads((output / "metrics_summary.json").read_text(encoding="utf-8"))


class NuScenesDetectionEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            self.ground_truth = OfficialDetectionScorer(self.data_config)
        if not callable(getattr(self.ground_truth, "score_submission", None)):
            raise TypeError("detection evaluator requires a submission scorer")

    def evaluate(self, records):
        summary = self.ground_truth.score_submission(
            "detection", format_detection_submission(records)
        )
        return parse_detection_summary(summary)


__all__ = [
    "DETECTION_CLASSES",
    "NuScenesDetectionEvaluator",
    "OfficialDetectionScorer",
    "format_detection_submission",
    "parse_detection_summary",
]
