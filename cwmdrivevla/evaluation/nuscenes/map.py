"""nuScenes vector-map AP with the official UniDriveVLA class convention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
    from scipy.spatial.distance import cdist as _cdist
except ImportError:  # Keep the NumPy-only evaluation environment supported.
    _cdist = None

from ..contracts import EvaluationKey, ProtocolEvaluator

MAP_CLASSES = ("divider", "ped_crossing", "boundary")
MAP_THRESHOLDS = (0.5, 1.0, 1.5)
_INTEGER_LABELS = {0: "ped_crossing", 1: "divider", 2: "boundary"}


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


def _label(value: Any, context: str) -> str:
    if isinstance(value, (int, np.integer)):
        value = _INTEGER_LABELS.get(int(value), value)
    if value not in MAP_CLASSES:
        raise ValueError(f"{context} has unsupported map class {value!r}")
    return str(value)


def _polyline(value: Any, context: str) -> np.ndarray:
    result = np.asarray(_list(value, context), dtype=np.float64)
    if result.ndim != 2 or result.shape[0] < 2 or result.shape[1] != 2:
        raise ValueError(f"{context} must have shape [N, 2], N >= 2")
    if not np.isfinite(result).all():
        raise ValueError(f"{context} contains non-finite coordinates")
    return result


def interpolate_polyline(value: Any, points: int = 200) -> np.ndarray:
    line = _polyline(value, "polyline")
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] == 0.0:
        return np.repeat(line[:1], points, axis=0)
    positions = np.linspace(0.0, cumulative[-1], points)
    return np.stack(
        [np.interp(positions, cumulative, line[:, axis]) for axis in range(2)], axis=1
    )


def symmetric_chamfer_distance(first: Any, second: Any) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    distances = (
        _cdist(first, second, metric="euclidean")
        if _cdist is not None
        else np.linalg.norm(first[:, None, :] - second[None, :, :], axis=-1)
    )
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2.0)


def _group(payload: Mapping[str, Any], sample_id: str, *, prediction: bool):
    if payload.get("coordinate_system") != "ego_x_forward_y_left":
        raise ValueError(f"sample {sample_id!r} map requires ego_x_forward_y_left")
    vectors = _list(payload.get("vectors", []), f"sample {sample_id} map vectors")
    labels = _list(payload.get("labels", []), f"sample {sample_id} map labels")
    scores = (
        _list(payload.get("scores", []), f"sample {sample_id} map scores")
        if prediction
        else [None] * len(vectors)
    )
    if not (len(vectors) == len(labels) == len(scores)):
        raise ValueError(f"sample {sample_id!r} map field lengths must match")
    result = {name: [] for name in MAP_CLASSES}
    for index, (vector, label, score) in enumerate(zip(vectors, labels, scores, strict=True)):
        class_name = _label(label, f"sample {sample_id}")
        line = interpolate_polyline(_polyline(vector, f"map vector {index}"))
        if prediction:
            score = float(score)
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"sample {sample_id!r} map score must be in [0, 1]")
            result[class_name].append((line, score))
        else:
            result[class_name].append(line)
    return result


def _average_precision(outcomes: list[tuple[float, bool]], count: int) -> float:
    if count == 0 or not outcomes:
        return 0.0
    scores = np.asarray([score for score, _match in outcomes], dtype=np.float64)
    matches = np.asarray([match for _score, match in outcomes], dtype=np.bool_)
    order = np.argsort(-scores)
    true_positive = np.cumsum(matches[order], dtype=np.float64)
    false_positive = np.cumsum(~matches[order], dtype=np.float64)
    recall = true_positive / count
    precision = true_positive / np.maximum(true_positive + false_positive, 1.0)
    # Exact area-under-PR interpolation used by UniDriveVLA's mean_ap.py.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(mpre) - 1, 0, -1):
        mpre[index - 1] = max(mpre[index - 1], mpre[index])
    changes = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))


class NuScenesMapEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None or not callable(getattr(self.ground_truth, "get", None)):
            raise ValueError("nuScenes map evaluation requires a ground-truth provider")

    def evaluate(self, records):
        predictions = {}
        targets = {}
        for record in records:
            sample_id = record["sample_id"]
            predictions[sample_id] = _group(
                record["predictions"]["map"], sample_id, prediction=True
            )
            targets[sample_id] = _group(
                self.ground_truth.get(sample_id, "map"), sample_id, prediction=False
            )
        class_ap = {}
        for class_name in MAP_CLASSES:
            count = sum(len(value[class_name]) for value in targets.values())
            threshold_outcomes = [[] for _ in MAP_THRESHOLDS]
            for sample_id, target in targets.items():
                target_lines = target[class_name]
                sample_predictions = predictions[sample_id][class_name]
                scores = np.asarray(
                    [score for _line, score in sample_predictions], dtype=np.float64
                )
                order = np.argsort(-scores)
                # Geometry is threshold-independent. Retain only one sample's
                # pairwise distances so memory does not grow with dataset size.
                pair_distances = [
                    np.asarray([symmetric_chamfer_distance(line, item)
                                for item in target_lines])
                    for line, _score in sample_predictions
                ]
                for threshold, outcomes in zip(MAP_THRESHOLDS, threshold_outcomes, strict=True):
                    covered = np.zeros(len(target_lines), dtype=bool)
                    matches = np.zeros(len(sample_predictions), dtype=np.bool_)
                    for prediction_index in order:
                        distances = pair_distances[prediction_index]
                        if len(distances):
                            closest = int(np.argmax(-distances))
                            match = (
                                closest
                                if distances[closest] <= threshold and not covered[closest]
                                else None
                            )
                        else:
                            match = None
                        if match is not None:
                            covered[match] = True
                            matches[prediction_index] = True
                    outcomes.extend(
                        (float(score), bool(match))
                        for score, match in zip(scores, matches, strict=True)
                    )
            threshold_ap = [_average_precision(outcomes, count) for outcomes in threshold_outcomes]
            class_ap[class_name] = float(np.mean(threshold_ap))
        return {
            "divider_ap": class_ap["divider"],
            "ped_crossing_ap": class_ap["ped_crossing"],
            "boundary_ap": class_ap["boundary"],
            "map": float(np.mean(list(class_ap.values()))),
        }


__all__ = [
    "MAP_CLASSES",
    "MAP_THRESHOLDS",
    "NuScenesMapEvaluator",
    "interpolate_polyline",
    "symmetric_chamfer_distance",
]
