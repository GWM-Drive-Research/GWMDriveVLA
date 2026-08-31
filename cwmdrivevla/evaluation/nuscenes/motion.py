"""UniDriveVLA nuScenes motion protocol without model-repository imports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator

MOTION_CLASSES = ("car", "pedestrian")
_CENTER_DISTANCE_THRESHOLD = 2.0
_TRAJECTORY_MISS_THRESHOLD = 2.0
_RECALL_BINS = 101
_MIN_RECALL = 0.1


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


def _metadata(payload: Mapping[str, Any], sample_id: str) -> None:
    if payload.get("coordinate_system") != "nuscenes_motion_official":
        raise ValueError(
            f"sample {sample_id!r} motion requires nuscenes_motion_official"
        )
    if payload.get("translation_coordinate_system") != "global_nuscenes":
        raise ValueError(
            f"sample {sample_id!r} motion translations require global_nuscenes"
        )
    if payload.get("trajectory_coordinate_system") != "nuscenes_lidar":
        raise ValueError(
            f"sample {sample_id!r} motion trajectories require nuscenes_lidar"
        )
    if payload.get("interval_seconds") != 0.5:
        raise ValueError(f"sample {sample_id!r} motion requires 0.5 second interval")
    if payload.get("representation") != "absolute":
        raise ValueError(f"sample {sample_id!r} motion requires absolute representation")


def _translation(value: Any, context: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or len(result) not in {2, 3} or not np.isfinite(result).all():
        raise ValueError(f"{context} translation requires finite x, y[, z]")
    return result[:2]


def _target_trajectory(value: Any, context: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.size == 0:
        return result.reshape(0, 2)
    if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
        raise ValueError(f"{context} target trajectory must have shape [T, 2]")
    return result


def _prediction_trajectory(value: Any, context: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (
        result.ndim != 3
        or result.shape[0] == 0
        or result.shape[2] != 2
        or not np.isfinite(result).all()
    ):
        raise ValueError(f"{context} prediction trajectory must have shape [M, T, 2]")
    return result


def _objects(payload: Mapping[str, Any], sample_id: str, *, prediction: bool) -> list[dict[str, Any]]:
    _metadata(payload, sample_id)
    translations = _list(payload.get("translations", []), "motion translations")
    labels = _list(payload.get("labels", []), "motion labels")
    trajectories = _list(payload.get("trajectories", []), "motion trajectories")
    scores = (
        _list(payload.get("detection_scores", []), "motion detection_scores")
        if prediction
        else [None] * len(translations)
    )
    if not (len(translations) == len(labels) == len(trajectories) == len(scores)):
        raise ValueError(f"sample {sample_id!r} motion field lengths must match")

    result = []
    for index, (translation, label, trajectory, score) in enumerate(
        zip(translations, labels, trajectories, scores, strict=True)
    ):
        if label not in MOTION_CLASSES:
            raise ValueError(f"sample {sample_id!r} motion class {label!r} is unsupported")
        item = {
            "sample_id": sample_id,
            "translation": _translation(translation, f"motion object {index}"),
            "label": str(label),
            "trajectory": (
                _prediction_trajectory(trajectory, f"motion object {index}")
                if prediction
                else _target_trajectory(trajectory, f"motion object {index}")
            ),
        }
        if prediction:
            score = float(score)
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"sample {sample_id!r} motion score must be in [0, 1]")
            item["score"] = score
        result.append(item)
    return result


def _prediction_metrics(target: np.ndarray, modes: np.ndarray) -> tuple[float, float, float]:
    if not len(target):
        return 0.0, 0.0, 0.0
    if modes.shape[1] < len(target):
        raise ValueError("motion prediction is shorter than its matched target")
    distances = np.linalg.norm(modes[:, : len(target)] - target[None], axis=2)
    return (
        float(distances.mean(axis=1).min()),
        float(distances[:, -1].min()),
        float(distances.max(axis=1).min() > _TRAJECTORY_MISS_THRESHOLD),
    )


def _trajectory_fde(target: np.ndarray, modes: np.ndarray, final_step: int = 12) -> float:
    if not len(target):
        return float("inf")
    step = min(len(target), final_step)
    if modes.shape[1] < step:
        raise ValueError("motion prediction is shorter than its matched target")
    return float(np.linalg.norm(modes[:, step - 1] - target[step - 1], axis=1).min())


def _cummean(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.cumsum(array) / np.arange(1, len(array) + 1)


def _match_class(
    targets_by_sample: Mapping[str, list[dict[str, Any]]],
    predictions: Sequence[dict[str, Any]],
    class_name: str,
) -> dict[str, float]:
    targets = {
        sample_id: [item for item in items if item["label"] == class_name]
        for sample_id, items in targets_by_sample.items()
    }
    npos = sum(len(items) for items in targets.values())
    indexed = [
        (index, item)
        for index, item in enumerate(predictions)
        if item["label"] == class_name
    ]
    selected = [
        item
        for _index, item in sorted(
            indexed, key=lambda value: (value[1]["score"], value[0]), reverse=True
        )
    ]
    if npos == 0:
        return {"epa": 0.0, "min_ade_err": 0.0, "min_fde_err": 0.0, "miss_rate_err": 0.0}

    taken: set[tuple[str, int]] = set()
    true_positive: list[int] = []
    false_positive: list[int] = []
    confidence: list[float] = []
    match_confidence: list[float] = []
    match_values = {"min_ade_err": [], "min_fde_err": [], "miss_rate_err": []}
    for prediction in selected:
        sample_id = prediction["sample_id"]
        best_distance = float("inf")
        best_index = None
        for index, target in enumerate(targets.get(sample_id, [])):
            if (sample_id, index) in taken:
                continue
            distance = float(np.linalg.norm(target["translation"] - prediction["translation"]))
            if distance < best_distance:
                best_distance = distance
                best_index = index
        matched = best_index is not None and best_distance < _CENTER_DISTANCE_THRESHOLD
        confidence.append(prediction["score"])
        true_positive.append(int(matched))
        false_positive.append(int(not matched))
        if matched:
            taken.add((sample_id, best_index))
            target = targets[sample_id][best_index]
            min_ade, min_fde, miss_rate = _prediction_metrics(
                target["trajectory"], prediction["trajectory"]
            )
            match_confidence.append(prediction["score"])
            match_values["min_ade_err"].append(min_ade)
            match_values["min_fde_err"].append(min_fde)
            match_values["miss_rate_err"].append(miss_rate)

    false_positive_count = int(sum(false_positive))
    trajectory_matches = 0
    taken.clear()
    for prediction in selected:
        sample_id = prediction["sample_id"]
        best_distance = float("inf")
        best_fde = float("inf")
        best_index = None
        for index, target in enumerate(targets.get(sample_id, [])):
            if (sample_id, index) in taken:
                continue
            distance = float(np.linalg.norm(target["translation"] - prediction["translation"]))
            if distance < best_distance:
                best_distance = distance
                best_index = index
                best_fde = _trajectory_fde(target["trajectory"], prediction["trajectory"])
        if (
            best_index is not None
            and best_distance < _CENTER_DISTANCE_THRESHOLD
            and best_fde < _TRAJECTORY_MISS_THRESHOLD
        ):
            taken.add((sample_id, best_index))
            trajectory_matches += 1
    epa = (trajectory_matches - 0.5 * false_positive_count) / npos

    if not match_confidence:
        return {"epa": float(epa), "min_ade_err": 1.0, "min_fde_err": 1.0, "miss_rate_err": 1.0}

    tp = np.cumsum(true_positive, dtype=np.float64)
    fp = np.cumsum(false_positive, dtype=np.float64)
    recall = tp / npos
    precision = tp / (tp + fp)
    recall_bins = np.linspace(0.0, 1.0, _RECALL_BINS)
    interpolated_confidence = np.interp(
        recall_bins, recall, np.asarray(confidence, dtype=np.float64), right=0.0
    )
    interpolated_values = {}
    for name, values in match_values.items():
        interpolated_values[name] = np.interp(
            interpolated_confidence[::-1],
            np.asarray(match_confidence, dtype=np.float64)[::-1],
            _cummean(values)[::-1],
        )[::-1]

    nonzero = np.flatnonzero(interpolated_confidence)
    last_index = int(nonzero[-1]) if len(nonzero) else 0
    first_index = round(100 * _MIN_RECALL) + 1
    result = {"epa": float(epa)}
    for name, values in interpolated_values.items():
        result[name] = (
            1.0 if last_index < first_index else float(values[first_index : last_index + 1].mean())
        )
    return result


class NuScenesMotionEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None or not callable(getattr(self.ground_truth, "get", None)):
            raise ValueError("nuScenes motion evaluation requires a ground-truth provider")

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        targets_by_sample = {}
        predictions = []
        for record in records:
            sample_id = record["sample_id"]
            target_payload = self.ground_truth.get(sample_id, "motion")
            prediction_payload = record["predictions"]["motion"]
            targets_by_sample[sample_id] = _objects(
                target_payload, sample_id, prediction=False
            )
            predictions.extend(_objects(prediction_payload, sample_id, prediction=True))

        result = {}
        for class_name in MOTION_CLASSES:
            metrics = _match_class(targets_by_sample, predictions, class_name)
            result.update({f"{class_name}_{name}": value for name, value in metrics.items()})
        return result


__all__ = ["MOTION_CLASSES", "NuScenesMotionEvaluator"]
