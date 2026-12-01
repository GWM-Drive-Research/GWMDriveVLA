"""UniDriveVLA Bench2Drive open-loop planning protocol."""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator
from ..ground_truth import GroundTruthProvider
from ..metrics import as_numpy

_FUTURE_STEPS = 6
_HORIZONS = {"1s": 2, "2s": 4, "3s": 6}
_BEV_RESOLUTION = np.array([0.5, 0.5], dtype=np.float64)
_BEV_START = np.array([-49.75, -49.75], dtype=np.float64)
_BEV_DIMENSION = np.array([200, 200], dtype=np.int64)
_EGO_WIDTH = 1.85
_EGO_LENGTH = 4.084


def _trajectory(value: Any, sample_id: str, field: str) -> np.ndarray:
    result = as_numpy(value, dtype=np.float64)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 2 or result.shape[0] != 6 or result.shape[1] < 2:
        raise ValueError(f"sample {sample_id!r} {field} must have shape [6, D], D >= 2")
    result = result[:, :2]
    if not np.isfinite(result).all():
        raise ValueError(f"sample {sample_id!r} {field} must contain finite values")
    return result


def _mask(value: Any, sample_id: str) -> np.ndarray:
    result = as_numpy(value)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim not in {1, 2} or result.shape[0] != 6:
        raise ValueError(f"sample {sample_id!r} planning mask must contain 6 steps")
    return result


def _occupancy(value: Any, sample_id: str) -> np.ndarray:
    result = as_numpy(value).astype(bool, copy=False)
    if result.ndim == 4 and result.shape[0] == 1:
        result = result[0]
    if result.shape != (6, 200, 200):
        raise ValueError(
            f"sample {sample_id!r} UniDriveVLA occupancy must have shape [6, 200, 200]"
        )
    return result


def _footprint_offsets() -> np.ndarray:
    try:
        from skimage.draw import polygon
    except ImportError as exc:
        raise RuntimeError("Bench2Drive planning collision requires scikit-image") from exc
    points = np.array(
        [
            [-_EGO_LENGTH / 2.0 + 0.5, _EGO_WIDTH / 2.0],
            [_EGO_LENGTH / 2.0 + 0.5, _EGO_WIDTH / 2.0],
            [_EGO_LENGTH / 2.0 + 0.5, -_EGO_WIDTH / 2.0],
            [-_EGO_LENGTH / 2.0 + 0.5, -_EGO_WIDTH / 2.0],
        ]
    )
    points = (points - _BEV_START) / _BEV_RESOLUTION
    points[:, [0, 1]] = points[:, [1, 0]]
    rows, columns = polygon(points[:, 1], points[:, 0])
    return np.stack([rows, columns], axis=-1)


def _single_box_collision(trajectory: np.ndarray, occupancy: np.ndarray) -> np.ndarray:
    translated = (
        trajectory[:, None, [1, 0]] / _BEV_RESOLUTION
        + _footprint_offsets()[None]
    )
    rows = np.clip(
        (_BEV_DIMENSION[0] - translated[:, :, 0]).astype(np.int64),
        0,
        _BEV_DIMENSION[0] - 1,
    )
    columns = np.clip(
        translated[:, :, 1].astype(np.int64), 0, _BEV_DIMENSION[1] - 1
    )
    return np.asarray(
        [occupancy[step, rows[step], columns[step]].any() for step in range(6)]
    )


def bench2drive_collision_steps(
    prediction: Any, target: Any, occupancy: Any
) -> tuple[np.ndarray, np.ndarray]:
    prediction_array = _trajectory(prediction, "<array>", "prediction")
    target_array = _trajectory(target, "<array>", "target")
    occupancy_array = _occupancy(occupancy, "<array>")
    target_box = _single_box_collision(target_array, occupancy_array)
    prediction_box = _single_box_collision(prediction_array, occupancy_array)
    x = prediction_array[:, 0]
    y = prediction_array[:, 1]
    rows = ((-_BEV_START[0] / 2.0 - y) / _BEV_RESOLUTION[0]).astype(np.int64)
    columns = ((-_BEV_START[1] / 2.0 + x) / _BEV_RESOLUTION[1]).astype(np.int64)
    valid = (
        (rows >= 0)
        & (rows < _BEV_DIMENSION[0])
        & (columns >= 0)
        & (columns < _BEV_DIMENSION[1])
        & ~target_box
    )
    point = np.zeros(6, dtype=np.float64)
    steps = np.flatnonzero(valid)
    point[steps] = occupancy_array[steps, rows[steps], columns[steps]]
    box = (prediction_box & ~target_box).astype(np.float64)
    return point, box


def bench2drive_prefix_l2(prediction: Any, target: Any) -> dict[str, float]:
    prediction_array = _trajectory(prediction, "<array>", "prediction")
    target_array = _trajectory(target, "<array>", "target")
    distance = np.linalg.norm(prediction_array - target_array, axis=-1)
    return {
        horizon: float(distance[:end].mean()) for horizon, end in _HORIZONS.items()
    }


def _case_get(mapping: Mapping[str, Any], name: str):
    for key, value in mapping.items():
        if str(key).upper() == name:
            return value
    return None


class _OfficialPlanningAssetProvider(GroundTruthProvider):
    def __init__(self, data_config: Mapping[str, Any]) -> None:
        assets = _case_get(data_config, "ASSETS")
        if not isinstance(assets, Mapping):
            raise ValueError("DATA.ASSETS must be configured for Bench2Drive planning")
        names = {
            "trajectory": "PLANNING_GT_TRAJECTORY",
            "mask": "PLANNING_GT_MASK",
            "occupancy": "PLANNING_OCCUPANCY_UNIDRIVEVLA",
        }
        self.values = {}
        for field, name in names.items():
            source = _case_get(assets, name)
            if not source:
                raise ValueError(f"DATA.ASSETS.{name} is required")
            path = Path(source)
            if not path.is_file():
                raise ValueError(f"evaluation asset does not exist: {name}={path}")
            with path.open("rb") as handle:
                value = pickle.load(handle)  # noqa: S301 - trusted official local asset
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must contain a sample-id mapping")
            self.values[field] = value

    def get(self, sample_id: str, task: str) -> Mapping[str, Any]:
        if task != "planning":
            raise KeyError(task)
        try:
            return {
                "trajectory": self.values["trajectory"][sample_id],
                "mask": self.values["mask"][sample_id],
                "occupancy": self.values["occupancy"][sample_id],
                "interval_seconds": 0.5,
                "coordinate_system": "x_forward_y_left_z_up",
                "representation": "absolute",
            }
        except KeyError as exc:
            raise KeyError(f"official planning assets have no sample {sample_id!r}") from exc


class Bench2DrivePlanningEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            self.ground_truth = _OfficialPlanningAssetProvider(self.data_config)

    @staticmethod
    def _validate_metadata(payload: Mapping[str, Any], sample_id: str, owner: str) -> None:
        if payload.get("interval_seconds") != 0.5:
            raise ValueError(f"sample {sample_id!r} {owner} requires 0.5 second interval")
        if payload.get("coordinate_system") != "x_forward_y_left_z_up":
            raise ValueError(f"sample {sample_id!r} {owner} requires x_forward_y_left_z_up")
        if payload.get("representation") != "absolute":
            raise ValueError(f"sample {sample_id!r} {owner} requires absolute representation")

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        totals = {
            metric: {horizon: 0.0 for horizon in _HORIZONS}
            for metric in ("l2", "point_collision", "box_collision")
        }
        valid_samples = 0
        for record in records:
            sample_id = record["sample_id"]
            prediction_payload = record["predictions"]["planning"]
            target_payload = self.ground_truth.get(sample_id, "planning")
            self._validate_metadata(prediction_payload, sample_id, "prediction")
            self._validate_metadata(target_payload, sample_id, "target")
            prediction = _trajectory(
                prediction_payload.get("trajectory"), sample_id, "prediction"
            )
            target = _trajectory(target_payload.get("trajectory"), sample_id, "target")
            if not bool(np.all(_mask(target_payload.get("mask"), sample_id) == 1)):
                continue
            occupancy = _occupancy(target_payload.get("occupancy"), sample_id)
            valid_samples += 1
            l2 = bench2drive_prefix_l2(prediction, target)
            point, box = bench2drive_collision_steps(prediction, target, occupancy)
            for horizon, end in _HORIZONS.items():
                totals["l2"][horizon] += l2[horizon]
                totals["point_collision"][horizon] += float(point[:end].mean())
                totals["box_collision"][horizon] += float(box[:end].mean())
        if not valid_samples:
            raise ValueError("Bench2Drive planning has no fully valid future samples")
        result = {}
        for metric, horizons in totals.items():
            suffix = "_rate" if "collision" in metric else ""
            for horizon, value in horizons.items():
                result[f"{metric}_{horizon}{suffix}"] = value / valid_samples
        return result


__all__ = [
    "Bench2DrivePlanningEvaluator",
    "bench2drive_collision_steps",
    "bench2drive_prefix_l2",
]
