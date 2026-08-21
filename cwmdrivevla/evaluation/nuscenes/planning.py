"""Official UniAD/ST-P3 nuScenes open-loop planning protocols."""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator
from ..ground_truth import GroundTruthProvider
from ..metrics import as_numpy, masked_l2_steps

_FUTURE_STEPS = 6
_INTERVAL_SECONDS = 0.5
_HORIZONS = {"1s": 2, "2s": 4, "3s": 6}
_BEV_RESOLUTION = np.array([0.5, 0.5], dtype=np.float64)
_BEV_START = np.array([-49.75, -49.75], dtype=np.float64)
_BEV_DIMENSION = np.array([200, 200], dtype=np.int64)
_EGO_WIDTH = 1.85
_EGO_LENGTH = 4.084


def _case_get(mapping: Mapping[str, Any], name: str, default=None):
    for key, value in mapping.items():
        if str(key).upper() == name.upper():
            return value
    return default


def _normalize_trajectory(value: Any, sample_id: str, field: str) -> np.ndarray:
    trajectory = as_numpy(value, dtype=np.float64)
    if trajectory.ndim == 3 and trajectory.shape[0] == 1:
        trajectory = trajectory[0]
    if trajectory.ndim != 2 or trajectory.shape[1] < 2:
        raise ValueError(
            f"sample {sample_id!r} {field} must have shape [T, D], T >= 6, D >= 2"
        )
    if trajectory.shape[0] < _FUTURE_STEPS:
        raise ValueError(f"sample {sample_id!r} {field} must contain at least 6 steps")
    return trajectory[:_FUTURE_STEPS, :2]


def _normalize_mask(value: Any, sample_id: str) -> np.ndarray:
    mask = as_numpy(value, dtype=np.float64)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim == 1:
        mask = mask[:, None]
    if mask.ndim != 2 or mask.shape[0] < _FUTURE_STEPS:
        raise ValueError(f"sample {sample_id!r} planning mask must contain at least 6 steps")
    mask = mask[:_FUTURE_STEPS]
    if mask.shape[1] == 1:
        mask = np.repeat(mask, 2, axis=1)
    if mask.shape[1] < 2:
        raise ValueError(f"sample {sample_id!r} planning mask must cover x/y")
    return mask[:, :2]


def _canonical_coordinates(
    trajectory: np.ndarray, coordinate_system: Any, sample_id: str
) -> np.ndarray:
    if coordinate_system == "x_forward_y_left_z_up":
        return trajectory
    if coordinate_system == "x_right_y_forward":
        result = trajectory.copy()
        result[:, 0] = trajectory[:, 1]
        result[:, 1] = -trajectory[:, 0]
        return result
    raise ValueError(
        f"sample {sample_id!r} has unsupported planning coordinate system {coordinate_system!r}"
    )


def _occupancy(value: Any, sample_id: str, protocol: str) -> np.ndarray:
    result = as_numpy(value).astype(bool, copy=False)
    if result.ndim == 4 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 3:
        raise ValueError(
            f"sample {sample_id!r} {protocol} occupancy must have shape [6 or 7, H, W]"
        )
    if result.shape[0] == _FUTURE_STEPS + 1:
        result = result[1:]
    if result.shape[0] != _FUTURE_STEPS:
        raise ValueError(
            f"sample {sample_id!r} {protocol} occupancy must contain 6 future frames"
        )
    if protocol == "stp3":
        result = np.flip(result, axis=(-1, -2))
    elif protocol == "uniad":
        result = np.flip(result, axis=-1)
    else:
        raise ValueError(f"unsupported nuScenes planning protocol {protocol!r}")
    return np.ascontiguousarray(result)


def _vehicle_footprint_offsets() -> np.ndarray:
    try:
        from skimage.draw import polygon
    except ImportError as exc:
        raise RuntimeError(
            "nuScenes planning collision metrics require the optional scikit-image package"
        ) from exc
    points = np.array(
        [
            [-_EGO_LENGTH / 2.0 + 0.5, _EGO_WIDTH / 2.0],
            [_EGO_LENGTH / 2.0 + 0.5, _EGO_WIDTH / 2.0],
            [_EGO_LENGTH / 2.0 + 0.5, -_EGO_WIDTH / 2.0],
            [-_EGO_LENGTH / 2.0 + 0.5, -_EGO_WIDTH / 2.0],
        ],
        dtype=np.float64,
    )
    points = (points - _BEV_START) / _BEV_RESOLUTION
    points[:, [0, 1]] = points[:, [1, 0]]
    rows, columns = polygon(points[:, 1], points[:, 0])
    return np.stack([rows, columns], axis=-1)


def _single_box_collision(trajectory: np.ndarray, occupancy: np.ndarray) -> np.ndarray:
    offsets = _vehicle_footprint_offsets()
    grid_translation = trajectory[:, [1, 0]] / _BEV_RESOLUTION
    translated = grid_translation[:, None, :] + offsets[None, :, :]
    rows = np.clip(translated[:, :, 0].astype(np.int64), 0, occupancy.shape[1] - 1)
    columns = np.clip(
        translated[:, :, 1].astype(np.int64), 0, occupancy.shape[2] - 1
    )
    return np.asarray(
        [
            bool(occupancy[step, rows[step], columns[step]].any())
            for step in range(_FUTURE_STEPS)
        ]
    )


def collision_steps(
    prediction: np.ndarray, target: np.ndarray, occupancy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the official PlanningMetric point and ego-box collision steps."""

    signed_prediction = prediction * np.array([-1.0, 1.0])
    signed_target = target * np.array([-1.0, 1.0])
    target_box_collision = _single_box_collision(signed_target, occupancy)
    prediction_box_collision = _single_box_collision(signed_prediction, occupancy)
    y_index = ((signed_prediction[:, 1] - _BEV_START[0]) / _BEV_RESOLUTION[0]).astype(
        np.int64
    )
    x_index = ((signed_prediction[:, 0] - _BEV_START[1]) / _BEV_RESOLUTION[1]).astype(
        np.int64
    )
    in_bounds = (
        (y_index >= 0)
        & (y_index < occupancy.shape[1])
        & (x_index >= 0)
        & (x_index < occupancy.shape[2])
    )
    valid = in_bounds & ~target_box_collision
    point = np.zeros(_FUTURE_STEPS, dtype=np.float64)
    steps = np.flatnonzero(valid)
    point[steps] = occupancy[steps, y_index[steps], x_index[steps]].astype(np.float64)
    box = (prediction_box_collision & ~target_box_collision).astype(np.float64)
    return point, box


def _aggregate(values: np.ndarray, protocol: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, end in _HORIZONS.items():
        result[name] = (
            float(values[end - 1]) if protocol == "uniad" else float(values[:end].mean())
        )
    result["avg"] = float(np.mean([result[name] for name in _HORIZONS]))
    return result


class _OfficialPlanningAssetProvider(GroundTruthProvider):
    def __init__(self, data_config: Mapping[str, Any], protocol: str) -> None:
        assets = _case_get(data_config, "ASSETS", {})
        if not isinstance(assets, Mapping):
            raise ValueError("DATA.ASSETS must be a mapping")
        required = {
            "trajectory": "PLANNING_GT_TRAJECTORY",
            "mask": "PLANNING_GT_MASK",
            "occupancy": f"PLANNING_OCCUPANCY_{protocol.upper()}",
        }
        self.values: dict[str, Mapping[str, Any]] = {}
        for field, asset_name in required.items():
            path_value = _case_get(assets, asset_name)
            if not path_value:
                raise ValueError(f"DATA.ASSETS.{asset_name} is required")
            path = Path(path_value)
            if not path.is_file():
                raise ValueError(f"evaluation asset does not exist: {asset_name}={path}")
            with path.open("rb") as handle:
                value = pickle.load(handle)  # noqa: S301 - trusted official local asset
            if not isinstance(value, Mapping):
                raise ValueError(f"{asset_name} must contain a sample-id mapping")
            self.values[field] = value
        self.protocol = protocol

    def get(self, sample_id: str, task: str) -> Mapping[str, Any]:
        if task != "planning":
            raise KeyError(task)
        try:
            return {
                "trajectory": self.values["trajectory"][sample_id],
                "mask": self.values["mask"][sample_id],
                "interval_seconds": 0.5,
                "coordinate_system": "x_right_y_forward",
                "representation": "absolute",
                "occupancy": {
                    self.protocol: self.values["occupancy"][sample_id]
                },
            }
        except KeyError as exc:
            raise KeyError(f"official planning assets have no sample {sample_id!r}") from exc


class NuScenesPlanningEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            self.ground_truth = _OfficialPlanningAssetProvider(
                self.data_config, self.spec.protocol
            )

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        l2_sum = np.zeros(_FUTURE_STEPS, dtype=np.float64)
        point_sum = np.zeros(_FUTURE_STEPS, dtype=np.float64)
        box_sum = np.zeros(_FUTURE_STEPS, dtype=np.float64)
        for record in records:
            sample_id = record["sample_id"]
            prediction_payload = record["predictions"]["planning"]
            target_payload = self.ground_truth.get(sample_id, "planning")
            for owner, payload in (("prediction", prediction_payload), ("target", target_payload)):
                if float(payload.get("interval_seconds", -1)) != _INTERVAL_SECONDS:
                    raise ValueError(f"sample {sample_id!r} {owner} requires 0.5 second interval")
                if payload.get("representation") != "absolute":
                    raise ValueError(f"sample {sample_id!r} {owner} must use absolute trajectory")
            prediction = _canonical_coordinates(
                _normalize_trajectory(prediction_payload.get("trajectory"), sample_id, "prediction"),
                prediction_payload.get("coordinate_system"),
                sample_id,
            )
            target = _canonical_coordinates(
                _normalize_trajectory(target_payload.get("trajectory"), sample_id, "target"),
                target_payload.get("coordinate_system"),
                sample_id,
            )
            mask = _normalize_mask(target_payload.get("mask"), sample_id)
            l2_sum += masked_l2_steps(prediction, target, mask)
            occupancies = target_payload.get("occupancy")
            if not isinstance(occupancies, Mapping) or self.spec.protocol not in occupancies:
                raise ValueError(
                    f"sample {sample_id!r} target requires {self.spec.protocol} occupancy"
                )
            occupancy = _occupancy(
                occupancies[self.spec.protocol], sample_id, self.spec.protocol
            )
            point, box = collision_steps(prediction, target, occupancy)
            point_sum += point
            box_sum += box

        count = float(len(records))
        l2 = _aggregate(l2_sum / count, self.spec.protocol)
        point = _aggregate(point_sum / count * 100.0, self.spec.protocol)
        box = _aggregate(box_sum / count * 100.0, self.spec.protocol)
        result: dict[str, float] = {}
        for horizon, value in l2.items():
            result[f"l2_{horizon}"] = value
        for horizon, value in point.items():
            result[f"point_collision_{horizon}_pct"] = value
        for horizon, value in box.items():
            result[f"box_collision_{horizon}_pct"] = value
        return result


__all__ = ["NuScenesPlanningEvaluator", "collision_steps"]
