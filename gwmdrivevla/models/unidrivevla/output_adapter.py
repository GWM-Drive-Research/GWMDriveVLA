# Modified for GWMDriveVLA: package namespace and integration names.
"""Normalize native UniDriveVLA results into canonical task predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from gwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy


DEFAULT_CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
DEFAULT_MAP_CLASSES = ("ped_crossing", "divider", "boundary")
_TRACKING_EXCLUDED = {"barrier", "traffic_cone", "construction_vehicle"}
_TRACKING_CLASSES = {"bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck"}
_MOTION_CLASS_MAPPING = {
    "car": "car",
    "truck": "car",
    "construction_vehicle": "car",
    "bus": "car",
    "trailer": "car",
    "motorcycle": "car",
    "bicycle": "car",
    "pedestrian": "pedestrian",
}
_MOTION_CLASS_RANGES = {"car": 50.0, "pedestrian": 40.0}
_CLASS_RANGES = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 30.0,
    "barrier": 30.0,
}
_DEFAULT_ATTRIBUTES = {
    "car": "vehicle.parked",
    "pedestrian": "pedestrian.moving",
    "trailer": "vehicle.parked",
    "truck": "vehicle.parked",
    "bus": "vehicle.parked",
    "motorcycle": "cycle.without_rider",
    "construction_vehicle": "vehicle.parked",
    "bicycle": "cycle.without_rider",
    "barrier": "",
    "traffic_cone": "",
}


def _array(value: Any, *, name: str, dtype: Any | None = None) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} is required")
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    value_dtype = getattr(value, "dtype", None)
    if value_dtype is not None and "bfloat16" in str(value_dtype):
        cast = getattr(value, "float", None)
        if callable(cast):
            value = cast()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy = getattr(value, "numpy", None)
    result = numpy() if callable(numpy) else np.asarray(value)
    if dtype is not None:
        result = result.astype(dtype, copy=False)
    if np.issubdtype(result.dtype, np.number) and not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def _native_boxes(value: Any) -> np.ndarray:
    if hasattr(value, "gravity_center") and hasattr(value, "dims") and hasattr(value, "yaw"):
        centers = _array(value.gravity_center, name="boxes_3d.gravity_center", dtype=np.float64)
        dimensions = _array(value.dims, name="boxes_3d.dims", dtype=np.float64)
        yaw = _array(value.yaw, name="boxes_3d.yaw", dtype=np.float64).reshape(-1, 1)
        tensor = _array(value.tensor, name="boxes_3d.tensor", dtype=np.float64)
        velocity = tensor[:, 7:9] if tensor.shape[1] >= 9 else np.zeros((len(tensor), 2))
        boxes = np.concatenate([centers, dimensions, yaw, velocity], axis=1)
    else:
        boxes = _array(value, name="boxes_3d", dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError(f"boxes_3d must have shape [N, >=7], got {boxes.shape}")
    if boxes.shape[1] < 9:
        boxes = np.concatenate([boxes[:, :7], np.zeros((len(boxes), 2))], axis=1)
    else:
        boxes = boxes[:, :9]
    return boxes


def _transform_boxes(boxes: np.ndarray, transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    centers = boxes[:, :3] @ rotation.T + translation
    headings = np.stack(
        [np.cos(boxes[:, 6]), np.sin(boxes[:, 6]), np.zeros(len(boxes))],
        axis=1,
    )
    headings = headings @ rotation.T
    yaw = np.arctan2(headings[:, 1], headings[:, 0])
    velocity = np.concatenate([boxes[:, 7:9], np.zeros((len(boxes), 1))], axis=1)
    velocity = velocity @ rotation.T
    dimensions = boxes[:, [4, 3, 5]]
    return np.concatenate(
        [centers, dimensions, yaw[:, None], velocity[:, :2]], axis=1
    )


def _class_names(values: Any, classes: Sequence[str], *, name: str) -> list[str]:
    labels = _array(values, name=name).reshape(-1)
    result = []
    for value in labels:
        index = int(value)
        if float(value) != index or not 0 <= index < len(classes):
            raise ValueError(f"{name} contains unsupported class index {value!r}")
        result.append(str(classes[index]))
    return result


def _attributes(boxes: np.ndarray, labels: Sequence[str]) -> list[str]:
    result = []
    for box, name in zip(boxes, labels, strict=True):
        speed = float(np.linalg.norm(box[7:9]))
        if speed > 0.2:
            if name in {"car", "construction_vehicle", "bus", "truck", "trailer"}:
                result.append("vehicle.moving")
            elif name in {"bicycle", "motorcycle"}:
                result.append("cycle.with_rider")
            else:
                result.append(_DEFAULT_ATTRIBUTES[name])
        elif name == "pedestrian":
            result.append("pedestrian.standing")
        elif name == "bus":
            result.append("vehicle.stopped")
        else:
            result.append(_DEFAULT_ATTRIBUTES[name])
    return result


def _range_mask(boxes: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    radii = np.linalg.norm(boxes[:, :2], axis=1)
    return np.asarray(
        [radius <= _CLASS_RANGES[label] for radius, label in zip(radii, labels, strict=True)],
        dtype=bool,
    )


def _sample_lidar_to_ego(
    sample: Mapping[str, Any], *, sample_id: str
) -> np.ndarray:
    sensors = sample.get("sensors")
    lidar = sensors.get("lidar") if isinstance(sensors, Mapping) else None
    value = lidar.get("lidar_to_ego") if isinstance(lidar, Mapping) else None
    if value is None:
        return np.eye(4, dtype=np.float64)
    transform = _array(
        value,
        name=f"sample {sample_id} lidar_to_ego",
        dtype=np.float64,
    )
    if transform.shape != (4, 4):
        raise ValueError(
            f"sample {sample_id} lidar_to_ego must have shape [4, 4]"
        )
    return transform


class UniDriveVLAOutputAdapter:
    """Port the official nuScenes Dataset formatter at the model boundary."""

    def __init__(
        self,
        *,
        tasks: Sequence[str],
        classes: Sequence[str] | None = None,
        map_classes: Sequence[str] | None = None,
        interval_seconds: float = 0.5,
        planning_coordinate_system: str = "x_forward_y_left_z_up",
        tracking_threshold: float = 0.2,
        motion_threshold: float = 0.2,
    ) -> None:
        self.tasks = {str(task).lower() for task in tasks}
        self.classes = tuple(classes or DEFAULT_CLASSES)
        self.map_classes = tuple(map_classes or DEFAULT_MAP_CLASSES)
        self.interval_seconds = float(interval_seconds)
        self.planning_coordinate_system = str(planning_coordinate_system)
        self.tracking_threshold = float(tracking_threshold)
        self.motion_threshold = float(motion_threshold)

    def decode(
        self,
        item: Mapping[str, Any],
        sample: Mapping[str, Any],
        native_meta: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(item, Mapping):
            raise TypeError("UniDriveVLA sample output must be a mapping")
        if "img_bbox" not in item:
            raise TypeError("UniDriveVLA sample output requires native img_bbox nesting")
        value = item["img_bbox"]
        if not isinstance(value, Mapping):
            raise TypeError("UniDriveVLA img_bbox output must be a mapping")
        sample_id = str(sample.get("meta", {}).get("sample_id", "<unknown>"))
        transform = _array(
            native_meta.get("T_global"), name=f"sample {sample_id} T_global", dtype=np.float64
        )
        if transform.shape != (4, 4):
            raise ValueError(f"sample {sample_id} T_global must have shape [4, 4]")

        prediction: dict[str, dict[str, Any]] = {}
        decode_all = not self.tasks
        if decode_all or "planning" in self.tasks:
            self._planning(value, prediction)
        box_state = None
        if decode_all or self.tasks.intersection({"detection", "tracking", "motion"}):
            box_state = self._perception(
                value,
                prediction,
                transform,
                _sample_lidar_to_ego(sample, sample_id=sample_id),
                sample_id,
            )
        if decode_all or "map" in self.tasks:
            self._map(value, prediction, sample_id)
        if decode_all or "motion" in self.tasks:
            self._motion(value, prediction, box_state, sample_id)
        if decode_all or "occupancy" in self.tasks:
            self._occupancy(value, prediction)
        self._validate_requested(prediction, sample_id)
        return prediction

    def _planning(self, value: Mapping[str, Any], prediction: dict[str, Any]) -> None:
        planning = value.get(
            "final_planning", value.get("plan_speed_5hz", value.get("planning"))
        )
        if planning is None:
            return
        trajectory = _array(planning, name="planning", dtype=np.float32)
        if trajectory.ndim == 3 and trajectory.shape[0] == 1:
            trajectory = trajectory[0]
        if trajectory.ndim != 2 or trajectory.shape[1] < 2:
            raise ValueError(f"planning must have shape [T, >=2], got {trajectory.shape}")
        prediction["planning"] = {
            "trajectory": convert_trajectory_xy(
                trajectory[:, :2],
                source_coordinate_system=self.planning_coordinate_system,
                target_coordinate_system="x_forward_y_left_z_up",
            ).numpy(),
            "representation": "absolute",
            "coordinate_system": "x_forward_y_left_z_up",
            "interval_seconds": self.interval_seconds,
        }

    def _perception(
        self,
        value: Mapping[str, Any],
        prediction: dict[str, Any],
        transform: np.ndarray,
        lidar_to_ego: np.ndarray,
        sample_id: str,
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray] | None:
        keys = ("boxes_3d", "scores_3d", "labels_3d")
        present = [key in value for key in keys]
        if any(present) and not all(present):
            missing = [key for key, exists in zip(keys, present, strict=True) if not exists]
            raise ValueError(f"sample {sample_id} detection is missing {missing}")
        if not all(present):
            return None

        native_boxes = _native_boxes(value["boxes_3d"])
        scores = _array(value["scores_3d"], name="scores_3d", dtype=np.float64).reshape(-1)
        labels = _class_names(value["labels_3d"], self.classes, name="labels_3d")
        if not (len(native_boxes) == len(scores) == len(labels)):
            raise ValueError(f"sample {sample_id} detection field lengths must match")
        ego_boxes = _transform_boxes(native_boxes, lidar_to_ego)
        global_boxes = _transform_boxes(native_boxes, transform)
        detection_mask = _range_mask(ego_boxes, labels)
        prediction["detection"] = self._box_payload(
            global_boxes[detection_mask],
            scores[detection_mask],
            [label for label, keep in zip(labels, detection_mask, strict=True) if keep],
            attributes=_attributes(
                global_boxes[detection_mask],
                [label for label, keep in zip(labels, detection_mask, strict=True) if keep],
            ),
        )

        if "tracking" in self.tasks:
            if "instance_ids" not in value:
                raise ValueError(
                    f"sample {sample_id} tracking requires native instance_ids"
                )
            ids = _array(value["instance_ids"], name="instance_ids").reshape(-1)
            threshold_scores = _array(
                value.get("cls_scores", value["scores_3d"]),
                name="tracking scores",
                dtype=np.float64,
            ).reshape(-1)
            if not (len(ids) == len(threshold_scores) == len(labels)):
                raise ValueError(f"sample {sample_id} tracking field lengths must match")
            tracking_mask = np.asarray(
                [
                    in_range
                    and threshold_score >= self.tracking_threshold
                    and label in _TRACKING_CLASSES
                    and label not in _TRACKING_EXCLUDED
                    for in_range, threshold_score, label in zip(
                        detection_mask, threshold_scores, labels, strict=True
                    )
                ],
                dtype=bool,
            )
            track_labels = [
                label for label, keep in zip(labels, tracking_mask, strict=True) if keep
            ]
            tracking = self._box_payload(
                global_boxes[tracking_mask],
                scores[tracking_mask],
                track_labels,
            )
            tracking["track_ids"] = [
                str(int(value)) if float(value).is_integer() else str(value)
                for value in ids[tracking_mask]
            ]
            prediction["tracking"] = tracking
        return ego_boxes, global_boxes, labels, scores

    @staticmethod
    def _box_payload(
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: Sequence[str],
        *,
        attributes: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "boxes_3d": boxes,
            "scores": [float(value) for value in scores],
            "labels": list(labels),
            "coordinate_system": "global_nuscenes",
            "box_format": "xyz_wlh_yaw_vxy",
        }
        if attributes is not None:
            payload["attributes"] = list(attributes)
        return payload

    def _map(
        self,
        value: Mapping[str, Any],
        prediction: dict[str, Any],
        sample_id: str,
    ) -> None:
        if all(key in value for key in ("vectors", "scores", "labels")):
            raw_vectors, raw_scores, raw_labels = (
                value["vectors"],
                value["scores"],
                value["labels"],
            )
        elif all(
            key in value for key in ("map_pts_3d", "map_scores_3d", "map_labels_3d")
        ):
            raw_vectors, raw_scores, raw_labels = (
                value["map_pts_3d"],
                value["map_scores_3d"],
                value["map_labels_3d"],
            )
        else:
            return
        vectors = list(raw_vectors)
        scores = _array(raw_scores, name="map scores", dtype=np.float64).reshape(-1)
        labels = _class_names(raw_labels, self.map_classes, name="map labels")
        if not (len(vectors) == len(scores) == len(labels)):
            raise ValueError(f"sample {sample_id} map field lengths must match")
        kept_vectors = []
        kept_scores = []
        kept_labels = []
        for vector, score, label in zip(vectors, scores, labels, strict=True):
            points = _array(vector, name="map vector", dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError(f"sample {sample_id} map vector must have shape [N, 2]")
            if len(points) < 2:
                continue
            kept_vectors.append(points)
            kept_scores.append(float(score))
            kept_labels.append(label)
        prediction["map"] = {
            "vectors": kept_vectors,
            "scores": kept_scores,
            "labels": kept_labels,
            "coordinate_system": "ego_x_forward_y_left",
        }

    def _motion(
        self,
        value: Mapping[str, Any],
        prediction: dict[str, Any],
        box_state: tuple[np.ndarray, np.ndarray, list[str], np.ndarray] | None,
        sample_id: str,
    ) -> None:
        if value.get("trajs_3d") is None:
            return
        if box_state is None:
            raise ValueError(f"sample {sample_id} motion requires detection boxes")
        ego_boxes, global_boxes, labels, scores = box_state
        trajectories = _array(
            value["trajs_3d"], name="trajs_3d", dtype=np.float64
        )
        if len(trajectories) != len(labels):
            raise ValueError(f"sample {sample_id} motion agent count must match detection")
        if trajectories.ndim != 4 or trajectories.shape[-1] != 2:
            raise ValueError(
                f"trajs_3d must have shape [N, M, T, 2], got {trajectories.shape}"
            )
        mask = np.asarray(
            [
                score >= self.motion_threshold and label in _MOTION_CLASS_MAPPING
                and np.linalg.norm(box[:2])
                <= _MOTION_CLASS_RANGES[_MOTION_CLASS_MAPPING[label]]
                for box, score, label in zip(
                    ego_boxes, scores, labels, strict=True
                )
            ],
            dtype=bool,
        )
        motion: dict[str, Any] = {
            "translations": global_boxes[mask, :3],
            "labels": [
                _MOTION_CLASS_MAPPING[label]
                for label, keep in zip(labels, mask, strict=True)
                if keep
            ],
            "trajectories": trajectories[mask],
            "detection_scores": [float(value) for value in scores[mask]],
            "interval_seconds": self.interval_seconds,
            "representation": "absolute",
            "coordinate_system": "nuscenes_motion_official",
            "translation_coordinate_system": "global_nuscenes",
            "trajectory_coordinate_system": "nuscenes_lidar",
        }
        if value.get("trajs_score") is not None:
            trajectory_scores = _array(
                value["trajs_score"], name="trajs_score", dtype=np.float64
            )
            if len(trajectory_scores) != len(labels):
                raise ValueError(
                    f"sample {sample_id} trajectory score count must match detection"
                )
            motion["trajectory_scores"] = trajectory_scores[mask]
        prediction["motion"] = motion

    @staticmethod
    def _occupancy(value: Mapping[str, Any], prediction: dict[str, Any]) -> None:
        occupancy = value.get("occ", value.get("occupancy"))
        if occupancy is not None:
            prediction["occupancy"] = {
                "prediction": _array(occupancy, name="occupancy")
            }

    def _validate_requested(
        self, prediction: Mapping[str, Any], sample_id: str
    ) -> None:
        supported = {"planning", "detection", "tracking", "map", "motion", "occupancy"}
        missing = sorted((self.tasks & supported) - set(prediction))
        if missing:
            raise ValueError(
                f"sample {sample_id} UniDriveVLA output is missing requested tasks {missing}"
            )


__all__ = [
    "DEFAULT_CLASSES",
    "DEFAULT_MAP_CLASSES",
    "UniDriveVLAOutputAdapter",
]
