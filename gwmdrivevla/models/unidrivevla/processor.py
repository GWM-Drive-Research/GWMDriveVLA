# Modified for GWMDriveVLA: package namespace and integration names.
"""Canonical-to-native inputs for the official UniDriveVLA detector."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy
from gwmdrivevla.engine import BaseProcessor, unbatch_canonical
from gwmdrivevla.utils.config import model_config


def _required(mapping: Mapping[str, Any], path: str) -> Any:
    value: Any = mapping
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"UniDriveVLA requires canonical field {path}")
        value = value[part]
    if value is None:
        raise ValueError(f"UniDriveVLA requires canonical field {path}")
    return value


def _camera_order(sample: Mapping[str, Any], images: Mapping[str, Any]) -> list[str]:
    configured = sample["sensors"].get("camera_names")
    if isinstance(configured, Sequence) and not isinstance(configured, (str, bytes)):
        names = [str(name) for name in configured if name in images]
        if names:
            return names
    return list(images)


def _image_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, (str, Path)):
        raise ValueError(
            "UniDriveVLA image paths require the configured official native image transform"
        )
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3:
        raise ValueError(f"UniDriveVLA images must be 3-D, got {tuple(tensor.shape)}")
    if tensor.shape[-1] in (1, 3, 4):
        tensor = tensor[..., :3].permute(2, 0, 1)
    if tensor.shape[0] != 3:
        raise ValueError(f"UniDriveVLA images must have three channels, got {tuple(tensor.shape)}")
    return tensor.contiguous().float()


def _stack(values: list[Any]) -> Any:
    tensors = [torch.as_tensor(value) for value in values]
    try:
        return torch.stack(tensors)
    except (RuntimeError, TypeError):
        return tensors


def _unwrap_official(value: Any) -> Any:
    """Unwrap MMCV DataContainer transport layers, never Tensor.data."""

    wrapped = False
    while type(value).__name__ == "DataContainer":
        value = value.data
        wrapped = True
    if wrapped:
        while isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
    return value


def _history_offsets(value: Any) -> torch.Tensor:
    offsets = np.asarray(value, dtype=np.float32)
    if offsets.ndim != 2 or offsets.shape[1] < 2 or len(offsets) == 0:
        raise ValueError(
            "UniDriveVLA ego_history must have shape [N>=1, >=2] raw offsets"
        )
    offsets = offsets[:4, :2]
    positions = np.cumsum(offsets, axis=0)
    positions -= positions[-1]
    return torch.as_tensor(positions.copy(), dtype=torch.float32)


def _present(mapping: Mapping[str, Any], name: str) -> Any:
    value = mapping.get(name)
    return None if value is None else value


def _trajectory_offsets(
    value: Any, representation: Any, coordinate_system: Any
) -> torch.Tensor:
    return convert_trajectory_xy(
        value,
        source_coordinate_system=coordinate_system,
        source_representation=representation or "offset",
        target_coordinate_system="x_forward_y_left_z_up",
        target_representation="offset",
    )


def _lossless_source_error(sample_id: str, message: str) -> ValueError:
    return ValueError(
        f"UniDriveVLA sample {sample_id} lossless planning source {message}"
    )


def _released_stage3_eval_targets(
    planning: Any,
    *,
    sample_id: str,
    interval_seconds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(planning, Mapping):
        raise _lossless_source_error(sample_id, "is missing its planning target")
    source = planning.get("source")
    if not isinstance(source, Mapping):
        raise _lossless_source_error(sample_id, "is missing")
    expected_metadata = {
        "format": "nuscenes_info.gt_ego_fut_trajs",
        "representation": "offset",
        "coordinate_system": "x_right_y_forward",
    }
    for name, expected in expected_metadata.items():
        if source.get(name) != expected:
            raise _lossless_source_error(
                sample_id, f"has invalid {name}: {source.get(name)!r}"
            )
    try:
        source_interval = float(source.get("interval_seconds"))
    except (TypeError, ValueError) as exc:
        raise _lossless_source_error(
            sample_id, "has a non-numeric interval_seconds"
        ) from exc
    if source_interval != float(interval_seconds):
        raise _lossless_source_error(
            sample_id,
            f"has interval_seconds={source_interval}, expected {interval_seconds}",
        )
    trajectory = source.get("trajectory")
    mask = source.get("mask")
    if not isinstance(trajectory, np.ndarray) or trajectory.dtype != np.float32:
        raise _lossless_source_error(
            sample_id, "trajectory must be a NumPy float32 array"
        )
    if not isinstance(mask, np.ndarray) or mask.dtype != np.float32:
        raise _lossless_source_error(sample_id, "mask must be a NumPy float32 array")
    if trajectory.shape != (6, 2):
        raise _lossless_source_error(
            sample_id, f"trajectory must have shape (6, 2), got {trajectory.shape}"
        )
    if mask.shape != (6,):
        raise _lossless_source_error(
            sample_id, f"mask must have shape (6,), got {mask.shape}"
        )

    canonical_trajectory = planning.get("trajectory")
    canonical_mask = planning.get("mask")
    if (
        not isinstance(canonical_trajectory, np.ndarray)
        or canonical_trajectory.dtype != np.float32
        or canonical_trajectory.shape != (6, 2)
    ):
        raise _lossless_source_error(
            sample_id, "does not match a canonical float32 (6, 2) trajectory"
        )
    if (
        not isinstance(canonical_mask, np.ndarray)
        or canonical_mask.dtype != np.bool_
        or canonical_mask.shape != (6,)
    ):
        raise _lossless_source_error(
            sample_id, "does not match a canonical bool (6,) mask"
        )
    positions = np.cumsum(trajectory, axis=0)
    expected_canonical = positions.copy()
    expected_canonical[:, 0] = positions[:, 1]
    expected_canonical[:, 1] = -positions[:, 0]
    if canonical_trajectory.tobytes() != expected_canonical.tobytes():
        raise _lossless_source_error(sample_id, "is stale relative to trajectory")
    expected_mask = mask.astype(np.bool_)
    if canonical_mask.tobytes() != expected_mask.tobytes():
        raise _lossless_source_error(sample_id, "is stale relative to mask")
    return (
        torch.from_numpy(np.array(trajectory, copy=True)),
        torch.from_numpy(np.array(mask, copy=True)),
    )


def _sample_polyline(value: Any, sample_num: int) -> np.ndarray:
    points = np.asarray(value, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError(
            f"UniDriveVLA map polylines require shape (N>=2, >=2), got {points.shape}"
        )
    points = points[:, :2]
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    if cumulative[-1] <= 0:
        return np.repeat(points[:1], sample_num, axis=0)
    distances = np.linspace(0.0, cumulative[-1], sample_num)
    return np.stack(
        [np.interp(distances, cumulative, points[:, axis]) for axis in range(2)],
        axis=-1,
    ).astype(np.float32)


def _permute_polyline(line: np.ndarray, *, padding: float = 1e5) -> np.ndarray:
    sample_num = len(line)
    permutation_count = 2 * (sample_num - 1)
    if np.allclose(line[0], line[-1], atol=1e-3):
        core = line[:-1]
        permutations = [np.roll(core, shift, axis=0) for shift in range(sample_num - 1)]
        flipped = np.flip(core, axis=0)
        permutations.extend(
            np.roll(flipped, shift, axis=0) for shift in range(sample_num - 1)
        )
        result = np.zeros((permutation_count, sample_num, 2), dtype=np.float32)
        result[:, :-1] = np.stack(permutations)
        result[:, -1] = result[:, 0]
        return result
    result = np.full((permutation_count, sample_num, 2), padding, dtype=np.float32)
    result[0] = line
    result[1] = np.flip(line, axis=0)
    return result


class UniDriveVLAProcessor(BaseProcessor):
    """Build the keyword arguments consumed by the preserved detector.

    A native transform may be injected for path-backed samples. It receives one
    unbatched canonical sample and must return an official-style native mapping.
    Tensor-backed canonical samples are converted without importing MMDetection.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_transform: Callable[..., Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__(config)
        self.flavor = str(self.config.get("FLAVOR", "nuscenes")).lower()
        if self.flavor not in {"nuscenes", "bench2drive"}:
            raise ValueError("UniDriveVLA FLAVOR must be nuscenes or bench2drive")
        self.native_transform = native_transform
        self.checkpoint_role = str(
            self.config.get("CHECKPOINT_ROLE", "none")
        ).lower()

    @classmethod
    def from_model(
        cls,
        config: Mapping[str, Any],
        model: Any,
    ) -> "UniDriveVLAProcessor":
        native_config = dict(model_config(config))
        native_config["FLAVOR"] = str(model.flavor)
        native_config["CHECKPOINT_ROLE"] = str(model.checkpoint_role)
        return cls(native_config, native_transform=model.native_transform)

    def prepare(self, canonical_batch: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        samples = unbatch_canonical(canonical_batch)
        native_samples = [self._sample(sample, training=training) for sample in samples]
        keys = set().union(*(sample.keys() for sample in native_samples))
        result: dict[str, Any] = {}
        list_keys = {
            "img_metas", "gt_bboxes_3d", "gt_labels_3d", "gt_map_pts",
            "gt_map_labels", "gt_agent_fut_trajs", "gt_agent_fut_masks",
        }
        for key in keys:
            values = [sample.get(key) for sample in native_samples]
            if any(value is None for value in values):
                present = sum(value is not None for value in values)
                if present:
                    raise ValueError(
                        f"UniDriveVLA native field {key!r} is not present in every batch slots"
                    )
                continue
            result[key] = values if key in list_keys else _stack(values)
        if self.flavor == "bench2drive" and training:
            if "gt_ego_fut_trajs" in result:
                result["gt_ego_fut_trajs_2hz"] = result["gt_ego_fut_trajs"]
            if "gt_ego_fut_masks" in result:
                result["gt_ego_fut_masks_2hz"] = result["gt_ego_fut_masks"]
        return result

    def _sample(self, sample: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        released_stage3_eval = (
            self.flavor == "nuscenes"
            and self.checkpoint_role == "released_stage3_overlay"
            and not training
        )
        if self.native_transform is not None:
            transformed = self.native_transform(sample, training=training)
            if not isinstance(transformed, Mapping):
                raise TypeError("UniDriveVLA native transform must return a mapping")
            output = {
                str(name): _unwrap_official(value)
                for name, value in transformed.items()
            }
            images = _required(sample, "sensors.images")
            if not isinstance(images, Mapping):
                raise ValueError("UniDriveVLA sensors.images must be a camera mapping")
            names = _camera_order(sample, images)
        else:
            images = _required(sample, "sensors.images")
            if not isinstance(images, Mapping):
                raise ValueError("UniDriveVLA sensors.images must be a camera mapping")
            names = _camera_order(sample, images)
            image_values = [_image_tensor(images[name]) for name in names]
            projections = _required(sample, "sensors.projection")
            sizes = _required(sample, "sensors.image_size")
            if not isinstance(projections, Mapping) or not isinstance(sizes, Mapping):
                raise ValueError("UniDriveVLA projection and image_size must be camera mappings")
            projection = torch.stack(
                [torch.as_tensor(projections[name], dtype=torch.float32) for name in names]
            )
            image_wh = torch.as_tensor(
                [[float(sizes[name][1]), float(sizes[name][0])] for name in names],
                dtype=torch.float32,
            )
            output = {
                "img": torch.stack(image_values),
                "projection_mat": projection,
                "image_wh": image_wh,
            }
        timestamp = sample["meta"].get("timestamp")
        timestamp = 0.0 if timestamp is None else float(timestamp)
        if self.flavor == "nuscenes" and abs(timestamp) > 1e4:
            timestamp /= 1e6
        pose = sample["ego"].get("pose")
        global_pose = np.eye(4, dtype=np.float64) if pose is None else np.asarray(
            pose, dtype=np.float64
        )
        lidar = sample["sensors"].get("lidar")
        if isinstance(lidar, Mapping) and lidar.get("lidar_to_ego") is not None:
            global_pose = global_pose @ np.asarray(lidar["lidar_to_ego"], dtype=np.float64)
        meta = {
            "timestamp": timestamp,
            "T_global": global_pose,
            "T_global_inv": np.linalg.inv(global_pose),
            "_gwmdrivevla_temporal": {
                "scene_token": sample["meta"].get("scene_id"),
                "token": sample["meta"].get("sample_id"),
                "prev_token": str(sample["meta"].get("prev_token") or ""),
                "next_token": str(sample["meta"].get("next_token") or ""),
                "timestamp": timestamp,
                "camera_names": names,
            },
        }
        tracking = sample.get("targets", {}).get("tracking")
        if isinstance(tracking, Mapping) and tracking.get("instance_ids") is not None:
            meta["instance_id"] = np.asarray(tracking["instance_ids"], dtype=np.int64)
        output.setdefault("timestamp", torch.tensor(timestamp, dtype=torch.float64))
        native_meta = output.get("img_metas")
        if isinstance(native_meta, Mapping):
            meta = {**native_meta, **meta}
        output["img_metas"] = meta
        status = sample["ego"].get("status")
        history = sample["ego"].get("history")
        command = sample["navigation"].get("command")
        if status is not None:
            output["ego_status"] = torch.as_tensor(status, dtype=torch.float32)
        if self.flavor == "nuscenes":
            sample_id = str(sample["meta"].get("sample_id", "<unknown>"))
            if history is None:
                if self.checkpoint_role == "released_stage3_overlay" and not training:
                    raise ValueError(
                        f"UniDriveVLA sample {sample_id} requires ego_history for final inference"
                    )
            else:
                transformed_history = _history_offsets(history)
                if (
                    self.checkpoint_role == "released_stage3_overlay"
                    and not training
                    and len(transformed_history) < 4
                ):
                    raise ValueError(
                        f"UniDriveVLA sample {sample_id} requires four history steps "
                        "for the released Stage-3 native head"
                    )
                output["hist_traj"] = transformed_history
        elif history is not None:
            output["hist_traj"] = torch.as_tensor(history, dtype=torch.float32)
        if command is not None:
            output["gt_ego_fut_cmd"] = torch.as_tensor(command, dtype=torch.float32)
        if released_stage3_eval:
            output.pop("focal", None)
        else:
            focal = self._focal(sample, names)
            if focal is not None:
                output["focal"] = focal
        if training:
            self._targets(output, sample.get("targets", {}))
        else:
            planning = _present(sample.get("targets", {}), "planning")
            if released_stage3_eval:
                trajectory, mask = _released_stage3_eval_targets(
                    planning,
                    sample_id=sample_id,
                    interval_seconds=float(
                        self.config.get("INTERVAL_SECONDS", 0.5)
                    ),
                )
                output["gt_ego_fut_trajs"] = trajectory
                output["gt_ego_fut_masks"] = mask
                expected = {
                    "img",
                    "projection_mat",
                    "image_wh",
                    "timestamp",
                    "img_metas",
                    "ego_status",
                    "hist_traj",
                    "gt_ego_fut_cmd",
                    "gt_ego_fut_trajs",
                    "gt_ego_fut_masks",
                }
                missing = sorted(expected - set(output))
                unexpected = sorted(set(output) - expected)
                if missing or unexpected:
                    raise ValueError(
                        f"UniDriveVLA sample {sample_id} released Stage-3 evaluation "
                        f"native fields differ from the official contract: "
                        f"missing={missing}, unexpected={unexpected}"
                    )
            elif isinstance(planning, Mapping) and planning.get("mask") is not None:
                output["gt_ego_fut_masks"] = torch.as_tensor(planning["mask"])
        return output

    @staticmethod
    def _focal(sample: Mapping[str, Any], names: list[str]) -> torch.Tensor | None:
        calibration = sample["sensors"].get("calibration")
        if not isinstance(calibration, Mapping):
            return None
        values = []
        for name in names:
            item = calibration.get(name)
            if not isinstance(item, Mapping) or item.get("intrinsic") is None:
                return None
            intrinsic = np.asarray(item["intrinsic"])
            values.append(float(intrinsic[0, 0]))
        return torch.as_tensor(values, dtype=torch.float32)

    def _targets(self, output: dict[str, Any], targets: Mapping[str, Any]) -> None:
        detection = _present(targets, "detection")
        if isinstance(detection, Mapping):
            if detection.get("boxes") is not None:
                boxes = torch.as_tensor(detection["boxes"], dtype=torch.float32).clone()
                if boxes.ndim == 2 and boxes.shape[1] > 6:
                    boxes[:, 6] = torch.remainder(boxes[:, 6] + np.pi, 2 * np.pi) - np.pi
                output["gt_bboxes_3d"] = boxes
            if detection.get("labels") is not None:
                output["gt_labels_3d"] = torch.as_tensor(detection["labels"], dtype=torch.long)
            if detection.get("attributes") is not None:
                output["gt_attr_labels"] = torch.as_tensor(
                    detection["attributes"], dtype=torch.long
                )
        map_target = _present(targets, "map")
        if isinstance(map_target, Mapping):
            if map_target.get("vectors") is not None:
                vectors = map_target["vectors"]
                if isinstance(vectors, (np.ndarray, torch.Tensor)) and vectors.ndim == 4:
                    output["gt_map_pts"] = torch.as_tensor(vectors, dtype=torch.float32)
                elif len(vectors) and all(np.asarray(vector).ndim == 3 for vector in vectors):
                    output["gt_map_pts"] = torch.as_tensor(
                        np.stack(vectors), dtype=torch.float32
                    )
                else:
                    sample_num = int(self.config.get("MAP_SAMPLE_NUM", 20))
                    output["gt_map_pts"] = torch.as_tensor(
                        np.stack(
                            [
                                _permute_polyline(_sample_polyline(vector, sample_num))
                                for vector in vectors
                            ]
                        )
                        if len(vectors)
                        else np.empty((0, 2 * (sample_num - 1), sample_num, 2)),
                        dtype=torch.float32,
                    )
            if map_target.get("labels") is not None:
                output["gt_map_labels"] = torch.as_tensor(map_target["labels"], dtype=torch.long)
        motion = _present(targets, "motion")
        if isinstance(motion, Mapping):
            if motion.get("future") is not None:
                output["gt_agent_fut_trajs"] = torch.as_tensor(motion["future"], dtype=torch.float32)
            if motion.get("future_mask") is not None:
                output["gt_agent_fut_masks"] = torch.as_tensor(motion["future_mask"])
        planning = _present(targets, "planning")
        if isinstance(planning, Mapping):
            if planning.get("trajectory") is not None:
                output["gt_ego_fut_trajs"] = _trajectory_offsets(
                    planning["trajectory"],
                    planning.get("representation"),
                    planning.get("coordinate_system", "x_forward_y_left_z_up"),
                )
            if planning.get("mask") is not None:
                output["gt_ego_fut_masks"] = torch.as_tensor(planning["mask"])
            if planning.get("command") is not None:
                output["gt_ego_fut_cmd"] = torch.as_tensor(planning["command"], dtype=torch.float32)
        occupancy = _present(targets, "occupancy")
        if isinstance(occupancy, Mapping):
            dense = occupancy.get("dense", occupancy.get("labels"))
            if dense is not None:
                output["gt_occ_dense"] = torch.as_tensor(dense)
        depth = _present(targets, "depth")
        if isinstance(depth, Mapping) and depth.get("depth") is not None:
            output["gt_depth"] = torch.as_tensor(depth["depth"], dtype=torch.float32)
        ego_state = _present(targets, "ego_state")
        if isinstance(ego_state, Mapping) and ego_state.get("valid_mask") is not None:
            output["ego_status_mask"] = torch.as_tensor(ego_state["valid_mask"])


Processor = UniDriveVLAProcessor


__all__ = ["Processor", "UniDriveVLAProcessor"]
