"""UniDriveVLA image transforms kept in the dataset layer."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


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


class OfficialUniDriveImageTransform:
    """Run the official loader, geometric augmentation and photometric sequence."""

    def __init__(
        self,
        *,
        loader: Callable[[dict[str, Any]], Mapping[str, Any]],
        resize: Callable[[dict[str, Any]], Mapping[str, Any]],
        photometric: Callable[[dict[str, Any]], Mapping[str, Any]] | None,
        data_aug_conf: Mapping[str, Any],
    ) -> None:
        self.loader = loader
        self.resize = resize
        self.photometric = photometric
        self.data_aug_conf = dict(data_aug_conf)

    def __call__(self, sample: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        images = _required(sample, "sensors.images")
        projections = _required(sample, "sensors.projection")
        if not isinstance(images, Mapping) or not isinstance(projections, Mapping):
            raise ValueError(
                "UniDriveVLA official transform requires camera image/projection mappings"
            )
        names = _camera_order(sample, images)
        filenames = []
        memory_images = []
        for name in names:
            value = images[name]
            if isinstance(value, (list, tuple)):
                value = value[-1]
            if isinstance(value, (str, Path)):
                filenames.append(str(value))
            else:
                image = np.asarray(value)
                if image.ndim != 3 or image.shape[2] not in (3, 4):
                    raise ValueError(
                        "UniDriveVLA simulator images must be HWC with 3 or 4 channels"
                    )
                memory_images.append(np.asarray(image[..., :3], dtype=np.float32))
        if filenames and memory_images:
            raise ValueError("UniDriveVLA cannot mix path and in-memory camera images")
        raw: dict[str, Any] = {
            "lidar2img": [
                np.asarray(projections[name], dtype=np.float64).copy()
                for name in names
            ],
            "aug_config": (
                deepcopy(sample["meta"]["aug_config"])
                if training and sample.get("meta", {}).get("aug_config") is not None
                else self._augmentation(training)
            ),
        }
        if filenames:
            raw["img_filename"] = filenames
        else:
            raw["img"] = memory_images
            raw["img_shape"] = [image.shape for image in memory_images]
        calibration = sample["sensors"].get("calibration")
        if isinstance(calibration, Mapping):
            intrinsics = []
            for name in names:
                item = calibration.get(name)
                if not isinstance(item, Mapping) or item.get("intrinsic") is None:
                    intrinsics = []
                    break
                intrinsic = np.eye(4, dtype=np.float64)
                value = np.asarray(item["intrinsic"], dtype=np.float64)
                intrinsic[: value.shape[0], : value.shape[1]] = value
                intrinsics.append(intrinsic)
            if intrinsics:
                raw["cam_intrinsic"] = intrinsics
        if filenames:
            value = self.loader(raw)
            if value is None:
                raise ValueError("UniDriveVLA official image loader rejected the sample")
        else:
            value = raw
        value = self.resize(dict(value))
        if value is None:
            raise ValueError("UniDriveVLA official resize transform rejected the sample")
        if training and self.photometric is not None:
            value = self.photometric(dict(value))
            if value is None:
                raise ValueError(
                    "UniDriveVLA official photometric transform rejected the sample"
                )
        native = {
            "img": torch.as_tensor(
                np.ascontiguousarray(
                    np.stack([image.transpose(2, 0, 1) for image in value["img"]])
                )
            ).float(),
            "projection_mat": torch.as_tensor(
                np.asarray(value["lidar2img"], dtype=np.float32)
            ),
            "image_wh": torch.as_tensor(
                np.asarray(value["img_shape"], dtype=np.float32)[:, :2][:, ::-1].copy()
            ),
        }
        if value.get("cam_intrinsic") is not None:
            native["focal"] = torch.as_tensor(
                np.asarray(value["cam_intrinsic"], dtype=np.float32)[..., 0, 0]
            )
        return native

    def _augmentation(self, training: bool) -> dict[str, Any]:
        return sample_augmentation(self.data_aug_conf, training)


def sample_augmentation(config: Mapping[str, Any], training: bool, rng=None) -> dict[str, Any]:
    """Official geometry draw, shared by the loader and standalone transform."""
    rng = np.random if rng is None else rng
    height, width = int(config["H"]), int(config["W"])
    final_height, final_width = (int(value) for value in config["final_dim"])
    if training:
        resize = float(rng.uniform(*config["resize_lim"]))
        resize_dims = (int(width * resize), int(height * resize))
        new_width, new_height = resize_dims
        crop_height = int(
            (1 - rng.uniform(*config["bot_pct_lim"])) * new_height
        ) - final_height
        crop_width = int(rng.uniform(0, max(0, new_width - final_width)))
        flip = bool(config.get("rand_flip") and rng.choice([0, 1]))
        rotate = float(rng.uniform(*config["rot_lim"]))
        rotate_3d = float(rng.uniform(*config["rot3d_range"]))
    else:
        resize = max(final_height / height, final_width / width)
        resize_dims = (int(width * resize), int(height * resize))
        new_width, new_height = resize_dims
        crop_height = int(
            (1 - np.mean(config["bot_pct_lim"])) * new_height
        ) - final_height
        crop_width = int(max(0, new_width - final_width) / 2)
        flip = False
        rotate = 0.0
        rotate_3d = 0.0
    return {
        "resize": resize,
        "resize_dims": resize_dims,
        "crop": (
            crop_width,
            crop_height,
            crop_width + final_width,
            crop_height + final_height,
        ),
        "flip": flip,
        "rotate": rotate,
        "rotate_3d": rotate_3d,
    }


__all__ = ["OfficialUniDriveImageTransform"]
