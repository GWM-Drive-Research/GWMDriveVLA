# Modified for GWMDriveVLA: package namespace and integration names.
"""Canonical Bench2Drive samples to MindDrive's preserved inference pipeline."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from gwmdrivevla.engine import BaseProcessor, unbatch_canonical

CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def _required(sample, path):
    value = sample
    for name in path.split("."):
        if not isinstance(value, Mapping) or value.get(name) is None:
            raise ValueError(f"MindDrive requires canonical {path}")
        value = value[name]
    return value


def _matrix(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"MindDrive {name} must be a finite 4x4 matrix")
    return matrix.copy()


def load_bgr_image(value):
    if isinstance(value, (str, Path)):
        from PIL import Image

        with Image.open(value) as image:
            array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(value)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("MindDrive images must be paths or HWC RGB uint8 arrays")
    return array[:, :, ::-1].astype(np.float32).copy()


def native_scene_input(sample, *, box_type, image_loader=load_bgr_image):
    images = _required(sample, "sensors.images")
    calibration = _required(sample, "sensors.calibration")
    projection = _required(sample, "sensors.projection")
    coordinate = str(_required(sample, "meta.coordinate_system"))
    if not coordinate.startswith("x_forward_y_left"):
        raise ValueError("MindDrive canonical pose must use x-forward/y-left axes")
    ego_pose = _matrix(_required(sample, "ego.pose"), "ego.pose")
    lidar_to_ego = _matrix(_required(sample, "sensors.lidar.lidar_to_ego"), "lidar_to_ego")
    lidar_pose = ego_pose @ lidar_to_ego
    command = np.asarray(_required(sample, "navigation.command"), dtype=np.float32)
    if command.shape != (6,) or not np.isin(command, (0, 1)).all() or command.sum() != 1:
        raise ValueError(
            "MindDrive command must be one-hot [left,right,straight,follow,change-left,change-right]"
        )
    scene_id = str(_required(sample, "meta.scene_id"))
    sample_id = str(_required(sample, "meta.sample_id"))
    timestamp = float(_required(sample, "meta.timestamp"))
    if not np.isfinite(timestamp):
        raise ValueError("MindDrive timestamp must be finite seconds")
    values, projections, extrinsics, intrinsics = [], [], [], []
    for camera in CAMERAS:
        if camera not in images or camera not in calibration or camera not in projection:
            raise ValueError(f"MindDrive requires all six cameras; missing {camera}")
        item = calibration[camera]
        if item.get("projection_frame") != "lidar":
            raise ValueError(f"MindDrive {camera} projection must be in the LiDAR frame")
        values.append(image_loader(images[camera]))
        projections.append(_matrix(projection[camera], f"{camera}.projection"))
        extrinsics.append(_matrix(item.get("lidar_to_camera"), f"{camera}.lidar_to_camera"))
        intrinsics.append(projections[-1] @ np.linalg.inv(extrinsics[-1]))
    if len({value.shape for value in values}) != 1:
        raise ValueError("MindDrive native recipe requires matching raw image dimensions")
    shape = (*values[0].shape, len(values))
    return {
        "img": values,
        "filename": [
            str(images[name]) if isinstance(images[name], (str, Path)) else sample_id
            for name in CAMERAS
        ],
        "img_shape": shape,
        "ori_shape": shape,
        "pad_shape": shape,
        "lidar2img": np.stack(projections),
        "lidar2cam": np.stack(extrinsics),
        "cam_intrinsic": intrinsics,
        "lidar2ego": lidar_to_ego,
        "ego_pose": lidar_pose,
        "ego_pose_inv": np.linalg.inv(lidar_pose),
        "l2g_r_mat": lidar_pose[:3, :3],
        "l2g_t": lidar_pose[:3, 3],
        "command": int(command.argmax()),
        "ego_fut_cmd": command.copy(),
        "folder": scene_id,
        "scene_token": scene_id,
        "timestamp": timestamp,
        "box_type_3d": box_type,
    }


class MindDriveProcessor(BaseProcessor):
    def __init__(self, config, *, pipeline=None, collate=None, box_type=None):
        super().__init__(config)
        self.pipeline = pipeline
        self.collate = collate
        self.box_type = box_type

    @classmethod
    def from_model(cls, config, model):
        return cls(
            model.model_config,
            pipeline=model.native_pipeline,
            collate=model.native_collate,
            box_type=model.native_box_type,
        )

    def prepare(self, canonical_batch, *, training):
        if training:
            raise NotImplementedError(
                "MindDrive canonical training needs Chat-B2D-plus language, path and safety labels; "
                "they must not be replaced with trajectory-only dummy supervision"
            )
        samples = unbatch_canonical(canonical_batch)
        if len(samples) != 1:
            raise ValueError("MindDrive native temporal inference requires batch size 1")
        if self.pipeline is None or self.collate is None:
            raise ValueError("MindDrive Processor must be constructed from its native Model")
        sample = samples[0]
        fields = native_scene_input(sample, box_type=self.box_type)
        transformed = self.pipeline(fields)
        if transformed is None:
            raise ValueError(f"MindDrive native pipeline rejected {sample['meta']['sample_id']}")
        return {
            "data": self.collate([transformed], samples_per_gpu=1),
            "scene_id": sample["meta"]["scene_id"],
            "sample_id": sample["meta"]["sample_id"],
            "timestamp": float(sample["meta"]["timestamp"]),
        }


Processor = MindDriveProcessor
