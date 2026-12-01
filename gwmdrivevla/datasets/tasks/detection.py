"""3D detection target construction."""

from __future__ import annotations

import numpy as np

from ..errors import DatasetFormatError
from .utils import array, first, require_field


class DetectionTask:
    required_fields = frozenset({"detection_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "detection_annotation")
        boxes = array(first(source, "boxes", "gt_boxes", "gt_bboxes_3d", default=[]), np.float32)
        if boxes.size == 0:
            boxes = boxes.reshape(0, int(config.get("BOX_DIM", 9)))
        if boxes.ndim != 2:
            raise DatasetFormatError(f"Detection boxes must be two-dimensional, got {boxes.shape}")
        labels = array(first(source, "labels", "gt_labels", "gt_labels_3d", default=np.zeros(len(boxes))), np.int64)
        if len(labels) != len(boxes):
            raise DatasetFormatError("Detection labels and boxes have different lengths")
        valid = first(source, "valid_mask", "mask")
        valid_mask = labels >= 0 if valid is None else array(valid, np.bool_).reshape(-1)
        return {
            "boxes": boxes,
            "labels": labels,
            "names": list(first(source, "names", "gt_names", default=[None] * len(boxes))),
            "velocities": first(source, "velocities", "gt_velocity"),
            "attributes": first(source, "attributes", "gt_attr_labels"),
            "valid_mask": valid_mask.astype(np.bool_, copy=False),
            "box_format": first(source, "box_format", default="x_y_z_w_l_h_yaw_vx_vy"),
            "coordinate_system": first(source, "coordinate_system", default=fields.get("coordinate_system")),
        }
