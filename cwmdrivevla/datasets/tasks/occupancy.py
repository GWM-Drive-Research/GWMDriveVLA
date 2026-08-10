"""Dense occupancy, instance, and flow target construction."""

from __future__ import annotations

import numpy as np

from .utils import array, first, require_field


class OccupancyTask:
    required_fields = frozenset({"occupancy_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "occupancy_annotation")
        occupancy = first(source, "occupancy", "dense", "gt_occ_dense", "gt_segmentation")
        return {
            "occupancy": None if occupancy is None else array(occupancy),
            "instance": None if first(source, "instance", "gt_instance") is None else array(first(source, "instance", "gt_instance")),
            "flow": None if first(source, "flow", "gt_flow") is None else array(first(source, "flow", "gt_flow"), np.float32),
            "backward_flow": None if first(source, "backward_flow", "gt_backward_flow") is None else array(first(source, "backward_flow", "gt_backward_flow"), np.float32),
            "valid_mask": None if first(source, "valid_mask", "visibility_mask") is None else array(first(source, "valid_mask", "visibility_mask"), np.bool_),
            "grid": first(source, "grid"),
        }
