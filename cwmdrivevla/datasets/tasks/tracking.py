"""Temporal identity target construction."""

from __future__ import annotations

import numpy as np

from .utils import array, first, require_field


class TrackingTask:
    required_fields = frozenset({"tracking_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "tracking_annotation")
        instance_ids = array(first(source, "instance_ids", "instance_inds", "gt_ids", default=[]), np.int64).reshape(-1)
        return {
            "instance_ids": instance_ids,
            "associations": first(source, "associations", "matches"),
            "scene_boundary": bool(first(source, "scene_boundary", default=False)),
            "valid_mask": array(first(source, "valid_mask", default=np.ones(len(instance_ids))), np.bool_).reshape(-1),
        }
