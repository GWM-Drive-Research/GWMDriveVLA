"""Ego-state auxiliary supervision used by UniDriveVLA."""

from __future__ import annotations

import numpy as np

from .utils import array, first, require_field


class EgoStateTask:
    required_fields = frozenset({"ego_state_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "ego_state_annotation")
        state = array(first(source, "state", "status", "ego_status"), np.float32).reshape(-1)
        mask = first(source, "mask", "valid_mask", "ego_status_mask")
        if mask is None:
            mask = np.isfinite(state)
        return {
            "state": state,
            "valid_mask": array(mask, np.bool_).reshape(-1),
        }

