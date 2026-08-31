"""Surrounding-agent motion target construction."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..errors import DatasetFormatError
from .utils import array, first, require_field


class MotionTask:
    required_fields = frozenset({"motion_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "motion_annotation")
        future = array(first(source, "future", "future_trajectories", "gt_agent_fut_trajs", default=[]), np.float32)
        if future.size == 0:
            future = future.reshape(0, 0, 2)
        if future.ndim < 3:
            raise DatasetFormatError(f"Motion future trajectories must be at least 3D, got {future.shape}")
        future_mask = first(source, "future_mask", "mask", "gt_agent_fut_masks")
        if future_mask is None:
            future_mask = np.isfinite(future[..., :2]).all(axis=-1)
        result = {
            "history": None if first(source, "history", "history_trajectories") is None else array(first(source, "history", "history_trajectories"), np.float32),
            "future": future,
            "future_mask": array(future_mask, np.bool_),
            "goals": first(source, "goals", "goal"),
            "modes": first(source, "modes", "mode"),
            "coordinate_system": first(source, "coordinate_system", default=fields.get("coordinate_system")),
        }
        evaluation = source.get("evaluation")
        if evaluation is not None:
            if not isinstance(evaluation, Mapping):
                raise DatasetFormatError("Motion evaluation target must be a mapping")
            result["evaluation"] = dict(evaluation)
        return result
