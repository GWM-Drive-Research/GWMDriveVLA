"""Ego planning target construction."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..utils.trajectory import resample_trajectory, trajectory_mask
from ..errors import DatasetFormatError
from .utils import array, first, require_field


class PlanningTask:
    required_fields = frozenset({"planning_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "planning_annotation")
        raw_trajectory = first(source, "trajectory", "future", "gt_trajectory", "gt_ego_fut_trajs")
        if raw_trajectory is None:
            raise DatasetFormatError("Planning annotation is missing trajectory")
        trajectory = array(raw_trajectory, np.float32)
        if trajectory.ndim == 3 and trajectory.shape[0] == 1:
            trajectory = trajectory[0]
        if trajectory.ndim != 2 or trajectory.shape[1] < 2:
            raise DatasetFormatError(f"Planning trajectory must have shape (T, >=2), got {trajectory.shape}")
        mask = trajectory_mask(trajectory, first(source, "mask", "valid_mask", "gt_ego_fut_masks"))
        interval = float(first(source, "interval_seconds", "interval", default=config.get("INTERVAL_SECONDS", 0.5)))
        target_steps = config.get("FUTURE_STEPS")
        target_interval = float(config.get("INTERVAL_SECONDS", interval))
        resampled = False
        if target_steps is not None and (int(target_steps) != len(trajectory) or target_interval != interval):
            resampled = True
            original_mask = mask
            trajectory, horizon_mask = resample_trajectory(
                trajectory,
                source_interval=interval,
                target_interval=target_interval,
                target_steps=int(target_steps),
            )
            valid_source_steps = np.flatnonzero(original_mask)
            if len(valid_source_steps):
                last_valid_time = valid_source_steps[-1] * interval
                target_times = np.arange(int(target_steps)) * target_interval
                mask = horizon_mask & (target_times <= last_valid_time + 1e-8)
            else:
                mask = np.zeros(int(target_steps), dtype=np.bool_)
            interval = target_interval
        history = first(source, "history", "history_trajectory", default=fields.get("ego_history"))
        preference_trajectories = first(source, "preference_trajectories", "preferences")
        if preference_trajectories is not None:
            preference_trajectories = [array(value, np.float32) for value in preference_trajectories]
        preference_scores = first(source, "preference_scores", "scores")
        if preference_scores is not None:
            preference_scores = array(preference_scores, np.float32).reshape(-1)
        anchors = {}
        for name, value in (first(source, "anchors", default={}) or {}).items():
            anchor_trajectory = array(first(value, "trajectory", "future", default=[]), np.float32)
            anchor_mask = first(value, "mask", "valid_mask")
            if anchor_mask is None:
                anchor_mask = trajectory_mask(anchor_trajectory)
            anchors[str(name)] = {
                "trajectory": anchor_trajectory,
                "mask": array(anchor_mask, np.bool_),
                "representation": first(value, "representation", default="offset"),
            }
        result = {
            "trajectory": trajectory.astype(np.float32, copy=False),
            "mask": mask.astype(np.bool_, copy=False),
            "history": None if history is None else array(history, np.float32),
            "interval_seconds": interval,
            "horizon_seconds": interval * len(trajectory),
            "coordinate_system": first(source, "coordinate_system", default=fields.get("coordinate_system")),
            "representation": first(source, "representation", default="absolute"),
            "command": first(source, "command", default=fields.get("navigation_command")),
            "preference_trajectories": preference_trajectories,
            "preference_scores": preference_scores,
            "anchors": anchors,
        }
        lossless_source = source.get("source")
        if not resampled and isinstance(lossless_source, dict):
            result["source"] = deepcopy(lossless_source)
        return result
