"""Build fixed-capacity LD supervision tensors from thoru ``reward_context``.

The producer contract lives in ``thoru_data/tools/_thoru_io.py``:
``reward_context["lanes_ego"]`` is a list of at most
:data:`~.contract.LD_TARGET_SLOTS` entries shaped
``{"type": str, "points": [[x, y], ...]}`` with 2..:data:`~.contract.LD_POINTS`
metric ego-frame vertices already filtered to the square
:data:`~.contract.LD_ROI_M` box.

Any deviation from that contract raises instead of being padded, clipped or
silently dropped: a lane outside the ROI means the upstream frame convention
changed, and zero-filling it would teach the head a lane at the ego origin.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .contract import (
    LANE_TYPE_TO_CLASS,
    LD_AVAILABLE_KEY,
    LD_CLASS_KEY,
    LD_POINTS,
    LD_POINT_VALID_KEY,
    LD_POINTS_KEY,
    LD_ROI_M,
    LD_TARGET_SLOTS,
    LD_VALID_KEY,
)

_X_MIN, _X_MAX, _Y_MIN, _Y_MAX = LD_ROI_M


def _lane_points(lane: Mapping[str, Any], lane_index: int) -> list[list[float]]:
    raw = lane.get("points")
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"LD lane {lane_index} has no `points` list; got {type(raw).__name__}."
        )
    points: list[list[float]] = []
    for vertex_index, vertex in enumerate(raw):
        if not isinstance(vertex, (list, tuple)) or len(vertex) < 2:
            raise ValueError(
                f"LD lane {lane_index} vertex {vertex_index} is not an [x, y] pair."
            )
        x = float(vertex[0])
        y = float(vertex[1])
        if not (_X_MIN <= x <= _X_MAX and _Y_MIN <= y <= _Y_MAX):
            raise ValueError(
                f"LD lane {lane_index} vertex {vertex_index} at ({x:.3f}, {y:.3f}) m "
                f"falls outside the ego ROI {LD_ROI_M}. The upstream lane frame or "
                "radius no longer matches the LD contract."
            )
        points.append([x, y])
    if len(points) < 2:
        raise ValueError(f"LD lane {lane_index} has fewer than 2 vertices.")
    if len(points) > LD_POINTS:
        raise ValueError(
            f"LD lane {lane_index} has {len(points)} vertices, exceeding the "
            f"contract capacity of {LD_POINTS}."
        )
    return points


def _lane_class(lane: Mapping[str, Any], lane_index: int) -> int:
    lane_type = lane.get("type")
    if lane_type not in LANE_TYPE_TO_CLASS:
        raise ValueError(
            f"LD lane {lane_index} has unmapped type {lane_type!r}; known types are "
            f"{sorted(LANE_TYPE_TO_CLASS)}."
        )
    return LANE_TYPE_TO_CLASS[lane_type]


def build_ld_targets(reward_contexts: Sequence[Any]) -> dict[str, Tensor]:
    """Materialize the LD batch contract for one collated batch.

    Args:
        reward_contexts: one per batch item; a mapping carrying ``lanes_ego``,
            or any non-mapping value for items without perception context.

    Returns:
        The five LD batch keys. A batch item whose ``lanes_ego`` is missing or
        empty is marked unavailable and contributes no loss; its target rows
        stay zero and are never read.
    """
    batch_size = len(reward_contexts)
    points = torch.zeros((batch_size, LD_TARGET_SLOTS, LD_POINTS, 2), dtype=torch.float32)
    point_valid = torch.zeros((batch_size, LD_TARGET_SLOTS, LD_POINTS), dtype=torch.bool)
    valid = torch.zeros((batch_size, LD_TARGET_SLOTS), dtype=torch.bool)
    class_id = torch.zeros((batch_size, LD_TARGET_SLOTS), dtype=torch.long)
    available = torch.zeros((batch_size,), dtype=torch.bool)

    for item_index, context in enumerate(reward_contexts):
        lanes = context.get("lanes_ego") if isinstance(context, Mapping) else None
        if not isinstance(lanes, (list, tuple)) or not lanes:
            continue
        if len(lanes) > LD_TARGET_SLOTS:
            raise ValueError(
                f"Batch item {item_index} carries {len(lanes)} lanes, exceeding the "
                f"contract capacity of {LD_TARGET_SLOTS}."
            )
        for lane_index, lane in enumerate(lanes):
            if not isinstance(lane, Mapping):
                raise ValueError(
                    f"Batch item {item_index} lane {lane_index} is not a mapping; the "
                    "LD contract needs both `type` and `points`."
                )
            lane_points = _lane_points(lane, lane_index)
            count = len(lane_points)
            points[item_index, lane_index, :count] = torch.tensor(
                lane_points, dtype=torch.float32
            )
            point_valid[item_index, lane_index, :count] = True
            valid[item_index, lane_index] = True
            class_id[item_index, lane_index] = _lane_class(lane, lane_index)
        available[item_index] = True

    return {
        LD_POINTS_KEY: points,
        LD_POINT_VALID_KEY: point_valid,
        LD_VALID_KEY: valid,
        LD_CLASS_KEY: class_id,
        LD_AVAILABLE_KEY: available,
    }


__all__ = ["build_ld_targets"]
