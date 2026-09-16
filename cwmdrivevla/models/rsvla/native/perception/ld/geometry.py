"""ROI normalization and arc-length polyline resampling for the LD head.

Ported from the lerobot native Path A geometry/polyline kernels. Only the open
polyline path is kept, because the thoru LD contract has no closed contour
classes (see :data:`..contract.LD_AREA_CLASS_IDS`).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .contract import LD_POINTS, SAFE_SEGMENT_NORM_EPS


def _roi_tensors(
    reference: Tensor, roi_m: tuple[float, float, float, float]
) -> tuple[Tensor, Tensor]:
    x_min, x_max, y_min, y_max = roi_m
    if not x_max > x_min or not y_max > y_min:
        raise ValueError(
            f"`roi_m` must be ordered as (x_min, x_max, y_min, y_max), got {roi_m}."
        )
    offset = reference.new_tensor((x_min, y_min))
    scale = reference.new_tensor((x_max - x_min, y_max - y_min))
    return offset, scale


def normalize_xy(xy: Tensor, roi_m: tuple[float, float, float, float]) -> Tensor:
    """Linearly encode metric ego-frame XY without clipping out-of-ROI values."""
    if xy.shape[-1:] != (2,) or not xy.is_floating_point():
        raise ValueError(
            f"`xy` must be a floating tensor ending in dimension 2, got {tuple(xy.shape)}."
        )
    offset, scale = _roi_tensors(xy, roi_m)
    return (xy - offset) / scale


def denormalize_xy(xy: Tensor, roi_m: tuple[float, float, float, float]) -> Tensor:
    """Invert :func:`normalize_xy` back to metric ego-frame XY."""
    if xy.shape[-1:] != (2,) or not xy.is_floating_point():
        raise ValueError(
            f"`xy` must be a floating tensor ending in dimension 2, got {tuple(xy.shape)}."
        )
    offset, scale = _roi_tensors(xy, roi_m)
    return xy * scale + offset


def resample_open_polylines(
    points: Tensor,
    valid: Tensor,
    *,
    count: int = LD_POINTS,
) -> tuple[Tensor, Tensor]:
    """Arc-length resample a batch of open polylines to a fixed vertex count.

    Valid vertices keep their source order even when the validity mask is not
    prefix-contiguous. Degenerate polylines (all segments shorter than
    :data:`SAFE_SEGMENT_NORM_EPS`) collapse to their first vertex repeated.

    Args:
        points: ``(..., P, 2)`` metric vertices.
        valid: ``(..., P)`` boolean vertex mask; every leading item needs at
            least one valid vertex.
        count: output vertex count.

    Returns:
        ``(..., count, 2)`` resampled vertices and an all-true
        ``(..., count)`` mask.
    """
    if type(count) is not int or count <= 0:
        raise ValueError("Polyline resampling count must be a positive integer.")
    if points.ndim < 3 or points.shape[-1] != 2 or valid.shape != points.shape[:-1]:
        raise ValueError(
            "`points`/`valid` must have shapes (..., P, 2)/(..., P) with at least one leading axis."
        )

    leading_shape = points.shape[:-2]
    source_count = points.shape[-2]
    flattened_points = points.reshape(-1, source_count, 2)
    flattened_valid = valid.reshape(-1, source_count).bool()
    valid_counts = flattened_valid.sum(dim=-1)
    if not bool((valid_counts > 0).all()):
        raise ValueError("LD resampling requires at least one valid teacher point.")

    # Move valid vertices to the front while preserving their source order.
    positions = torch.arange(source_count, device=points.device).expand_as(flattened_valid)
    vertex_order = torch.argsort(
        positions + (~flattened_valid).to(dtype=positions.dtype) * source_count,
        dim=-1,
    )
    compact = flattened_points.gather(-2, vertex_order[..., None].expand(-1, -1, 2))

    starts = compact[:, :-1]
    ends = compact[:, 1:]
    segment_capacity = max(source_count - 1, 1)
    if source_count == 1:
        starts = compact
        ends = compact
    segment_positions = torch.arange(segment_capacity, device=points.device)
    segment_valid = segment_positions[None] < (valid_counts - 1).clamp_min(0)[:, None]
    lengths = torch.linalg.vector_norm(ends - starts, dim=-1)
    segment_valid &= lengths > SAFE_SEGMENT_NORM_EPS

    # Compact non-degenerate segments so a zero-length segment is never picked
    # at a repeated cumulative distance.
    segment_order = torch.argsort(
        segment_positions[None]
        + (~segment_valid).to(dtype=segment_positions.dtype) * segment_capacity,
        dim=-1,
    )
    starts = starts.gather(-2, segment_order[..., None].expand(-1, -1, 2))
    ends = ends.gather(-2, segment_order[..., None].expand(-1, -1, 2))
    lengths = lengths.gather(-1, segment_order)
    nondegenerate_counts = segment_valid.sum(dim=-1)
    active_segment = segment_positions[None] < nondegenerate_counts[:, None]
    lengths = lengths * active_segment

    cumulative_end = lengths.cumsum(dim=-1)
    total = cumulative_end[:, -1]
    fractions = torch.linspace(
        0.0, 1.0, count, dtype=points.dtype, device=points.device
    )
    sample_distance = total[:, None] * fractions[None]
    segment_index = torch.searchsorted(
        cumulative_end.contiguous(), sample_distance.contiguous(), right=False
    )
    segment_index = torch.minimum(
        segment_index, (nondegenerate_counts - 1).clamp_min(0)[:, None]
    )
    cumulative_start = torch.cat(
        (total.new_zeros((total.shape[0], 1)), cumulative_end[:, :-1]), dim=-1
    )
    selected_start = starts.gather(-2, segment_index[..., None].expand(-1, -1, 2))
    selected_end = ends.gather(-2, segment_index[..., None].expand(-1, -1, 2))
    selected_length = lengths.gather(-1, segment_index).clamp_min(SAFE_SEGMENT_NORM_EPS)
    selected_cumulative_start = cumulative_start.gather(-1, segment_index)
    interpolation_fraction = (
        sample_distance - selected_cumulative_start
    ) / selected_length
    resampled = selected_start + interpolation_fraction[..., None] * (
        selected_end - selected_start
    )

    degenerate = nondegenerate_counts == 0
    resampled = torch.where(
        degenerate[:, None, None], compact[:, :1].expand(-1, count, -1), resampled
    )
    output_shape = (*leading_shape, count)
    return (
        resampled.reshape(*leading_shape, count, 2),
        torch.ones(output_shape, dtype=torch.bool, device=points.device),
    )


def interpolate_polyline_points(points: Tensor, *, count: int) -> Tensor:
    """Linearly resample ``(..., P, 2)`` vertices along the point axis.

    The decoder predicts a compact :data:`~.contract.LD_NATIVE_POINTS` bank
    while the target contract keeps :data:`~.contract.LD_POINTS` ordered
    vertices; matching and loss align the two here.
    """
    if points.ndim < 2 or points.shape[-1] != 2 or points.shape[-2] <= 0:
        raise ValueError("Polyline points must have shape (..., P, 2) with P > 0.")
    if type(count) is not int or count <= 0:
        raise ValueError("Polyline interpolation count must be a positive integer.")
    if points.shape[-2] == count:
        return points
    leading_shape = points.shape[:-2]
    flattened = points.reshape(-1, points.shape[-2], 2).transpose(1, 2)
    resized = torch.nn.functional.interpolate(
        flattened, size=count, mode="linear", align_corners=True
    )
    return resized.transpose(1, 2).reshape(*leading_shape, count, 2)


__all__ = [
    "denormalize_xy",
    "interpolate_polyline_points",
    "normalize_xy",
    "resample_open_polylines",
]
