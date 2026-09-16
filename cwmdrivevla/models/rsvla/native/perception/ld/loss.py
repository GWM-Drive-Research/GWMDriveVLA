"""Hungarian ordered-polyline matching and deep supervision for the LD head.

Ported from the lerobot native Path A LD loss, reduced to the thoru contract:

* every target is an open polyline, so the order bank is just
  ``{forward, reverse}`` and no cyclic permutation enumeration is needed;
* classification is plain ``maptrv2_focal`` sigmoid focal loss, not the
  DAMap geometry-aware hybrid;
* point regression is L1 in the ROI-normalized ``[0, 1]`` space;
* each decoder stage runs its own Hungarian solve (independent assignment).

Loss scale is kept comparable across ranks by all-reducing the averaging
factors, exactly as the reference implementation does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.distributed as distributed
import torch.nn.functional as functional
from torch import Tensor

from .contract import (
    LD_BACKGROUND_AVG_FACTOR_WEIGHT,
    LD_DIRECTION_WEIGHT,
    LD_FOCAL_ALPHA,
    LD_FOCAL_GAMMA,
    LD_MATCH_CLASS_WEIGHT,
    LD_MATCH_POINT_WEIGHT,
    LD_POINTS,
    LD_ROI_M,
    SAFE_SEGMENT_NORM_EPS,
)
from .geometry import interpolate_polyline_points, normalize_xy, resample_open_polylines
from .matching import LDMatch, empty_match, solve_linear_sum_assignment


@dataclass(frozen=True)
class LDLossResult:
    """Total LD loss plus its per-stage and per-term breakdown."""

    total: Tensor
    components: Mapping[str, Tensor]
    matched_count: int


def _distributed_mean(value: Tensor) -> Tensor:
    result = value.detach().clone()
    if distributed.is_available() and distributed.is_initialized():
        distributed.all_reduce(result, op=distributed.ReduceOp.SUM)
        result /= distributed.get_world_size()
    return result


def _sigmoid_focal_cost(logits: Tensor, target_class: Tensor) -> Tensor:
    """Focal classification cost of assigning each query to each target class."""
    probability = logits.sigmoid()
    negative = (
        (1 - LD_FOCAL_ALPHA)
        * probability.pow(LD_FOCAL_GAMMA)
        * -(1 - probability + 1.0e-8).log()
    )
    positive = (
        LD_FOCAL_ALPHA * (1 - probability).pow(LD_FOCAL_GAMMA) * -(probability + 1.0e-8).log()
    )
    return positive[:, target_class] - negative[:, target_class]


def _sigmoid_focal_loss(logits: Tensor, targets: Tensor, active_samples: Tensor) -> Tensor:
    """Sigmoid focal loss averaged by matched positives plus damped negatives."""
    cross_entropy = functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    probability = logits.sigmoid()
    pt = probability * targets + (1 - probability) * (1 - targets)
    alpha_t = LD_FOCAL_ALPHA * targets + (1 - LD_FOCAL_ALPHA) * (1 - targets)
    loss = alpha_t * (1 - pt).pow(LD_FOCAL_GAMMA) * cross_entropy
    weights = active_samples.to(dtype=loss.dtype, device=loss.device)[:, None, None]
    active_query = active_samples[:, None].expand(logits.shape[:2])
    foreground = targets.bool().any(dim=-1)
    avg_factor = (foreground & active_query).sum() + LD_BACKGROUND_AVG_FACTOR_WEIGHT * (
        (~foreground) & active_query
    ).sum()
    return (loss * weights).sum() / _distributed_mean(avg_factor.float()).clamp_min(1.0)


@torch.no_grad()
def _match_stage(
    points: Tensor,
    class_logits: Tensor,
    target_points: Tensor,
    target_point_valid: Tensor,
    target_valid: Tensor,
    target_class: Tensor,
) -> tuple[tuple[LDMatch, ...], tuple[Tensor, ...]]:
    """Assign queries to targets per batch item and record the chosen direction.

    Returns the assignments plus, for each batch item, a ``(M,)`` boolean
    tensor that is ``True`` where the reversed target order won.
    """
    matches: list[LDMatch] = []
    reversals: list[Tensor] = []
    for batch_index in range(points.shape[0]):
        target_indices = target_valid[batch_index].bool().nonzero().flatten()
        if not target_indices.numel():
            matches.append(empty_match(points.device))
            reversals.append(torch.zeros(0, dtype=torch.bool, device=points.device))
            continue
        resampled, _ = resample_open_polylines(
            target_points[batch_index, target_indices],
            target_point_valid[batch_index, target_indices].bool(),
            count=LD_POINTS,
        )
        normalized_target = normalize_xy(resampled.float(), LD_ROI_M)
        variants = torch.stack((normalized_target, normalized_target.flip(-2)), dim=1)
        aligned = interpolate_polyline_points(
            normalize_xy(points[batch_index].float(), LD_ROI_M), count=LD_POINTS
        )
        difference = (aligned[:, None, None] - variants[None]).abs().sum((-1, -2))
        geometry_cost, order = difference.min(dim=-1)
        class_cost = _sigmoid_focal_cost(
            class_logits[batch_index].float(), target_class[batch_index, target_indices].long()
        )
        cost = LD_MATCH_CLASS_WEIGHT * class_cost + LD_MATCH_POINT_WEIGHT * geometry_cost
        rows, columns = solve_linear_sum_assignment(cost.cpu().numpy())
        row_tensor = torch.as_tensor(rows, dtype=torch.long, device=points.device)
        column_tensor = torch.as_tensor(columns, dtype=torch.long, device=points.device)
        matches.append(LDMatch(row_tensor, target_indices[column_tensor]))
        reversals.append(order[row_tensor, column_tensor].bool())
    return tuple(matches), tuple(reversals)


def _gather_matched_targets(
    matches: Sequence[LDMatch],
    reversals: Sequence[Tensor],
    target_points: Tensor,
    target_point_valid: Tensor,
    target_class: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Flatten matched pairs into ``(batch_index, query_index, class, points)``."""
    batch_ids: list[Tensor] = []
    query_ids: list[Tensor] = []
    class_ids: list[Tensor] = []
    ordered_points: list[Tensor] = []
    for batch_index, (match, reversed_order) in enumerate(zip(matches, reversals)):
        if not match.target_indices.numel():
            continue
        resampled, _ = resample_open_polylines(
            target_points[batch_index, match.target_indices],
            target_point_valid[batch_index, match.target_indices].bool(),
            count=LD_POINTS,
        )
        ordered_points.append(
            torch.where(reversed_order[:, None, None], resampled.flip(-2), resampled).float()
        )
        batch_ids.append(torch.full_like(match.prediction_indices, batch_index))
        query_ids.append(match.prediction_indices)
        class_ids.append(target_class[batch_index, match.target_indices].long())
    if not ordered_points:
        empty_long = torch.empty(0, dtype=torch.long, device=target_points.device)
        return (
            empty_long,
            empty_long,
            empty_long,
            target_points.new_empty((0, LD_POINTS, 2), dtype=torch.float32),
        )
    return (
        torch.cat(batch_ids),
        torch.cat(query_ids),
        torch.cat(class_ids),
        torch.cat(ordered_points),
    )


def _direction_loss(prediction_m: Tensor, target_m: Tensor) -> Tensor:
    """Mean per-segment cosine mismatch between predicted and target tangents."""
    prediction_segments = prediction_m[:, 1:] - prediction_m[:, :-1]
    target_segments = target_m[:, 1:] - target_m[:, :-1]
    prediction_norm = torch.linalg.vector_norm(prediction_segments, dim=-1)
    target_norm = torch.linalg.vector_norm(target_segments, dim=-1)
    safe = (prediction_norm > SAFE_SEGMENT_NORM_EPS) & (target_norm > SAFE_SEGMENT_NORM_EPS)
    prediction_direction = prediction_segments / prediction_norm.clamp_min(
        SAFE_SEGMENT_NORM_EPS
    ).unsqueeze(-1)
    target_direction = target_segments / target_norm.clamp_min(
        SAFE_SEGMENT_NORM_EPS
    ).unsqueeze(-1)
    per_segment = 1 - (prediction_direction * target_direction).sum(-1)
    return (per_segment * safe.to(per_segment.dtype)).sum(dim=-1) / safe.sum(dim=-1).clamp_min(1)


def _compute_stage_loss(
    stage: Mapping[str, Tensor],
    target_points: Tensor,
    target_point_valid: Tensor,
    target_valid: Tensor,
    target_class: Tensor,
    active_samples: Tensor,
    *,
    class_weight: float,
    point_weight: float,
    direction_weight: float,
) -> tuple[dict[str, Tensor], int]:
    points = stage["points"]
    class_logits = stage["class_logits"]
    if not bool(torch.isfinite(points.float()).all()) or not bool(
        torch.isfinite(class_logits.float()).all()
    ):
        raise FloatingPointError("LD stage prediction contains non-finite values.")

    matches, reversals = _match_stage(
        points, class_logits, target_points, target_point_valid, target_valid, target_class
    )
    batch_ids, query_ids, class_ids, ordered_target = _gather_matched_targets(
        matches, reversals, target_points, target_point_valid, target_class
    )
    matched_count = int(batch_ids.numel())

    class_targets = torch.zeros_like(class_logits)
    class_targets[batch_ids, query_ids, class_ids] = 1
    class_loss = _sigmoid_focal_loss(class_logits.float(), class_targets, active_samples)

    graph_zero = points.float().sum() * 0.0
    if matched_count:
        aligned = interpolate_polyline_points(
            points[batch_ids, query_ids].float(), count=LD_POINTS
        )
        point_avg_factor = _distributed_mean(
            points.new_tensor(float(matched_count), dtype=torch.float32)
        ).clamp_min(1.0)
        point_loss = (
            normalize_xy(aligned, LD_ROI_M) - normalize_xy(ordered_target, LD_ROI_M)
        ).abs().sum() / point_avg_factor
        direction_loss = _direction_loss(aligned, ordered_target).sum() / point_avg_factor
    else:
        point_loss = graph_zero
        direction_loss = graph_zero

    total = class_weight * class_loss + point_weight * point_loss + direction_weight * direction_loss
    return (
        {
            "total": total,
            "class": class_loss,
            "points": point_loss,
            "direction": direction_loss,
        },
        matched_count,
    )


def compute_ld_loss(
    prediction: Mapping[str, Tensor | tuple[Mapping[str, Tensor], ...]],
    target_points: Tensor,
    target_point_valid: Tensor,
    target_valid: Tensor,
    target_class: Tensor,
    available: Tensor,
    *,
    class_weight: float = LD_MATCH_CLASS_WEIGHT,
    point_weight: float = LD_MATCH_POINT_WEIGHT,
    direction_weight: float = LD_DIRECTION_WEIGHT,
) -> LDLossResult:
    """Deep-supervise every decoder stage against the fixed-capacity LD targets.

    The total is ``final_stage + mean(auxiliary_stages)``, so adding refinement
    stages does not silently rescale the LD contribution to the joint loss.

    Batch items with ``available=False`` are excluded from both matching and
    the averaging factors; when no item is available the returned total is a
    graph-connected zero that produces no gradient.
    """
    stages = prediction.get("stages")
    if stages is None:
        stages = (prediction,)
    if not stages:
        raise ValueError("At least one LD refinement stage is required.")
    if available.shape != target_valid.shape[:1]:
        raise ValueError("`available` must have shape (B,).")

    active_samples = available.bool()
    target_valid = target_valid.bool() & active_samples.unsqueeze(-1)

    stage_totals: list[Tensor] = []
    components: dict[str, Tensor] = {}
    matched_counts: list[int] = []
    for index, stage in enumerate(stages):
        stage_components, matched_count = _compute_stage_loss(
            stage,
            target_points,
            target_point_valid,
            target_valid,
            target_class,
            active_samples,
            class_weight=class_weight,
            point_weight=point_weight,
            direction_weight=direction_weight,
        )
        stage_totals.append(stage_components["total"])
        matched_counts.append(matched_count)
        for name, value in stage_components.items():
            if name != "total":
                components[f"stage{index}_{name}"] = value

    final_total = stage_totals[-1]
    auxiliary_total = (
        torch.stack(stage_totals[:-1]).mean() if len(stage_totals) > 1 else final_total * 0.0
    )
    components["final_total"] = final_total
    components["auxiliary_mean_total"] = auxiliary_total
    return LDLossResult(
        total=final_total + auxiliary_total,
        components=components,
        matched_count=matched_counts[-1],
    )


__all__ = ["LDLossResult", "compute_ld_loss"]
