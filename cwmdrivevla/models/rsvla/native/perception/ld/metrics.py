"""Hungarian-matched LD evaluation metrics aligned with training supervision.

Uses the same query↔teacher assignment as :func:`compute_ld_loss`, but reports
interpretable scalars (metres / accuracy / recall) instead of loss terms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .contract import LD_CLASS_VOCABULARY, LD_NUM_CLASSES, LD_NUM_QUERIES, LD_POINTS, LD_ROI_M
from .geometry import interpolate_polyline_points, normalize_xy
from .loss import _direction_loss, _gather_matched_targets, _match_stage


def _logit_from_prob(probability: float) -> float:
    p = min(max(float(probability), 1e-4), 1.0 - 1e-4)
    return float(math.log(p / (1.0 - p)))


def prediction_from_pred_ld(
    pred_ld: Sequence[dict[str, Any]] | None,
    *,
    num_queries: int = LD_NUM_QUERIES,
    num_points: int = LD_POINTS,
) -> dict[str, Tensor]:
    """Rebuild a decoder-style prediction dict from serialized ``pred_ld`` rows.

    Offline metric scripts use this when only the compact JSONL export is
    available. Sub-threshold queries are already dropped during export, so
    recall/precision may differ slightly from inline eval on raw logits.
    """
    points = torch.full((1, num_queries, num_points, 2), -70.0, dtype=torch.float32)
    class_logits = torch.full(
        (1, num_queries, LD_NUM_CLASSES), -6.0, dtype=torch.float32
    )
    if not pred_ld:
        return {"points": points, "class_logits": class_logits}

    for query_index, lane in enumerate(pred_ld[:num_queries]):
        if not isinstance(lane, dict):
            continue
        raw_pts = lane.get("points") or []
        clean: list[list[float]] = []
        for vertex in raw_pts:
            if isinstance(vertex, (list, tuple)) and len(vertex) >= 2:
                clean.append([float(vertex[0]), float(vertex[1])])
        if len(clean) < 2:
            continue
        pts = torch.tensor(clean, dtype=torch.float32).unsqueeze(0)
        if pts.shape[1] != num_points:
            pts = interpolate_polyline_points(pts, count=num_points)
        points[0, query_index] = pts[0]

        class_id = int(lane.get("class_id", 0))
        if not (0 <= class_id < LD_NUM_CLASSES):
            continue
        score = float(lane.get("score", 0.5))
        class_logits[0, query_index, class_id] = _logit_from_prob(score)

    return {"points": points, "class_logits": class_logits}


@dataclass(frozen=True)
class LDMetricResult:
    """Per-sample LD metrics (only meaningful when ``ld_available=True``)."""

    point_l1_m: float
    point_l1_norm: float
    class_acc: float
    recall: float
    precision: float
    direction_cosine: float
    matched: int
    gt_lanes: int
    pred_positive: int


def _count_positive_predictions(
    class_logits: Tensor,
    *,
    score_thresh: float,
) -> int:
    """Queries whose argmax class is non-padding and above ``score_thresh``."""
    probs = class_logits.float().sigmoid()
    scores, labels = probs.max(dim=-1)
    positive = (labels != 0) & (scores >= float(score_thresh))
    return int(positive.sum().item())


@torch.no_grad()
def compute_ld_metrics(
    prediction: Mapping[str, Tensor | tuple[Mapping[str, Tensor], ...]],
    target_points: Tensor,
    target_point_valid: Tensor,
    target_valid: Tensor,
    target_class: Tensor,
    available: Tensor,
    *,
    score_thresh: float = 0.3,
) -> LDMetricResult | None:
    """Compute Hungarian-matched LD metrics for one batch item (or a batch).

    Returns ``None`` when ``available=False`` for the sole batch item, or when
    every item in a multi-item batch is unavailable (callers should pass ``B=1``
    during inference eval).
    """
    if available.ndim != 1 or target_valid.ndim != 2:
        raise ValueError("`available` must be (B,) and `target_valid` must be (B, S).")
    if available.numel() != 1:
        raise ValueError(
            "compute_ld_metrics currently expects batch size 1; got "
            f"{available.numel()}."
        )
    if not bool(available[0].item()):
        return None

    stage = prediction
    if "points" not in stage:
        stages = prediction.get("stages")
        if not stages:
            raise ValueError("LD prediction must contain `points` or non-empty `stages`.")
        stage = stages[-1]

    points = stage["points"]
    class_logits = stage["class_logits"]
    if not bool(torch.isfinite(points.float()).all()) or not bool(
        torch.isfinite(class_logits.float()).all()
    ):
        raise FloatingPointError("LD prediction contains non-finite values.")

    active = available.bool()
    valid = target_valid.bool() & active.unsqueeze(-1)

    matches, reversals = _match_stage(
        points,
        class_logits,
        target_points,
        target_point_valid,
        valid,
        target_class,
    )
    batch_ids, query_ids, class_ids, ordered_target = _gather_matched_targets(
        matches, reversals, target_points, target_point_valid, target_class
    )
    matched = int(batch_ids.numel())
    gt_lanes = int(valid[0].sum().item())
    pred_positive = _count_positive_predictions(class_logits[0], score_thresh=score_thresh)

    nan = float("nan")
    if matched == 0:
        return LDMetricResult(
            point_l1_m=nan,
            point_l1_norm=nan,
            class_acc=nan,
            recall=0.0 if gt_lanes else nan,
            precision=0.0 if pred_positive else nan,
            direction_cosine=nan,
            matched=0,
            gt_lanes=gt_lanes,
            pred_positive=pred_positive,
        )

    aligned = interpolate_polyline_points(
        points[batch_ids, query_ids].float(), count=LD_POINTS
    )
    diff_norm = normalize_xy(aligned, LD_ROI_M) - normalize_xy(ordered_target, LD_ROI_M)
    point_l1_norm = float(diff_norm.abs().sum().item() / (matched * LD_POINTS * 2))
    diff_m = aligned - ordered_target
    point_l1_m = float(diff_m.abs().sum().item() / (matched * LD_POINTS * 2))

    pred_cls = class_logits[batch_ids, query_ids].float().argmax(dim=-1)
    class_acc = float((pred_cls == class_ids).float().mean().item())

    direction_cosine = float(
        (1.0 - _direction_loss(aligned, ordered_target)).clamp(0.0, 1.0).mean().item()
    )

    recall = float(matched / gt_lanes) if gt_lanes else nan
    precision = float(matched / pred_positive) if pred_positive else nan

    return LDMetricResult(
        point_l1_m=point_l1_m,
        point_l1_norm=point_l1_norm,
        class_acc=class_acc,
        recall=recall,
        precision=precision,
        direction_cosine=direction_cosine,
        matched=matched,
        gt_lanes=gt_lanes,
        pred_positive=pred_positive,
    )


def ld_metric_result_to_dict(result: LDMetricResult) -> dict[str, Any]:
    """JSON-serializable view of :class:`LDMetricResult`."""
    return {
        "point_l1_m": result.point_l1_m,
        "point_l1_norm": result.point_l1_norm,
        "class_acc": result.class_acc,
        "recall": result.recall,
        "precision": result.precision,
        "direction_cosine": result.direction_cosine,
        "matched": result.matched,
        "gt_lanes": result.gt_lanes,
        "pred_positive": result.pred_positive,
    }


def compute_ld_metrics_from_pred_ld(
    pred_ld: Sequence[dict[str, Any]] | None,
    reward_context: Mapping[str, Any] | None,
    *,
    score_thresh: float = 0.3,
) -> LDMetricResult | None:
    """Offline LD metrics from exported ``pred_ld`` + ``reward_context``."""
    from .targets import build_ld_targets

    contexts = [reward_context if isinstance(reward_context, Mapping) else None]
    try:
        targets = build_ld_targets(contexts)
    except ValueError:
        return None
    if not bool(targets["ld_available"][0].item()):
        return None
    ld_out = prediction_from_pred_ld(pred_ld)
    return compute_ld_metrics(
        ld_out,
        targets["ld_points"],
        targets["ld_point_valid"],
        targets["ld_valid"],
        targets["ld_class"],
        targets["ld_available"],
        score_thresh=float(score_thresh),
    )


__all__ = [
    "LDMetricResult",
    "LD_CLASS_VOCABULARY",
    "compute_ld_metrics",
    "compute_ld_metrics_from_pred_ld",
    "ld_metric_result_to_dict",
    "prediction_from_pred_ld",
]
