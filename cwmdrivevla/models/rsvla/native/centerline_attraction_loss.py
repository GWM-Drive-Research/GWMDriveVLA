"""GT-gated centerline attraction loss for query-head trajectory training.

Pulls predicted XY waypoints toward map centerlines via point-to-polyline
distance, but only when the GT trajectory itself is close to a centerline
(so lane-change / turn samples are not forced onto the wrong line).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def point_to_polyline_distance(
    points: torch.Tensor,
    polyline: torch.Tensor,
    point_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Min distance from each point to a single polyline of connected segments.

    Args:
        points: ``(T, 2)`` query points.
        polyline: ``(P, 2)`` vertices (padded entries ignored via ``point_mask``).
        point_mask: optional ``(P,)`` bool; True = valid vertex.

    Returns:
        ``(T,)`` distances. Infinite when the polyline has fewer than 2 valid
        vertices.
    """
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError(
            f"points must have shape (T, 2), got {tuple(points.shape)}"
        )
    if polyline.ndim != 2 or polyline.shape[-1] != 2:
        raise ValueError(
            f"polyline must have shape (P, 2), got {tuple(polyline.shape)}"
        )

    if point_mask is not None:
        valid = point_mask.to(dtype=torch.bool, device=polyline.device)
        if valid.ndim != 1 or valid.shape[0] != polyline.shape[0]:
            raise ValueError(
                "point_mask must have shape (P,), got "
                f"{tuple(valid.shape)} for P={polyline.shape[0]}"
            )
        poly = polyline[valid]
    else:
        poly = polyline

    t = points.shape[0]
    if poly.shape[0] < 2:
        return torch.full(
            (t,),
            float("inf"),
            device=points.device,
            dtype=points.dtype,
        )

    best = torch.full((t,), float("inf"), device=points.device, dtype=points.dtype)
    for i in range(poly.shape[0] - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        denom = torch.clamp((ab * ab).sum(), min=1e-6)
        t_clamp = torch.clamp(((points - a) * ab).sum(dim=-1) / denom, 0.0, 1.0)
        proj = a + t_clamp.unsqueeze(-1) * ab
        dist = torch.linalg.norm(points - proj, dim=-1)
        best = torch.minimum(best, dist)
    return best


def min_distance_to_centerlines(
    points: torch.Tensor,
    centerlines: torch.Tensor,
    centerline_point_mask: torch.Tensor,
) -> torch.Tensor:
    """Min distance from each point to any centerline polyline in one sample.

    Args:
        points: ``(T, 2)``.
        centerlines: ``(L, P, 2)``.
        centerline_point_mask: ``(L, P)`` bool.

    Returns:
        ``(T,)`` distances (inf if no usable centerline).
    """
    t = points.shape[0]
    best = torch.full(
        (t,), float("inf"), device=points.device, dtype=points.dtype
    )
    for lane_idx in range(centerlines.shape[0]):
        mask = centerline_point_mask[lane_idx]
        if mask.sum() < 2:
            continue
        dist = point_to_polyline_distance(
            points, centerlines[lane_idx], mask
        )
        best = torch.minimum(best, dist)
    return best


def compute_centerline_attraction_loss(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    centerline_points: torch.Tensor,
    centerline_point_mask: torch.Tensor,
    centerline_available: torch.Tensor,
    *,
    gate_m: float = 0.75,
    loss_type: str = "smooth_l1",
    smooth_l1_beta: float = 1.0,
) -> torch.Tensor:
    """Scalar attraction loss gated by GT proximity to centerlines.

    For each batch item with ``centerline_available`` and
    ``mean_t d(gt, CL) < gate_m``, contributes
    ``mean_t d(pred, CL)`` (optionally via Smooth-L1 against 0). Samples that
    fail the gate or lack centerlines contribute nothing. If the whole batch
    is inactive, returns a zero that stays connected to ``pred_xy``.
    """
    if pred_xy.ndim != 3 or pred_xy.shape[-1] != 2:
        raise ValueError(
            f"pred_xy must have shape (B, T, 2), got {tuple(pred_xy.shape)}"
        )
    if gt_xy.shape != pred_xy.shape:
        raise ValueError(
            "gt_xy shape must match pred_xy: "
            f"{tuple(gt_xy.shape)} != {tuple(pred_xy.shape)}"
        )
    if centerline_points.ndim != 4 or centerline_points.shape[-1] != 2:
        raise ValueError(
            "centerline_points must have shape (B, L, P, 2), got "
            f"{tuple(centerline_points.shape)}"
        )
    if centerline_point_mask.shape != centerline_points.shape[:3]:
        raise ValueError(
            "centerline_point_mask must have shape (B, L, P), got "
            f"{tuple(centerline_point_mask.shape)}"
        )
    bsz = pred_xy.shape[0]
    if centerline_available.shape != (bsz,):
        raise ValueError(
            "centerline_available must have shape (B,), got "
            f"{tuple(centerline_available.shape)}"
        )
    if gate_m < 0:
        raise ValueError(f"gate_m must be non-negative, got {gate_m}")

    loss_type = str(loss_type).lower()
    if loss_type not in {"smooth_l1", "l1", "mse"}:
        raise ValueError(
            f"Unsupported centerline attraction loss_type={loss_type!r}"
        )

    available = centerline_available.to(
        device=pred_xy.device, dtype=torch.bool
    )
    cl_points = centerline_points.to(
        device=pred_xy.device, dtype=pred_xy.dtype
    )
    cl_mask = centerline_point_mask.to(
        device=pred_xy.device, dtype=torch.bool
    )

    # Gate on GT distance only; do not backprop through the gate decision.
    with torch.no_grad():
        gt_means = []
        for b in range(bsz):
            if not bool(available[b].item()):
                gt_means.append(
                    torch.tensor(
                        float("inf"), device=pred_xy.device, dtype=pred_xy.dtype
                    )
                )
                continue
            gt_dist = min_distance_to_centerlines(
                gt_xy[b], cl_points[b], cl_mask[b]
            )
            finite = torch.isfinite(gt_dist)
            if not bool(finite.any().item()):
                gt_means.append(
                    torch.tensor(
                        float("inf"), device=pred_xy.device, dtype=pred_xy.dtype
                    )
                )
            else:
                gt_means.append(gt_dist[finite].mean())
        gt_mean = torch.stack(gt_means)
        gated = available & (gt_mean < float(gate_m))

    if not bool(gated.any().item()):
        return pred_xy.sum() * 0.0

    per_sample = []
    for b in range(bsz):
        if not bool(gated[b].item()):
            continue
        pred_dist = min_distance_to_centerlines(
            pred_xy[b], cl_points[b], cl_mask[b]
        )
        finite = torch.isfinite(pred_dist)
        if not bool(finite.any().item()):
            continue
        d = pred_dist[finite]
        if loss_type == "smooth_l1":
            term = F.smooth_l1_loss(
                d, torch.zeros_like(d), reduction="mean", beta=float(smooth_l1_beta)
            )
        elif loss_type == "mse":
            term = d.pow(2).mean()
        else:
            term = d.mean()
        per_sample.append(term)

    if not per_sample:
        return pred_xy.sum() * 0.0
    return torch.stack(per_sample).mean()
