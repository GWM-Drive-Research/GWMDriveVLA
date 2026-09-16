from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .loss import CombinedDepthLoss


def compute_depth_loss(
    *,
    depth_pred: torch.Tensor,
    depth_labels: torch.Tensor,
    depth_conf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Depth loss for v2 geometric_adapter.

    Notes:
    - Uses existing `CombinedDepthLoss` defaults.
    - Masks invalid depth by `isfinite & > 0`.
    """

    criterion = CombinedDepthLoss(
        alpha_grad=1.0,
        alpha_ssim=1.0,
        main_loss="l1",
        grad_scales=(1, 2, 4),
        metric_mode="logl1",
        metric_eps=1e-6,
    )
    mask = torch.isfinite(depth_labels) & (depth_labels > 0)
    parts = criterion(
        depth_pred,
        depth_labels,
        mask=mask,
        conf=depth_conf,
        normalize=True,
        normalize_mode="minmax",
        return_parts=True,
    )
    return parts["total"]


def compute_pts_ego_loss(
    *,
    pts_ego_pred: torch.Tensor,
    pts_ego_labels: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    loss_type: str = "l1",
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute loss for predicted ego-coordinate 3D points.
    
    Args:
        pts_ego_pred: (B, N, 3) predicted 3D points in ego coordinate
        pts_ego_labels: (B, N, 3) ground truth 3D points in ego coordinate
        mask: (B, N) optional boolean mask for valid points (True = valid)
        loss_type: "l1" or "l2" or "smooth_l1"
        reduction: "mean" or "sum" or "none"
    
    Returns:
        loss: scalar tensor (if reduction="mean"/"sum") or (B, N) tensor (if reduction="none")
    """
    if not torch.is_tensor(pts_ego_pred) or not torch.is_tensor(pts_ego_labels):
        raise TypeError("pts_ego_pred and pts_ego_labels must be torch.Tensor")
    
    if pts_ego_pred.shape != pts_ego_labels.shape:
        raise ValueError(
            f"Shape mismatch: pts_ego_pred {pts_ego_pred.shape} vs pts_ego_labels {pts_ego_labels.shape}"
        )
    
    if pts_ego_pred.dim() != 3 or pts_ego_pred.shape[-1] != 3:
        raise ValueError(f"Expected (B, N, 3), got {pts_ego_pred.shape}")
    
    # Default mask: valid if all coordinates are finite
    if mask is None:
        mask = torch.isfinite(pts_ego_labels).all(dim=-1) & torch.isfinite(pts_ego_pred).all(dim=-1)
    else:
        # Ensure mask is boolean and has shape (B, N)
        if mask.dim() == 3 and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if mask.dim() != 2 or mask.shape != pts_ego_pred.shape[:2]:
            raise ValueError(f"Mask shape {mask.shape} does not match pts_ego_pred shape {pts_ego_pred.shape[:2]}")
        mask = mask.bool()
        # Also check for finite values
        mask = mask & torch.isfinite(pts_ego_labels).all(dim=-1) & torch.isfinite(pts_ego_pred).all(dim=-1)
    
    # Compute per-point L1/L2 distance
    loss_type = str(loss_type).lower()
    if loss_type == "l1":
        per_point_loss = torch.abs(pts_ego_pred - pts_ego_labels).sum(dim=-1)  # (B, N)
    elif loss_type == "l2":
        per_point_loss = torch.norm(pts_ego_pred - pts_ego_labels, p=2, dim=-1)  # (B, N)
    elif loss_type == "smooth_l1":
        per_point_loss = F.smooth_l1_loss(
            pts_ego_pred, pts_ego_labels, reduction="none"
        ).sum(dim=-1)  # (B, N)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}, expected 'l1', 'l2', or 'smooth_l1'")
    
    # Apply mask
    per_point_loss = per_point_loss * mask.to(dtype=per_point_loss.dtype)
    
    # Reduction
    reduction = str(reduction).lower()
    if reduction == "mean":
        # Mean over valid points only
        valid_count = mask.sum().clamp_min(1.0)
        return per_point_loss.sum() / valid_count
    elif reduction == "sum":
        return per_point_loss.sum()
    elif reduction == "none":
        return per_point_loss
    else:
        raise ValueError(f"Unsupported reduction: {reduction}, expected 'mean', 'sum', or 'none'")

