"""Source yaw inference and asset-free historical decode tensor preparation."""
from __future__ import annotations
import torch
from .native.geometry import rotation as _rotation_mod
from .rendering import parse_history_pairs

def infer_so3_rot_from_xy(xy: torch.Tensor, stationary_eps: float = 1e-3) -> torch.Tensor:
    """
    Infer yaw-only SO(3) rotation matrices from a planar xy trajectory.

    Stationary-segment robustification:
        For steps where ``|xy[t+1] - xy[t]| <= stationary_eps`` the direction is
        undefined, and naive ``atan2(dy, dx)`` on signed-zero floats (e.g. 0.0 vs -0.0
        after rounding) can yield spurious ``0 / ±pi`` jumps. These fake jumps are
        later unwrapped into large bogus rotations by ``theta_smooth``, which in turn
        forces the unicycle encoder to synthesize huge curvature values that blow up
        the reconstructed trajectory. We replace such ill-defined yaws by the most
        recent valid yaw (forward fill); if the entire prefix is stationary, we back
        fill with the first valid yaw and fall back to 0 if no valid direction exists.

    Args:
        xy: (..., T, 2)
        stationary_eps: step norm below which the step is treated as stationary.
    Returns:
        rot: (..., T, 3, 3)
    """
    if xy.ndim < 2 or xy.shape[-1] != 2:
        raise ValueError(f"xy shape 必须为 (..., T, 2), got {tuple(xy.shape)}")

    T = xy.shape[-2]
    if T == 0:
        raise ValueError("xy must have at least one time step")

    # yaw[t] from local direction; for the last step, reuse previous direction.
    d = xy[..., 1:, :] - xy[..., :-1, :]  # (..., T-1, 2)
    if d.shape[-2] == 0:
        yaw = torch.zeros(xy.shape[:-1], device=xy.device, dtype=xy.dtype)
    else:
        norm = torch.linalg.norm(d, dim=-1)  # (..., T-1)
        yaw_seg = torch.atan2(d[..., 1], d[..., 0])  # (..., T-1)
        valid = norm > stationary_eps  # (..., T-1) bool

        # Forward fill: for each t, replace invalid yaw_seg[t] by the last valid yaw_seg[<=t].
        # Any leading invalid entries stay invalid after the forward pass; we'll fix them
        # by a backward fill so they adopt the first valid yaw to the right.
        idx = torch.arange(valid.shape[-1], device=valid.device)
        # Forward max of valid-indices: for each t, the last valid index with j<=t (or -1).
        fwd_idx = torch.where(valid, idx, torch.full_like(idx, -1))
        fwd_idx = torch.cummax(fwd_idx, dim=-1).values  # (..., T-1)
        # Backward min of valid-indices: for each t, the first valid index with j>=t (or T).
        T_minus_1 = valid.shape[-1]
        bwd_idx_fwd = torch.where(valid, idx, torch.full_like(idx, T_minus_1))
        bwd_idx = torch.flip(
            torch.cummin(torch.flip(bwd_idx_fwd, dims=[-1]), dim=-1).values, dims=[-1]
        )  # (..., T-1)

        # Gather fills; guard against fully-invalid rows by clamping to a safe index and
        # masking with a zero fallback yaw afterwards.
        any_valid = valid.any(dim=-1, keepdim=True)  # (..., 1)
        safe_fwd = torch.clamp(fwd_idx, min=0)
        safe_bwd = torch.clamp(bwd_idx, max=T_minus_1 - 1)

        yaw_fwd = torch.gather(yaw_seg, -1, safe_fwd)
        yaw_bwd = torch.gather(yaw_seg, -1, safe_bwd)

        has_fwd = fwd_idx >= 0  # (..., T-1)
        # Prefer forward-filled value; if no valid predecessor, use backward-filled.
        yaw_filled = torch.where(has_fwd, yaw_fwd, yaw_bwd)
        # For rows with no valid step at all, fall back to 0.
        yaw_filled = torch.where(any_valid, yaw_filled, torch.zeros_like(yaw_filled))
        # Keep original yaw where valid (it already matches yaw_fwd there but stay explicit).
        yaw_seg = torch.where(valid, yaw_seg, yaw_filled)

        yaw = torch.cat([yaw_seg[..., :1], yaw_seg], dim=-1)  # (..., T)

    rot2d = _rotation_mod.rotation_matrix_torch(yaw)  # (..., T, 2, 2)
    rot3d = _rotation_mod.rot_2d_to_3d(rot2d)  # (..., T, 3, 3)
    return rot3d


def history_to_tensors(human_text, *, device="cpu"):
    pairs = parse_history_pairs(human_text)
    xy = torch.tensor(pairs,dtype=torch.float32,device=device).unsqueeze(0)
    xyz = torch.cat([xy,torch.zeros((*xy.shape[:2],1),device=device,dtype=xy.dtype)],dim=-1)
    return xyz,infer_so3_rot_from_xy(xy)
