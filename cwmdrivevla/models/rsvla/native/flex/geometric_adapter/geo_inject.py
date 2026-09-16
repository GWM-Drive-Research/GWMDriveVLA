from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _infer_merge_params(*, image_grid_thw: torch.Tensor, n_tokens: int) -> tuple[int, int, int, int] | None:
    """
    Infer merged token grid and merge_size from image_grid_thw (T,H,W before merge) and n_tokens (after merge).

    Qwen3-VL uses spatial_merge_size^2 tokens merged into one, so:
      n_tokens = T*H*W / (merge_size^2)
    """

    if (not torch.is_tensor(image_grid_thw)):
        return None
    if image_grid_thw.numel() % 3 != 0:
        return None
    g = image_grid_thw.reshape(-1, 3)
    # If batched, require all rows identical for now.
    if g.shape[0] > 1:
        g0 = g[0]
        if not torch.all(g == g0):
            return None
        g = g0.view(1, 3)
    t = int(g.view(-1)[0].item())
    h0 = int(g.view(-1)[1].item())
    w0 = int(g.view(-1)[2].item())
    if t <= 0 or h0 <= 0 or w0 <= 0 or n_tokens <= 0:
        return None
    total = t * h0 * w0
    if total % int(n_tokens) != 0:
        return None
    merge_len = total // int(n_tokens)
    ms = int(round(float(merge_len) ** 0.5))
    if ms <= 0 or ms * ms != int(merge_len):
        return None
    if h0 % ms != 0 or w0 % ms != 0:
        return None
    return t, h0 // ms, w0 // ms, ms


def _try_index_by_camera_ids(x: Any, camera_ids: Optional[torch.Tensor]) -> Any:
    """
    Best-effort indexing helper for geo_meta entries that may be:
    - Tensor with leading camera dimension (C, ...)
    - list/tuple of length C
    - dict keyed by int camera id
    """

    if camera_ids is None:
        return x
    if torch.is_tensor(x):
        # If x has leading camera dimension, gather by camera_ids.
        if x.dim() >= 1 and x.shape[0] >= int(torch.max(camera_ids).item()) + 1:
            # camera_ids: (B,)
            idx = camera_ids.to(device=x.device).long().view(-1)
            return x.index_select(0, idx)
        return x
    if isinstance(x, (list, tuple)):
        idx = camera_ids.long().view(-1).tolist()
        return torch.stack([x[i] for i in idx], dim=0) if torch.is_tensor(x[0]) else [x[i] for i in idx]
    if isinstance(x, dict):
        idx = camera_ids.long().view(-1).tolist()
        vals = [x[int(i)] for i in idx]
        return torch.stack(vals, dim=0) if torch.is_tensor(vals[0]) else vals
    return x


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """
    Quaternion (w,x,y,z) -> rotation matrix (3,3).

    Assumption: q is in (w,x,y,z) order (common in autonomous driving datasets).
    """

    if q.numel() != 4:
        raise ValueError(f"Expected quaternion with 4 elements, got shape={tuple(q.shape)}")
    q = q.view(4).to(dtype=torch.float32)
    q = q / (q.norm(p=2) + 1e-8)
    w, x, y, z = q.unbind(0)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    R = torch.stack(
        [
            torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)]),
            torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)]),
            torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz]),
        ],
        dim=0,
    )
    return R


def _select_per_image(
    seq: Any,
    *,
    image_index: int | None,
    batch_index: int | None,
    local_index: int | None,
) -> Any:
    """
    Select per-image item from a nested structure.

    Supported:
    - flat list/tuple: seq[image_index]
    - batched list/tuple: seq[batch_index][local_index]
    - tensor: handle similarly
    """

    if seq is None:
        return None
    if image_index is None and (batch_index is None or local_index is None):
        return None

    if torch.is_tensor(seq):
        if seq.dim() >= 2 and batch_index is not None and local_index is not None:
            return seq[batch_index, local_index]
        if seq.dim() >= 1 and image_index is not None:
            return seq[image_index]
        return None

    if isinstance(seq, (list, tuple)):
        if len(seq) == 0:
            return None
        if batch_index is not None and local_index is not None and isinstance(seq[0], (list, tuple)):
            if batch_index < len(seq) and local_index < len(seq[batch_index]):
                return seq[batch_index][local_index]
            return None
        if image_index is not None and image_index < len(seq):
            return seq[image_index]
        return None

    return seq


def resolve_intrinsics_extrinsics_for_image(
    *,
    geo_meta: Any | None,
    image_grid_thw: Optional[torch.Tensor],
    n_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Resolve K (3,3), R (3,3), t (3,) for the CURRENT image.

    Requirements:
    - geo_meta["intrinsics"] and geo_meta["extrinsics"] are present
    - geo_meta provides per-image index info injected by pipeline:
      - "_image_index": global image index in flattened list
      - "_batch_index" and "_local_image_index" (preferred)

    Intrinsics scaling:
    - If geo_meta["intrinsics_src_wh"] exists (w,h per image), we scale K to the target size.
    - Target size priority:
        1) geo_meta["intrinsics_dst_wh"] (w,h per image) if provided
        2) inferred from image_grid_thw and patch_size
    """

    if geo_meta is None or not isinstance(geo_meta, dict):
        return None
    if image_grid_thw is None or (not torch.is_tensor(image_grid_thw)):
        return None

    image_index = geo_meta.get("_image_index", None)
    batch_index = geo_meta.get("_batch_index", None)
    local_index = geo_meta.get("_local_image_index", None)
    try:
        image_index = int(image_index) if image_index is not None else None
        batch_index = int(batch_index) if batch_index is not None else None
        local_index = int(local_index) if local_index is not None else None
    except Exception:
        image_index = None
        batch_index = None
        local_index = None

    K_raw = _select_per_image(geo_meta.get("intrinsics", None), image_index=image_index, batch_index=batch_index, local_index=local_index)
    E_raw = _select_per_image(geo_meta.get("extrinsics", None), image_index=image_index, batch_index=batch_index, local_index=local_index)
    if K_raw is None or E_raw is None:
        return None

    K = torch.tensor(K_raw, dtype=torch.float32, device=device).view(3, 3)

    # Optional scaling: src_wh -> dst_wh inferred from image_grid_thw and patch_size
    patch_size = int(geo_meta.get("patch_size", 16))
    g = image_grid_thw.view(-1)
    dst_wh = _select_per_image(
        geo_meta.get("intrinsics_dst_wh", None), image_index=image_index, batch_index=batch_index, local_index=local_index
    )
    if dst_wh is None:
        dst_wh = (int(g[2].item()) * patch_size, int(g[1].item()) * patch_size)

    src_wh = _select_per_image(
        geo_meta.get("intrinsics_src_wh", None), image_index=image_index, batch_index=batch_index, local_index=local_index
    )
    if src_wh is not None:
        try:
            sw, sh = int(src_wh[0]), int(src_wh[1])
            dw, dh = int(dst_wh[0]), int(dst_wh[1])
            if sw > 0 and sh > 0 and dw > 0 and dh > 0 and (sw != dw or sh != dh):
                sx = float(dw) / float(sw)
                sy = float(dh) / float(sh)
                S = torch.tensor([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
                K = S @ K
        except Exception:
            pass

    # Extrinsics: expect dict with sensor_translation/sensor_rotation (quat wxyz)
    if not isinstance(E_raw, dict):
        return None
    t_raw = E_raw.get("sensor_translation", None)
    q_raw = E_raw.get("sensor_rotation", None)
    if t_raw is None or q_raw is None:
        return None
    t = torch.tensor(t_raw, dtype=torch.float32, device=device).view(3)
    q = torch.tensor(q_raw, dtype=torch.float32, device=device).view(4)
    R = _quat_wxyz_to_rotmat(q).to(device=device)

    return K.to(dtype=dtype), R.to(dtype=dtype), t.to(dtype=dtype)


def resolve_intrinsics_extrinsics_for_batch(
    *,
    geo_meta: Any | None,
    image_grid_thw: Optional[torch.Tensor],
    n_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Fast path: directly use batched camera tensors if provided in geo_meta.

    Expected keys (preferred):
    - geo_meta["geo_K"]: (B,3,3)
    - geo_meta["geo_R"]: (B,3,3)
    - geo_meta["geo_t"]: (B,3)
    """
    if geo_meta is None or not isinstance(geo_meta, dict):
        return None
    K = geo_meta.get("geo_K", None)
    R = geo_meta.get("geo_R", None)
    t = geo_meta.get("geo_t", None)
    if not (torch.is_tensor(K) and torch.is_tensor(R) and torch.is_tensor(t)):
        return None
    if K.dim() != 3 or R.dim() != 3 or t.dim() != 2:
        return None
    if K.shape[-2:] != (3, 3) or R.shape[-2:] != (3, 3) or t.shape[-1] != 3:
        return None
    B = int(K.shape[0])
    if int(R.shape[0]) != B or int(t.shape[0]) != B:
        return None
    return K.to(device=device, dtype=dtype), R.to(device=device, dtype=dtype), t.to(device=device, dtype=dtype)


def depth_map_to_pointmap(
    *,
    depth_map: torch.Tensor,
    K: torch.Tensor,
    R_ego_cam: torch.Tensor,
    t_ego_cam: torch.Tensor,
    patch_size: int = 16,
    merge_size: int = 1,
    is_token_resolution: bool = False,
) -> torch.Tensor | None:
    """
    将深度图转换为 pointmap (ego 坐标系下的 3D 点图)。
    
    注意：
    - 如果 is_token_resolution=True：深度图是 token 分辨率 (B, ph, pw)，每个像素代表一个 patch
    - 如果 is_token_resolution=False：深度图是全分辨率 (B, H, W)，但每个像素仍然代表一个 patch
      的深度值（因为是从 patch 级 token 预测的，即使上采样到全分辨率，语义上仍是 patch 级别）
    
    无论哪种情况，都需要将 patch 索引转换为原始图像的像素坐标。
    
    对比：depth_to_pointmap_camera（在 infer_depth_physicalai_clip_pkl.py 中）处理的深度图
    来自 Depth-Anything-3，每个像素直接对应原始图像的一个像素，因此不需要考虑 patch_size。
    
    Args:
        depth_map: (B, H, W) 或 (B, 1, H, W) 深度图，来自 DPTDepthHead 或 DepthBinHead
        K: (3, 3) 相机内参矩阵
        R_ego_cam: (3, 3) 从相机坐标系到 ego 坐标系的旋转矩阵
        t_ego_cam: (3,) 从相机坐标系到 ego 坐标系的平移向量
        patch_size: patch 大小，用于将深度图的 patch 索引转换为原始图像的像素坐标
        merge_size: merge 大小（用于计算实际的 patch 步长）
        is_token_resolution: 如果 True，深度图是 token 分辨率 (ph, pw)；如果 False，是全分辨率 (H, W)
        
    Returns:
        pointmap: (B, H_out, W_out, 3) ego 坐标系下的 3D 点图，或 None
        - 如果 is_token_resolution=True，返回 (B, ph, pw, 3)
        - 如果 is_token_resolution=False，返回 (B, H, W, 3)
    """
    if not torch.is_tensor(depth_map):
        return None
    
    # 确保深度图是 (B, H, W) 格式
    if depth_map.dim() == 4:
        depth_map = depth_map.squeeze(1)  # (B, H, W)
    if depth_map.dim() != 3:
        return None
    
    B, H, W = depth_map.shape

    # Normalize shapes:
    # K: (3,3) or (B,3,3); R: (3,3) or (B,3,3); t: (3,) or (B,3)
    if torch.is_tensor(K) and K.dim() == 2:
        K = K.unsqueeze(0)
    if torch.is_tensor(R_ego_cam) and R_ego_cam.dim() == 2:
        R_ego_cam = R_ego_cam.unsqueeze(0)
    if torch.is_tensor(t_ego_cam) and t_ego_cam.dim() == 1:
        t_ego_cam = t_ego_cam.unsqueeze(0)

    if (not torch.is_tensor(K)) or (not torch.is_tensor(R_ego_cam)) or (not torch.is_tensor(t_ego_cam)):
        return None
    if K.shape[0] == 1 and B > 1:
        K = K.expand(B, -1, -1)
    if R_ego_cam.shape[0] == 1 and B > 1:
        R_ego_cam = R_ego_cam.expand(B, -1, -1)
    if t_ego_cam.shape[0] == 1 and B > 1:
        t_ego_cam = t_ego_cam.expand(B, -1)
    if K.shape[0] != B or R_ego_cam.shape[0] != B or t_ego_cam.shape[0] != B:
        return None
    
    # 创建像素坐标网格
    rows = torch.arange(int(H), device=depth_map.device, dtype=depth_map.dtype)
    cols = torch.arange(int(W), device=depth_map.device, dtype=depth_map.dtype)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    
    # 像素坐标 (u, v)，考虑 patch_size 和 merge_size
    # 无论深度图是 token 分辨率还是全分辨率，每个像素都代表一个 patch
    # 所以需要将 patch 索引转换为原始图像的像素坐标
    effective_patch_size = patch_size * merge_size
    u = (xx + 0.5) * float(effective_patch_size)  # (H, W)
    v = (yy + 0.5) * float(effective_patch_size)  # (H, W)
    
    # 转换为齐次坐标 (H, W, 3)
    ones = torch.ones_like(u)
    pix = torch.stack([u, v, ones], dim=-1)  # (H, W, 3)
    pix = pix.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 3)
    pix_flat = pix.reshape(B, H * W, 3)  # (B, H*W, 3)
    
    # 将像素坐标转换为相机坐标系下的射线
    Kinv = torch.linalg.inv(K.to(dtype=torch.float32)).to(dtype=depth_map.dtype)  # (B,3,3)
    cam = pix_flat @ Kinv.transpose(1, 2)  # (B, H*W, 3)
    rays = F.normalize(cam, dim=-1, eps=1e-6)  # (B, H*W, 3)
    
    # 将深度图展平并应用深度
    depth_flat = depth_map.reshape(B, H * W, 1)  # (B, H*W, 1)
    p_cam = rays * depth_flat  # (B, H*W, 3)
    
    # 转换到 ego 坐标系
    p_ego = (p_cam @ R_ego_cam.transpose(1, 2)) + t_ego_cam.view(B, 1, 3)  # (B, H*W, 3)
    
    # 重塑为 pointmap 格式 (B, H, W, 3)
    pointmap = p_ego.reshape(B, H, W, 3)
    return pointmap


def _pointmap_to_per_token_pts(
    *,
    pointmap: torch.Tensor,
    image_grid_thw: torch.Tensor,
    n_tokens: int,
) -> torch.Tensor | None:
    """
    将 pointmap 转换为 per-token 3D 点。
    
    注意：此函数可以处理两种分辨率的 pointmap：
    - 全分辨率 (B, H, W, 3)：会下采样到 token 分辨率 (gh, gw)
    - Token 分辨率 (B, gh, gw, 3)：如果尺寸匹配，下采样是恒等操作
    
    Args:
        pointmap: (H,W,3) 或 (B,H,W,3) 或 (B,gh,gw,3) pointmap tensor
        image_grid_thw: (T, H, W) grid info
        n_tokens: token 数量
        
    Returns:
        pts: (B, N, 3) per-token 3D 点，或 None
    """
    if not torch.is_tensor(pointmap):
        return None
    if image_grid_thw is None or (not torch.is_tensor(image_grid_thw)):
        return None
    
    pm = pointmap
    # shapes: (H,W,3) | (B,H,W,3)
    if pm.dim() == 3 and pm.shape[-1] == 3:
        pm = pm.unsqueeze(0)
    if pm.dim() != 4 or pm.shape[-1] != 3:
        return None

    grid = _infer_merge_params(image_grid_thw=image_grid_thw, n_tokens=int(n_tokens))
    if grid is None:
        return None
    t, gh, gw, _ms = grid
    if t != 1:
        # current experiment: single frame per image
        return None

    # Resize pointmap (B,H,W,3) -> (B,3,gh,gw) -> (B,gh*gw,3)
    # 如果 pointmap 已经是 token 分辨率 (B, gh, gw, 3)，下采样是恒等操作
    pm_chw = pm.permute(0, 3, 1, 2).contiguous()
    if pm_chw.shape[-2:] == (int(gh), int(gw)):
        # 已经是目标尺寸，跳过下采样
        pm_small = pm_chw
    else:
        pm_small = F.interpolate(pm_chw, size=(int(gh), int(gw)), mode="bilinear", align_corners=False)
    pts = pm_small.permute(0, 2, 3, 1).contiguous().reshape(int(pm_small.shape[0]), int(gh * gw), 3)
    if pts.shape[1] != int(n_tokens):
        return None
    return pts


def resolve_pointmap_ego_tokens(
    *,
    geo_meta: Any | None,
    camera_ids: Optional[torch.Tensor],
    image_grid_thw: Optional[torch.Tensor],
    n_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """
    Resolve ego pointmap into per-token ego points.

    Expected `geo_meta` formats (best effort):
    - geo_meta["pointmap_ego"]: (H,W,3) or (B,H,W,3) or (C,H,W,3) - GT pointmap
    - geo_meta["pointmap_labels"]: same as above (from dataset/preprocess)
    - geo_meta["_predicted_pointmap"]: (B,H,W,3) - predicted pointmap from depth head

    We resize pointmap to merged token grid (h,w) inferred from image_grid_thw and n_tokens,
    then flatten to (B, N, 3).
    """

    if geo_meta is None or not isinstance(geo_meta, dict):
        return None
    if image_grid_thw is None or (not torch.is_tensor(image_grid_thw)):
        return None

    # 优先使用预测的 pointmap，否则使用 GT pointmap
    pm = geo_meta.get("_predicted_pointmap", None)
    if pm is None:
        pm = geo_meta.get("pointmap_ego", geo_meta.get("pointmap_labels", None))
    
    if pm is None:
        return None

    # 如果是预测的 pointmap，已经是正确的格式，不需要 camera_ids 索引
    if geo_meta.get("_predicted_pointmap") is not None:
        if not torch.is_tensor(pm):
            return None
        pm = pm.to(device=device, dtype=dtype)
    else:
        # GT pointmap 可能需要按 camera_ids 索引
        pm = _try_index_by_camera_ids(pm, camera_ids)
        if not torch.is_tensor(pm):
            return None
        pm = pm.to(device=device, dtype=dtype)
    
    # 使用共享的 pointmap 解析逻辑
    return _pointmap_to_per_token_pts(
        pointmap=pm,
        image_grid_thw=image_grid_thw,
        n_tokens=n_tokens,
    )


class DepthFromTokenHead(nn.Module):
    """
    Per-token depth predictor for geometry injection using DPTDepthHead or DepthBinHead.

    It uses DPTDepthHead or DepthBinHead to predict depth map, then extracts per-token depth.
    """

    def __init__(
        self,
        dim: int,
        *,
        depth_head_type: str = "dpt",
        # DPT 相关参数
        patch_size: int = 16,
        merge_size: int = 2,
        output_dim: int = 1,
        activation: str = "exp",
        conf_activation: str = "sigmoid",
        features: int = 256,
        out_channels: list[int] | None = None,
        # DepthBin 相关参数
        num_depth_bins: int = 112,
        depth_min: float = 0.1,
        depth_max: float = 60.0,
        bin_mode: str = "linear",
        # 深度输出分辨率配置
        depth_output_resolution: str = "full",
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.depth_head_type = str(depth_head_type).lower()
        self.depth_output_resolution = str(depth_output_resolution).lower()
        
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        
        if self.depth_head_type == "dpt":
            from .depth.depth_head import DPTDepthHead
            self.depth_head = DPTDepthHead(
                hidden_size=int(dim),
                patch_size=int(patch_size),
                merge_size=int(merge_size),
                output_dim=int(output_dim),
                activation=str(activation),
                conf_activation=str(conf_activation),
                features=int(features),
                out_channels=out_channels,
            )
        elif self.depth_head_type == "bin":
            from .depth.depth_bin_head import DepthBinHead
            self.depth_head = DepthBinHead(
                hidden_size=int(dim),
                num_depth_bins=int(num_depth_bins),
                depth_min=float(depth_min),
                depth_max=float(depth_max),
                bin_mode=str(bin_mode),
                features=int(features),
                out_channels=out_channels,
                patch_size=int(patch_size),
                merge_size=int(merge_size),
            )
        else:
            raise ValueError(
                f"Unknown depth_head_type: {depth_head_type}, "
                f"should be 'dpt' or 'bin'"
            )

    def forward(
        self,
        x: torch.Tensor,
        *,
        geo_meta: Any | None = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | None:
        """
        从 token features 预测深度图并转换为 pointmap。
        
        Args:
            x: (B, N, D) token features
            geo_meta: geometry metadata，包含相机参数和深度范围限制
            image_grid_thw: (T, H, W) grid info
            
        Returns:
            pointmap: (B, H, W, 3) ego 坐标系下的 pointmap，或 None
        """
        if x.dim() != 3:
            return None
        B, N, D = x.shape
        
        # 推断图像尺寸
        if image_grid_thw is None:
            return None
        grid = _infer_merge_params(image_grid_thw=image_grid_thw, n_tokens=int(N))
        if grid is None:
            return None
        t_dim, gh, gw, ms = grid
        meta0 = None
        if isinstance(geo_meta, dict):
            meta0 = geo_meta
        elif isinstance(geo_meta, (list, tuple)) and len(geo_meta) > 0 and isinstance(geo_meta[0], dict):
            meta0 = geo_meta[0]
        patch_size = int(meta0.get("patch_size", 16)) if isinstance(meta0, dict) else 16
        H = gh * patch_size * ms
        W = gw * patch_size * ms
        
        # 检查是否使用 token 分辨率输出（用于训练损失计算）
        # 优先从 geo_meta 读取（运行时覆盖），否则使用初始化时的配置
        if isinstance(meta0, dict) and "depth_output_resolution" in meta0:
            output_resolution = meta0.get("depth_output_resolution", "full")
        else:
            output_resolution = self.depth_output_resolution
        is_token_resolution = (output_resolution == "token")
        
        # 调用深度头获取深度图
        # 如果使用 token 分辨率，深度图将是 (B, gh, gw)
        # 如果使用全分辨率，深度图将是 (B, H, W)
        out = self.depth_head(x, int(H), int(W), output_resolution=output_resolution)
        depth_map = out["depth"] if isinstance(out, dict) else out
        # depth_map: (B, H, W) 或 (B, 1, H, W) 或 (B, gh, gw) 或 (B, 1, gh, gw)
        if depth_map.dim() == 4:
            depth_map = depth_map.squeeze(1)  # (B, H, W) 或 (B, gh, gw)
        
        # 深度范围限制
        if isinstance(meta0, dict):
            dmin = meta0.get("depth_min", None)
            dmax = meta0.get("depth_max", None)
            if dmin is not None or dmax is not None:
                depth_map = depth_map.clamp(
                    min=float(dmin) if dmin is not None else None, 
                    max=float(dmax) if dmax is not None else None
                )
        
        # 解析相机参数（fast path: pre-materialized geo_K/geo_R/geo_t）
        fast = resolve_intrinsics_extrinsics_for_batch(
            geo_meta=geo_meta if isinstance(geo_meta, dict) else None,
            image_grid_thw=image_grid_thw,
            n_tokens=int(N),
            device=x.device,
            dtype=x.dtype,
        )
        if fast is not None:
            K, R, t = fast
        else:
            # 解析相机参数（支持 per-image meta list）
            if isinstance(geo_meta, (list, tuple)):
                if len(geo_meta) != int(B):
                    return None
                meta_list = list(geo_meta)
            else:
                meta_list = [geo_meta for _ in range(int(B))]

            # image_grid_thw may be (B,3) or (1,3) or (3,)
            grid_thw = image_grid_thw
            if torch.is_tensor(grid_thw) and grid_thw.dim() == 1 and grid_thw.numel() == 3:
                grid_thw = grid_thw.view(1, 3)
            if not (torch.is_tensor(grid_thw) and grid_thw.dim() == 2 and grid_thw.shape[-1] == 3):
                return None
            if grid_thw.shape[0] == 1 and int(B) > 1:
                grid_thw = grid_thw.expand(int(B), 3)
            if grid_thw.shape[0] != int(B):
                return None

            Ks, Rs, ts = [], [], []
            for b in range(int(B)):
                mb = meta_list[b]
                params = resolve_intrinsics_extrinsics_for_image(
                    geo_meta=mb,
                    image_grid_thw=grid_thw[b].view(1, 3),
                    n_tokens=int(N),
                    device=x.device,
                    dtype=x.dtype,
                )
                if params is None:
                    return None
                Kb, Rb, tb = params
                Ks.append(Kb.unsqueeze(0))
                Rs.append(Rb.unsqueeze(0))
                ts.append(tb.unsqueeze(0))
            K = torch.cat(Ks, dim=0)
            R = torch.cat(Rs, dim=0)
            t = torch.cat(ts, dim=0)
        
        # 将深度图转换为 pointmap
        # 无论深度图是 token 分辨率还是全分辨率，都需要 patch_size 来转换坐标
        pointmap = depth_map_to_pointmap(
            depth_map=depth_map,
            K=K,
            R_ego_cam=R,
            t_ego_cam=t,
            patch_size=patch_size,
            merge_size=ms,
            is_token_resolution=is_token_resolution,
        )
        return pointmap

class Additive3DPE(nn.Module):
    """
    Additive 3D positional embedding injection:
      x_geo = LN(x + e_p), e_p = MLP(norm(p_ego))
    """

    def __init__(self, dim: int, *, hidden: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = int(dim)
        h = int(hidden) if hidden is not None else max(64, self.dim // 2)
        self.ln = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(3, h),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(h, self.dim),
        )
        # Stable: start with zero injection
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, *, p_ego: torch.Tensor) -> torch.Tensor:
        # x: (B,N,D), p_ego: (B,N,3)
        p = F.normalize(p_ego, dim=-1, eps=1e-6)
        e_p = self.mlp(p)
        return self.ln(x + e_p)

class FiLM3D(nn.Module):
    """
    FiLM modulation injection:
      x_geo = LN((1 + Δγ) ⊙ x + β), where (Δγ, β) = MLP(norm(p_ego))
    """

    def __init__(self, dim: int, *, hidden: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = int(dim)
        h = int(hidden) if hidden is not None else max(64, self.dim // 2)
        self.ln = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(3, h),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(h, 2 * self.dim),
        )
        # Stable: start with identity (Δγ=0, β=0)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, *, p_ego: torch.Tensor) -> torch.Tensor:
        p = F.normalize(p_ego, dim=-1, eps=1e-6)
        gb = self.mlp(p)
        dgamma, beta = gb.split(self.dim, dim=-1)
        return self.ln((1.0 + dgamma) * x + beta)
