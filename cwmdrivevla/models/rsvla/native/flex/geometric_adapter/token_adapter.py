from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .geo_inject import (
    Additive3DPE,
    DepthFromTokenHead,
    FiLM3D,
    resolve_intrinsics_extrinsics_for_image,
    resolve_pointmap_ego_tokens,
)


class TokenAdapter(nn.Module):
    """
    TokenAdapter:
    - base token adaptation (residual MLP)
    - optional geometry injection (Additive 3D PE / FiLM) from:
      - GT pointmap (optional)
      - Pred depth + (intrinsics, extrinsics) from geo_meta (recommended)
    """

    def __init__(
        self,
        dim: int,
        *,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        geo_inject_mode: str = "additive_3d_pe",
        geo_point_source: str = "pred",
        geo_dropout: float | None = None,
        # DepthFromTokenHead 相关参数
        depth_head_type: str = "dpt",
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
        depth_output_resolution: str = "token",
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self.dim = int(dim)
        hidden = int(self.dim * float(mlp_ratio))
        self.norm = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.dim),
            nn.Dropout(float(dropout)),
        )
        self.geo_inject_mode = str(geo_inject_mode or "none")
        self.geo_point_source = str(geo_point_source or "pred").lower()

        inj_drop = float(geo_dropout) if geo_dropout is not None else float(dropout)
        # per-token depth -> 3D point -> inject
        self.depth_head_token = DepthFromTokenHead(
            dim,
            depth_head_type=depth_head_type,
            patch_size=patch_size,
            merge_size=merge_size,
            output_dim=output_dim,
            activation=activation,
            conf_activation=conf_activation,
            features=features,
            out_channels=out_channels,
            num_depth_bins=num_depth_bins,
            depth_min=depth_min,
            depth_max=depth_max,
            bin_mode=bin_mode,
            depth_output_resolution=depth_output_resolution
        )
        self.additive_3d_pe = Additive3DPE(self.dim, dropout=inj_drop)
        self.film_3d = FiLM3D(self.dim, dropout=inj_drop)

    def _get_pts_ego(
        self,
        x: torch.Tensor,
        *,
        camera_ids: Optional[torch.Tensor] = None,
        geo_meta: Any | None = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | None:
        """
        抽象函数：获取 ego 坐标系下的 3D 点 (pts_ego)
        
        支持两种方式，都统一为从 pointmap 解析：
        1. 从真值 pointmap 解析出 pts（当 geo_point_source 为 gt_pointmap 时）
        2. 从深度 head 预测深度图，转换为 pointmap，然后解析出 pts（当 geo_point_source 为 pred 时）
        
        Args:
            x: (B, N, D) token features
            camera_ids: camera IDs
            geo_meta: geometry metadata
            image_grid_thw: image grid shape (T, H, W)
            
        Returns:
            pts_ego: (B, N, 3) 或 None（如果无法获取）
        """
        if x.dim() != 3:
            return None
        B, N, _D = x.shape
        
        # 根据配置决定使用哪种方式获取 pointmap
        src = self.geo_point_source
        
        # 准备 geo_meta（如果是方式2，需要将预测的 pointmap 放入）
        if src not in ("gt", "gt_pointmap"):
            # 方式2: 从深度 head 预测深度图，转换为 pointmap
            pointmap = self.depth_head_token(
                x,
                geo_meta=geo_meta,
                image_grid_thw=image_grid_thw,
            )
            if pointmap is None:
                return None

            # Predicted pointmap already matches the batch; we can resolve directly.
            pred_meta = {"_predicted_pointmap": pointmap}
            return resolve_pointmap_ego_tokens(
                geo_meta=pred_meta,
                camera_ids=camera_ids,
                image_grid_thw=image_grid_thw,
                n_tokens=int(N),
                device=x.device,
                dtype=x.dtype,
            )

        # GT pointmap path (best-effort; supports dict meta; list meta falls back to per-sample).
        if isinstance(geo_meta, (list, tuple)):
            if len(geo_meta) != int(B):
                return None
            out = []
            for b in range(int(B)):
                mb = geo_meta[b]
                if not isinstance(mb, dict):
                    return None
                gb = resolve_pointmap_ego_tokens(
                    geo_meta=mb,
                    camera_ids=(camera_ids[b].view(1) if camera_ids is not None else None),
                    image_grid_thw=(image_grid_thw[b].view(1, 3) if (image_grid_thw is not None and torch.is_tensor(image_grid_thw) and image_grid_thw.dim() == 2) else image_grid_thw),
                    n_tokens=int(N),
                    device=x.device,
                    dtype=x.dtype,
                )
                if gb is None:
                    return None
                out.append(gb)
            return torch.cat(out, dim=0)

        return resolve_pointmap_ego_tokens(
            geo_meta=geo_meta,
            camera_ids=camera_ids,
            image_grid_thw=image_grid_thw,
            n_tokens=int(N),
            device=x.device,
            dtype=x.dtype,
        )

    def _apply_geometry_injection(
        self,
        x: torch.Tensor,
        pts_ego: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        """
        应用几何注入（additive_3d_pe 或 film）
        
        Args:
            x: (B, N, D) token features
            pts_ego: (B, N, 3) ego 坐标系下的 3D 点
            mode: 注入模式 ("additive_3d_pe" 或 "film")
            
        Returns:
            x_geo: (B, N, D) 注入几何信息后的特征
        """
        mode = mode.lower()
        if mode in ("additive_3d_pe", "additive", "a"):
            return self.additive_3d_pe(x, p_ego=pts_ego)
        elif mode in ("film", "film_3d", "b"):
            return self.film_3d(x, p_ego=pts_ego)
        else:
            return x

    def forward(
        self,
        image_tokens: torch.Tensor,
        *,
        camera_ids: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        geo_meta: Any | None = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not torch.is_tensor(image_tokens):
            raise TypeError(f"image_tokens must be a torch.Tensor, got {type(image_tokens).__name__}")
        if image_tokens.dim() not in (3, 5):
            raise ValueError(f"image_tokens must be (B,N,D) or (B,C,T,N,D), got {tuple(image_tokens.shape)}")
        if image_tokens.shape[-1] != self.dim:
            raise ValueError(f"token dim mismatch: got {image_tokens.shape[-1]}, expected {self.dim}")

        # ---- base adapter block (shared trunk) ----
        x = image_tokens + self.mlp(self.norm(image_tokens))

        # ---- geometry injection (best-effort; fallback to x on missing meta) ----
        mode = self.geo_inject_mode
        if isinstance(geo_meta, dict) and geo_meta.get("geo_inject_mode") is not None:
            mode = str(geo_meta.get("geo_inject_mode"))
        mode = (mode or "none").lower()
        if mode in ("none", "off", "disabled"):
            return x, None

        # ---- 获取 pts_ego（抽象函数） ----
        pts_ego = self._get_pts_ego(
            x,
            camera_ids=camera_ids,
            geo_meta=geo_meta,
            image_grid_thw=image_grid_thw,
        )
        
        # ---- 应用几何注入（共享逻辑） ----
        if pts_ego is None:
            return x, None
        return self._apply_geometry_injection(x, pts_ego, mode), pts_ego
