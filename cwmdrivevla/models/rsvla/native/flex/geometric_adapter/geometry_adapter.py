from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .types import GeometryAdapterOutputs
from .token_adapter import TokenAdapter
from .depth.depth_decoder import DepthDecoder


class GeometryAdapter(nn.Module):
    def __init__(
        self,
        *,
        token_adapter: TokenAdapter,
        depth_decoder: DepthDecoder | None = None,
    ) -> None:
        """
        Args:
            token_adapter: Token adapter for geometry injection
            depth_decoder: Depth decoder (DPT/DepthBin) - kept for backward compatibility, not used in forward
        """
        super().__init__()
        self.token_adapter = token_adapter

    def forward(
        self,
        image_tokens: torch.Tensor,
        *,
        camera_ids: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        geo_meta: Any | None = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> GeometryAdapterOutputs:
        # 获取带有几何信息的 token features,获取每个 token 的 3D 点 (B, N, 3)
        x_geo,pts_ego = self.token_adapter(
            image_tokens,
            camera_ids=camera_ids,
            timesteps=timesteps,
            geo_meta=geo_meta,
            image_grid_thw=image_grid_thw,
        )
        
        return GeometryAdapterOutputs(
            image_tokens_geo=x_geo,
            pts_ego=pts_ego,
        )

