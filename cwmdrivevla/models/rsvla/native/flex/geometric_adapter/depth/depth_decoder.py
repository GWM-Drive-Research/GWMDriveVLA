from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .depth_head import DPTDepthHead
from .depth_bin_head import DepthBinHead


class DepthDecoder(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        patch_size: int,
        merge_size: int,
        depth_head_type: str = "dpt",
        # DPT 相关参数
        output_dim: int = 1,
        activation: str = "exp",
        conf_activation: str = "sigmoid",
        # DepthBin 相关参数
        num_depth_bins: int = 112,
        depth_min: float = 0.1,
        depth_max: float = 60.0,
        bin_mode: str = "linear",
        features: int = 256,
        out_channels: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.depth_head_type = str(depth_head_type).lower()
        
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        
        if self.depth_head_type == "dpt":
            self.depth_head = DPTDepthHead(
                hidden_size=int(dim),
                patch_size=int(patch_size),
                merge_size=int(merge_size),
                output_dim=int(output_dim),
                activation=str(activation),
                conf_activation=str(conf_activation),
            )
        elif self.depth_head_type == "bin":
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

    def forward(self, image_tokens: torch.Tensor, *, H: int, W: int) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not torch.is_tensor(image_tokens):
            raise TypeError(f"image_tokens must be a torch.Tensor, got {type(image_tokens).__name__}")
        if image_tokens.dim() != 3:
            raise ValueError(f"image_tokens must be (B,N,D), got {tuple(image_tokens.shape)}")
        if image_tokens.shape[-1] != self.dim:
            raise ValueError(f"token dim mismatch: got {image_tokens.shape[-1]}, expected {self.dim}")
        out = self.depth_head(image_tokens, int(H), int(W))
        depth_pred = out["depth"] if isinstance(out, dict) else out
        depth_conf = out.get("depth_conf") if isinstance(out, dict) else None
        return depth_pred, depth_conf

