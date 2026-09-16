from __future__ import annotations

import torch
import torch.nn as nn


class IdentityConnector(nn.Module):
    def forward(self, scene_tokens: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(scene_tokens):
            raise TypeError(f"scene_tokens must be a torch.Tensor, got {type(scene_tokens).__name__}")
        return scene_tokens


class TokenProjector(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, *, use_layernorm: bool = True) -> None:
        super().__init__()
        if dim_in <= 0 or dim_out <= 0:
            raise ValueError(f"dim_in/dim_out must be > 0, got {dim_in}/{dim_out}")
        self.dim_in = int(dim_in)
        self.dim_out = int(dim_out)
        self.norm = nn.LayerNorm(self.dim_in) if use_layernorm else nn.Identity()
        self.proj = nn.Linear(self.dim_in, self.dim_out, bias=True)

    def forward(self, scene_tokens: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(scene_tokens):
            raise TypeError(f"scene_tokens must be a torch.Tensor, got {type(scene_tokens).__name__}")
        if scene_tokens.dim() != 3:
            raise ValueError(f"scene_tokens must be (B,K,D), got {tuple(scene_tokens.shape)}")
        if scene_tokens.shape[-1] != self.dim_in:
            raise ValueError(f"token dim mismatch: got {scene_tokens.shape[-1]}, expected {self.dim_in}")
        return self.proj(self.norm(scene_tokens))

