from __future__ import annotations

import math
import torch
import torch.nn as nn


def timestep_embedding(
    timesteps: torch.Tensor,
    dim: int,
    *,
    max_period: float = 10000.0,
) -> torch.Tensor:
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    if not torch.is_tensor(timesteps):
        raise TypeError(f"timesteps must be a torch.Tensor, got {type(timesteps).__name__}")
    t = timesteps.float()

    half = dim // 2
    if half == 0:
        return t.unsqueeze(-1)

    freqs = torch.exp(
        -math.log(float(max_period)) * torch.arange(0, half, device=t.device, dtype=torch.float32) / float(half)
    )
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
    return emb


class TimestepEmbedder(nn.Module):
    def __init__(
        self,
        dim_out: int,
        *,
        dim_freq: int | None = None,
        hidden_mult: int = 4,
        act: str = "silu",
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim_out <= 0:
            raise ValueError(f"dim_out must be > 0, got {dim_out}")
        self.dim_out = int(dim_out)
        self.dim_freq = int(dim_freq) if dim_freq is not None else self.dim_out
        self.max_period = float(max_period)

        hidden = int(self.dim_out * int(hidden_mult))
        if act == "silu":
            activation: nn.Module = nn.SiLU()
        elif act == "gelu":
            activation = nn.GELU()
        else:
            raise ValueError(f"Unsupported act={act}, expected 'silu' or 'gelu'")

        self.mlp = nn.Sequential(
            nn.Linear(self.dim_freq, hidden),
            activation,
            nn.Linear(hidden, self.dim_out),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        emb = timestep_embedding(timesteps, self.dim_freq, max_period=self.max_period)
        p = next(self.mlp.parameters(), None)
        if p is not None:
            emb = emb.to(device=p.device, dtype=p.dtype)
        return self.mlp(emb)

