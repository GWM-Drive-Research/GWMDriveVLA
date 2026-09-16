from __future__ import annotations

import torch


def add_cam_time_embeddings(
    image_tokens: torch.Tensor,
    *,
    cam_emb: torch.Tensor | None = None,
    time_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    if not torch.is_tensor(image_tokens):
        raise TypeError(f"image_tokens must be a torch.Tensor, got {type(image_tokens).__name__}")
    x = image_tokens
    if cam_emb is not None:
        x = x + cam_emb
    if time_emb is not None:
        x = x + time_emb
    return x

