from __future__ import annotations

import torch
import torch.nn as nn


class CameraEmbedding(nn.Module):
    def __init__(
        self,
        num_cameras: int,
        dim: int,
        *,
        padding_idx: int | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if num_cameras <= 0:
            raise ValueError(f"num_cameras must be > 0, got {num_cameras}")
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self.embedding = nn.Embedding(int(num_cameras), int(dim), padding_idx=padding_idx)
        nn.init.normal_(self.embedding.weight, std=float(init_std))
        if padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[padding_idx].zero_()

    def forward(self, camera_ids: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(camera_ids):
            raise TypeError(f"camera_ids must be a torch.Tensor, got {type(camera_ids).__name__}")
        if camera_ids.dtype not in (torch.int32, torch.int64):
            camera_ids = camera_ids.long()
        return self.embedding(camera_ids)

