from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass(frozen=True)
class GeometryAdapterOutputs:
    image_tokens_geo: torch.Tensor
    pts_ego: Optional[torch.Tensor] = None  # (B, N, 3) per-token 3D points in ego coordinate
    depth_pred: Optional[torch.Tensor] = None
    depth_conf: Optional[torch.Tensor] = None
    aux: Any | None = None

