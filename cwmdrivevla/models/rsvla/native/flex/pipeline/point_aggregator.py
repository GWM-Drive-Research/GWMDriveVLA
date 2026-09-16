from __future__ import annotations

from typing import Any

import torch


def aggregate_pts_ego(
    pts_list: list[torch.Tensor],
    input_ids: torch.Tensor | None,
    n_images: int,
) -> torch.Tensor | None:
    if not pts_list or len(pts_list) == 0:
        return None
    
    if input_ids is None:
        return torch.stack(pts_list, dim=0) if pts_list else None
    
    B = int(input_ids.shape[0])
    
    if n_images % B == 0:
        per = n_images // B
        pts_batch = []
        for b in range(B):
            s0, s1 = b * per, (b + 1) * per
            sample_pts = torch.cat([pts_list[i] for i in range(s0, s1)], dim=0)  # (sum_N, 3)
            pts_batch.append(sample_pts.unsqueeze(0))  # (1, sum_N, 3)
        return torch.cat(pts_batch, dim=0) if pts_batch else None
    elif n_images == B:
        return torch.stack(pts_list, dim=0)  # (B, N, 3)
    else:
        return None
