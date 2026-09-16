from __future__ import annotations

from typing import Any

import torch

from ..utils import normalize_image_embeds


def process_image_embeddings(
    image_embeds: Any,
    image_grid_thw: torch.Tensor,
    merge_size: int,
) -> list[torch.Tensor]:
    if not torch.is_tensor(image_grid_thw) or image_grid_thw.dim() != 2 or image_grid_thw.shape[1] != 3:
        raise ValueError(
            f"image_grid_thw must be (num_images,3), "
            f"got {None if image_grid_thw is None else tuple(image_grid_thw.shape)}"
        )

    merge_len = int(merge_size) ** 2
    per_image_lens = (image_grid_thw.prod(-1) // merge_len).to(dtype=torch.long)
    embeds_list = normalize_image_embeds(image_embeds, per_image_lens.tolist())
    
    return embeds_list
