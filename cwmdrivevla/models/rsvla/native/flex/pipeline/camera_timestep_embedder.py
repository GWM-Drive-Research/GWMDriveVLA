from __future__ import annotations

from typing import Any

import torch

from ..encoding import CameraEmbedding, TimestepEmbedder


def infer_camera_timestep_ids(
    embeds_list: list[torch.Tensor],
    mv_camera_ids: torch.Tensor | None,
    mv_timesteps: torch.Tensor | None,
    mv_assume_ordered: bool,
    mv_num_cameras: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not mv_assume_ordered or (mv_camera_ids is not None and mv_timesteps is not None):
        return mv_camera_ids, mv_timesteps
    
    if len(embeds_list) == 0:
        return mv_camera_ids, mv_timesteps
    
    n_images = len(embeds_list)
    C = int(mv_num_cameras)
    
    if mv_camera_ids is None:
        mv_camera_ids = torch.arange(n_images, device=device) % C
    if mv_timesteps is None:
        mv_timesteps = torch.arange(n_images, device=device) // C
    
    return mv_camera_ids, mv_timesteps


def add_camera_timestep_embeddings(
    embeds_list: list[torch.Tensor],
    mv_camera_ids: torch.Tensor | None,
    mv_timesteps: torch.Tensor | None,
    camera_embedding: CameraEmbedding | None,
    timestep_embedder: TimestepEmbedder | None,
    device: torch.device,
) -> list[torch.Tensor]:
    if (camera_embedding is None and timestep_embedder is None) or \
       (mv_camera_ids is None and mv_timesteps is None):
        return embeds_list
    
    out = []
    for i, t in enumerate(embeds_list):
        if not torch.is_tensor(t):
            out.append(t)
            continue
        
        e = 0.0
        if camera_embedding is not None and mv_camera_ids is not None:
            e = e + camera_embedding(mv_camera_ids[i].to(device=device).long())
        if timestep_embedder is not None and mv_timesteps is not None:
            e = e + timestep_embedder(mv_timesteps[i].to(device=device))
        
        out.append(t + e.to(dtype=t.dtype) if torch.is_tensor(e) else t)
    
    return out
