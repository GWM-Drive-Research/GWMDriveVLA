from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn


def _get_vision_shape_logger() -> logging.Logger:
    lg = logging.getLogger("vision_shape")
    if not lg.handlers and os.environ.get("VISION_SHAPE_LOG"):
        path = os.environ["VISION_SHAPE_LOG"]
        fh = logging.FileHandler(path, mode="a")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
        lg.addHandler(fh)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    return lg


logger = _get_vision_shape_logger()
_LOGGED_PIPELINE = False

from ..encoding import CameraEmbedding, TimestepEmbedder
from ..scene_encoder import FlexSceneEncoder
from ..connector import IdentityConnector
from ..geometric_adapter import GeometryAdapter
from ..utils import infer_image_token_id

from .image_embedding_processor import process_image_embeddings
from .camera_timestep_embedder import (
    infer_camera_timestep_ids,
    add_camera_timestep_embeddings,
)
from .geometry_processor import process_geometry_adapter
from .scene_encoder_processor import process_scene_encoder
from .point_aggregator import aggregate_pts_ego


@dataclass(frozen=True)
class QwenFlexPipelineOutputs:
    image_embeds: tuple[torch.Tensor, ...]
    scene_tokens: Optional[torch.Tensor] = None
    llm_prefix_tokens: Optional[torch.Tensor] = None
    pts_ego_pred: Optional[torch.Tensor] = None  # (B, N, 3) per-token predicted 3D points in ego coordinate
    pts_ego_labels: Optional[torch.Tensor] = None  # (B, N, 3) per-token GT 3D points in ego coordinate
    aux: Any | None = None


class QwenFlexPipeline(nn.Module):
    def __init__(
        self,
        *,
        processor: Any | None,
        patch_size: int,
        merge_size: int,
        mv_num_cameras: int,
        mv_assume_ordered: bool,
        camera_embedding: CameraEmbedding | None = None,
        timestep_embedder: TimestepEmbedder | None = None,
        geometry_adapter: GeometryAdapter | None = None,
        scene_encoder: FlexSceneEncoder | None = None,
        connector: Any | None = None,
        scene_tokens_per_sample: int = 0,
        scene_inject_mode: str = "scene_only",
    ) -> None:
        super().__init__()
        self.processor = processor
        self.image_token_id = infer_image_token_id(processor)

        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.mv_num_cameras = int(mv_num_cameras)
        self.mv_assume_ordered = bool(mv_assume_ordered)

        self.camera_embedding = camera_embedding
        self.timestep_embedder = timestep_embedder
        self.geometry_adapter = geometry_adapter
        self.scene_encoder = scene_encoder
        self.connector = connector or IdentityConnector()

        self.scene_tokens_per_sample = int(scene_tokens_per_sample or 0)
        self.scene_inject_mode = str(scene_inject_mode or "scene_only")
        if self.scene_inject_mode != "scene_only":
            raise ValueError(f"Only scene_only is supported, got {self.scene_inject_mode!r}")

    def apply(
        self,
        *,
        image_embeds: Any,
        image_grid_thw: torch.Tensor,
        input_ids: torch.Tensor | None,
        mv_camera_ids: torch.Tensor | None,
        mv_timesteps: torch.Tensor | None,
        geo_meta: Any | None = None,
        device: torch.device,
        return_prefix: bool,
        prope_inputs: dict[str, torch.Tensor] | None = None,
    ) -> QwenFlexPipelineOutputs:
        global _LOGGED_PIPELINE
        do_log = not _LOGGED_PIPELINE
        if do_log:
            _LOGGED_PIPELINE = True

        # 1. 处理图像嵌入：归一化并准备嵌入列表
        embeds_list = process_image_embeddings(
            image_embeds=image_embeds,
            image_grid_thw=image_grid_thw,
            merge_size=self.merge_size,
        )

        if do_log:
            _log_embeds_list("Stage1 process_image_embeddings", embeds_list, image_grid_thw)

        # 2. 推断相机和时间ID
        mv_camera_ids, mv_timesteps = infer_camera_timestep_ids(
            embeds_list=embeds_list,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            mv_assume_ordered=self.mv_assume_ordered,
            mv_num_cameras=self.mv_num_cameras,
            device=device,
        )

        # 3. 添加相机和时间嵌入
        embeds_list = add_camera_timestep_embeddings(
            embeds_list=embeds_list,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            camera_embedding=self.camera_embedding,
            timestep_embedder=self.timestep_embedder,
            device=device,
        )

        if do_log:
            _log_embeds_list("Stage3 add_camera_timestep_embeddings", embeds_list)

        # 4. 处理几何适配器
        pts_ego_list = []
        pts_ego_labels_list = []
        tokens_geo_list = embeds_list
        
        if self.geometry_adapter is not None:
            tokens_geo_list, pts_ego_list, pts_ego_labels_list = process_geometry_adapter(
                embeds_list=embeds_list,
                geometry_adapter=self.geometry_adapter,
                image_grid_thw=image_grid_thw,
                mv_camera_ids=mv_camera_ids,
                mv_timesteps=mv_timesteps,
                geo_meta=geo_meta,
                input_ids=input_ids,
                merge_size=self.merge_size,
                device=device,
            )
            if do_log:
                _log_embeds_list("Stage4 process_geometry_adapter", tokens_geo_list)

        # 5. 处理场景编码器
        scene_tokens = None
        llm_prefix = None
        if self.scene_encoder is not None and self.scene_tokens_per_sample > 0:
            scene_tokens, llm_prefix, tokens_geo_list = process_scene_encoder(
                tokens_geo_list=tokens_geo_list,
                scene_encoder=self.scene_encoder,
                connector=self.connector,
                input_ids=input_ids,
                scene_tokens_per_sample=self.scene_tokens_per_sample,
                return_prefix=return_prefix,
                prope_inputs=prope_inputs,
                image_grid_thw=image_grid_thw,
                patch_size=self.patch_size,
                merge_size=self.merge_size,
            )
            if do_log:
                _log_embeds_list("Stage5 scene_encoder output (per-sample scene tokens)", tokens_geo_list)
                if scene_tokens is not None:
                    logger.info(
                        f"[VisionShape] Stage5 scene_tokens (aggregated): "
                        f"{tuple(scene_tokens.shape)}, dtype={scene_tokens.dtype}"
                    )

        # 6. 聚合3D点
        n_images = len(embeds_list)
        pts_ego_pred = aggregate_pts_ego(pts_ego_list, input_ids, n_images)
        pts_ego_labels = aggregate_pts_ego(pts_ego_labels_list, input_ids, n_images)

        if do_log:
            _log_final_output(tokens_geo_list, scene_tokens)

        return QwenFlexPipelineOutputs(
            image_embeds=tuple(tokens_geo_list),
            scene_tokens=scene_tokens,
            llm_prefix_tokens=llm_prefix,
            pts_ego_pred=pts_ego_pred,
            pts_ego_labels=pts_ego_labels,
            aux=None,
        )


def _log_embeds_list(
    stage: str,
    embeds_list: list[torch.Tensor],
    grid_thw: torch.Tensor | None = None,
) -> None:
    parts = [f"[VisionShape] === {stage} ==="]
    parts.append(f"  num_images: {len(embeds_list)}")
    total_tokens = 0
    for i, t in enumerate(embeds_list):
        parts.append(f"  image[{i}]: {tuple(t.shape)}  (tokens={t.shape[0]}, dim={t.shape[1]})")
        total_tokens += t.shape[0]
    parts.append(f"  total_vision_tokens: {total_tokens}")
    if grid_thw is not None and torch.is_tensor(grid_thw):
        parts.append(f"  image_grid_thw: {tuple(grid_thw.shape)}")
        for i in range(grid_thw.shape[0]):
            t, h, w = grid_thw[i].tolist()
            parts.append(f"    grid[{i}]: T={int(t)}, H={int(h)}, W={int(w)} => T*H*W={int(t*h*w)}")
    logger.info("\n".join(parts))


def _log_final_output(
    tokens_geo_list: list[torch.Tensor],
    scene_tokens: torch.Tensor | None,
) -> None:
    parts = ["[VisionShape] === Final pipeline output ==="]
    parts.append(f"  image_embeds tuple length: {len(tokens_geo_list)}")
    for i, t in enumerate(tokens_geo_list):
        parts.append(f"    [{i}]: {tuple(t.shape)}")
    if scene_tokens is not None:
        parts.append(f"  scene_tokens: {tuple(scene_tokens.shape)}")
    else:
        parts.append("  scene_tokens: None")
    logger.info("\n".join(parts))
