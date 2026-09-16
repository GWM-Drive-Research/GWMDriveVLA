from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..configs import SeqMVModelConfig
from .encoding import CameraEmbedding, TimestepEmbedder
from .geometric_adapter import DepthDecoder, GeometryAdapter, TokenAdapter
from .scene_encoder import FlexSceneEncoder
from .connector import IdentityConnector
from .pipeline import QwenFlexPipeline


@dataclass(frozen=True)
class FlexStack:
    """
    Built flex stack for SeqMVModel.
    """

    camera_embedding: CameraEmbedding | None
    timestep_embedder: TimestepEmbedder | None
    geometry_adapter: GeometryAdapter | None
    scene_encoder: FlexSceneEncoder | None
    pipeline: QwenFlexPipeline
    use_geometric_adapter: bool


def build_flex_stack(
    *,
    qwen: torch.nn.Module,
    processor: Any,
    cfg: SeqMVModelConfig,
) -> FlexStack:
    """
    Build all flex submodules and the QwenFlexPipeline.

    This function intentionally owns the construction details so `model.py` stays small.
    """
    qwen_device = next(qwen.parameters()).device
    qwen_dtype = next(qwen.parameters()).dtype

    merge_size = int(qwen.config.vision_config.spatial_merge_size)
    patch_size = int(qwen.config.vision_config.patch_size)
    hidden_size = int(getattr(qwen.config, "hidden_size", None) or qwen.config.text_config.hidden_size)

    # cam/time embeddings (optional)
    camera_embedding = None
    timestep_embedder = None
    if cfg.mv.use_mv_cam_time_embedding:
        camera_embedding = CameraEmbedding(num_cameras=int(cfg.mv.mv_num_cameras), dim=hidden_size).to(
            device=qwen_device, dtype=qwen_dtype
        )
        timestep_embedder = TimestepEmbedder(dim_out=hidden_size).to(device=qwen_device, dtype=qwen_dtype)

    # geometry adapter + depth decoder (optional)
    geometry_adapter = None
    use_geometric_adapter = bool(cfg.depth.use_geometric_adapter)
    if use_geometric_adapter:
        depth_head_type = str(getattr(cfg.depth, "depth_head_type", "dpt"))
        depth_head_kwargs = {
            "depth_head_type": depth_head_type,
            "patch_size": int(patch_size),
            "merge_size": int(merge_size),
        }
        
        if depth_head_type == "dpt":
            depth_head_kwargs.update({
                "output_dim": int(cfg.depth.depth_output_dim),
                "activation": str(cfg.depth.depth_activation),
                "conf_activation": str(cfg.depth.depth_conf_activation),
                "features": int(getattr(cfg.depth, "depth_features", 256)),
                "out_channels": getattr(cfg.depth, "depth_out_channels", None),
            })
        elif depth_head_type == "bin":
            depth_head_kwargs.update({
                "num_depth_bins": int(getattr(cfg.depth, "num_depth_bins", 112)),
                "depth_min": float(getattr(cfg.depth, "depth_min", 0.1)),
                "depth_max": float(getattr(cfg.depth, "depth_max", 60.0)),
                "bin_mode": str(getattr(cfg.depth, "bin_mode", "linear")),
                "features": int(getattr(cfg.depth, "depth_features", 256)),
                "out_channels": getattr(cfg.depth, "depth_out_channels", None),
            })
        
        # # 添加 depth_output_resolution 配置（从 depth 配置读取）
        # depth_head_kwargs["depth_output_resolution"] = str(
        #     getattr(cfg.depth, "depth_output_resolution", "full")
        # )
        
        token_adapter = TokenAdapter(
            hidden_size,
            mlp_ratio=float(cfg.depth.geo_mlp_ratio),
            dropout=float(cfg.depth.geo_dropout),
            geo_inject_mode=str(getattr(cfg.depth, "geo_inject_mode", "additive_3d_pe")),
            geo_point_source=str(getattr(cfg.depth, "geo_point_source", "pred")),
            depth_output_resolution=getattr(cfg.depth, "depth_output_resolution", "full"),
            **depth_head_kwargs,
        ).to(
            device=qwen_device, dtype=qwen_dtype
        )
        
        # DepthDecoder 使用相同的配置
        depth_decoder_kwargs = {
            "dim": hidden_size,
            **depth_head_kwargs,
        }
        depth_decoder = DepthDecoder(**depth_decoder_kwargs).to(
            device=qwen_device, dtype=qwen_dtype
        )
        geometry_adapter = GeometryAdapter(token_adapter=token_adapter, depth_decoder=depth_decoder).to(
            device=qwen_device, dtype=qwen_dtype
        )

    # scene encoder (optional)
    scene_encoder = None
    if cfg.scene.use_mv_scene_encoder:
        scene_encoder = FlexSceneEncoder(
            dim=hidden_size,
            num_scene_tokens=int(cfg.scene.mv_num_scene_tokens),
            depth=int(cfg.scene.mv_flex_depth),
            num_heads=int(cfg.scene.mv_flex_num_heads),
            mlp_ratio=float(cfg.scene.mv_flex_mlp_ratio),
            dropout=float(cfg.scene.mv_flex_dropout),
            attn_dropout=float(cfg.scene.mv_flex_attn_dropout),
            norm_first=bool(cfg.scene.mv_flex_norm_first),
            use_prope=bool(getattr(cfg.scene, "use_prope", False)),
            prope_proj_frac=float(getattr(cfg.scene, "prope_proj_frac", 0.5)),
            prope_rope_max_period=float(getattr(cfg.scene, "prope_rope_max_period", 10000.0)),
            attn_backend=str(getattr(cfg.scene, "mv_flex_attn_backend", "softmax")),
            turing_tla_per_block=int(
                getattr(cfg.scene, "mv_flex_turing_tla_per_block", 3)
            ),
            tla_use_output_gate=bool(
                getattr(cfg.scene, "mv_flex_tla_use_output_gate", True)
            ),
        ).to(device=qwen_device, dtype=qwen_dtype)

    pipeline = QwenFlexPipeline(
        processor=processor,
        patch_size=int(patch_size),
        merge_size=int(merge_size),
        mv_num_cameras=int(cfg.mv.mv_num_cameras),
        mv_assume_ordered=bool(cfg.mv.mv_assume_ordered),
        camera_embedding=camera_embedding,
        timestep_embedder=timestep_embedder,
        geometry_adapter=geometry_adapter,
        scene_encoder=scene_encoder,
        connector=IdentityConnector(),
        scene_tokens_per_sample=int(cfg.scene.mv_num_scene_tokens) if cfg.scene.use_mv_scene_encoder else 0,
        scene_inject_mode=str(cfg.scene.mv_scene_inject_mode),
    )

    return FlexStack(
        camera_embedding=camera_embedding,
        timestep_embedder=timestep_embedder,
        geometry_adapter=geometry_adapter,
        scene_encoder=scene_encoder,
        pipeline=pipeline,
        use_geometric_adapter=use_geometric_adapter,
    )

