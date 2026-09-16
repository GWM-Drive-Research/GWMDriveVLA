"""Preallocation checks for the supported native FF dataclass surface."""
from dataclasses import fields
import math
import json


def validate_backbone_assets(backbone):
    if not ((backbone/"tokenizer.json").is_file() or
            ((backbone/"vocab.json").is_file() and (backbone/"merges.txt").is_file())):
        raise ValueError("BACKBONE_PATH requires complete tokenizer vocabulary assets")
    tokenizer = json.loads((backbone/"tokenizer_config.json").read_text(encoding="utf-8"))
    if not tokenizer.get("chat_template") and not any((backbone/name).is_file() for name in ("chat_template.jinja","chat_template.json")):
        raise ValueError("BACKBONE_PATH requires the native inference chat template")
    for name in ("model.safetensors.index.json","pytorch_model.bin.index.json"):
        if not (backbone/name).is_file():
            continue
        mapping = json.loads((backbone/name).read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(mapping,dict) or not mapping:
            raise ValueError("Backbone shard index requires a nonempty weight_map")
        for filename in set(mapping.values()):
            path = (backbone/filename).resolve()
            if not path.is_relative_to(backbone.resolve()) or not path.is_file():
                raise ValueError(f"Backbone shard is absent or outside asset root: {filename}")


def validate_scalars(block, name):
    for field in fields(block):
        value, default = getattr(block,field.name),field.default
        key = f"{name}.{field.name}"
        if isinstance(default,bool) and type(value) is not bool:
            raise ValueError(f"{key} must be boolean")
        if type(default) is int and type(value) is not int:
            raise ValueError(f"{key} must be an integer")
        if type(default) in (int,float):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if "dropout" in field.name and not 0 <= value < 1:
            raise ValueError(f"{key} must be in [0,1)")


def validate_image(image):
    """Validate optional fields explicitly; their None defaults imply no type."""
    from .image_load_resize import normalize_image_load_scale
    validate_scalars(image, "image")
    for name, minimum in (("image_resolution", 1), ("image_min_pixels", 0),
                          ("image_load_max_long_edge", 1)):
        value = getattr(image, name)
        if value is None and name != "image_resolution":
            continue
        # The source min-pixel normalizer accepts integer strings. Preserve
        # that input without accepting float truncation or bool-as-int.
        if name == "image_min_pixels" and isinstance(value, str):
            try:
                value = int(value)
            except ValueError as exc:
                raise ValueError(f"image.{name} must be an integer >= {minimum}") from exc
        if type(value) is not int or value < minimum:
            raise ValueError(f"image.{name} must be an integer >= {minimum}")
    value = image.image_load_scale
    values = value if isinstance(value, (list, tuple)) else [value]
    if any(isinstance(item, bool) for item in values):
        raise ValueError("image.image_load_scale must contain finite positive scales, not booleans")
    try:
        normalized = normalize_image_load_scale(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("image.image_load_scale must contain finite positive scales") from exc
    scales = normalized if isinstance(normalized, (list, tuple)) else [normalized]
    if normalized is not None and any(not math.isfinite(item) or item <= 0 for item in scales):
        raise ValueError("image.image_load_scale must contain finite positive scales")


def validate_native(native, auxiliary, backbone_document):
    for name in ("qwen","mv","scene","query_head","ld_head"):
        validate_scalars(getattr(native,name),name)
    validate_scalars(auxiliary,"auxiliary")
    hidden = backbone_document.get("hidden_size") or backbone_document.get("text_config",{}).get("hidden_size")
    if type(hidden) is not int or hidden < 1:
        raise ValueError("Backbone config.json requires a positive hidden_size")
    scene, query, ld = native.scene,native.query_head,native.ld_head
    positive = {
        "mv":("mv_num_cameras",),
        "scene":("mv_num_scene_tokens","mv_flex_depth","mv_flex_num_heads","mv_flex_mlp_ratio",
                 "mv_flex_turing_tla_per_block","prope_rope_max_period","prope_num_timesteps"),
        "query_head":("num_queries","chunk_size","action_dim","decoder_num_layers","decoder_num_heads",
                      "decoder_ffn_dim","navi_goal_num_categories","tl_num_queries","tl_num_classes",
                      "tl_vis_cross_attn_layers","tl_vis_cross_attn_heads"),
        "ld_head":("decoder_num_heads","decoder_ffn_dim"),
    }
    for name,keys in positive.items():
        for key in keys:
            if getattr(getattr(native,name),key) <= 0:
                raise ValueError(f"{name}.{key} must be positive")
    for name,block in (("query_head",query),("ld_head",ld)):
        if block.decoder_hidden_size < 0:
            raise ValueError(f"{name}.decoder_hidden_size must be nonnegative")
        if (block.decoder_hidden_size or hidden) % block.decoder_num_heads:
            raise ValueError(f"{name}.decoder_num_heads must divide decoder_hidden_size")
        for field in fields(block):
            if "weight" in field.name and type(getattr(block,field.name)) in (int,float) and getattr(block,field.name) < 0:
                raise ValueError(f"{name}.{field.name} must be nonnegative")
    if hidden % scene.mv_flex_num_heads:
        raise ValueError("scene.mv_flex_num_heads must divide backbone hidden_size")
    if scene.mv_flex_attn_backend not in {"softmax","prope","turing"}:
        raise ValueError("scene.mv_flex_attn_backend must be softmax, prope or turing")
    if not 0 <= scene.prope_proj_frac <= 1:
        raise ValueError("scene.prope_proj_frac must be in [0,1]")
    if scene.prope_fisheye_type not in {"original","unfold"}:
        raise ValueError("scene.prope_fisheye_type must be original or unfold")
    if query.point_loss_type not in {"mse","smooth_l1"}:
        raise ValueError("query_head.point_loss_type must be mse or smooth_l1")
    if query.log_sigma_min > query.log_sigma_max:
        raise ValueError("query_head.log_sigma_min exceeds log_sigma_max")
    if query.navi_dist_min >= query.navi_dist_max:
        raise ValueError("query_head.navi_dist_max must exceed navi_dist_min")
    if query.centerline_gate_m < 0 or query.smooth_l1_beta < 0:
        raise ValueError("query_head.centerline_gate_m/smooth_l1_beta must be nonnegative")
    if not isinstance(query.mlp_hidden_dims,(tuple,list)) or any(type(v) is not int or v <= 0 for v in query.mlp_hidden_dims):
        raise ValueError("query_head.mlp_hidden_dims must contain positive integer widths")
    if ld.num_queries != 64:
        raise ValueError("ld_head.num_queries must equal the native 64-query suffix contract")
    if ld.num_stages not in {3,6}:
        raise ValueError("ld_head.num_stages must be 3 or 6")
    if query.tl_vis_cross_attn:
        if not query.if_parra_tl:
            raise ValueError("tl_vis_cross_attn requires if_parra_tl")
        if hidden % query.tl_vis_cross_attn_heads:
            raise ValueError("tl_vis_cross_attn_heads must divide backbone hidden_size")
        if not query.tl_vis_camera_ids or any(type(v) is not int or not 0 <= v < native.mv.mv_num_cameras for v in query.tl_vis_camera_ids):
            raise ValueError("tl_vis_camera_ids must index configured cameras")
    if query.tl_vis_timestep < -1 or query.tl_vis_kv_dim < 0:
        raise ValueError("tl_vis_timestep/tl_vis_kv_dim is outside the supported range")
