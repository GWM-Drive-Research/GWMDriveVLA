"""Strict FF-family configuration compilation before any model allocation."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
from typing import Any

from cwmdrivevla.utils.config import model_config, to_plain_mapping
from .native.configs import (QwenLoadConfig, MVConfig, SceneConfig, DepthConfig,
    ActionExpertConfig, CascadeExpertConfig, QueryHeadConfig, LDHeadConfig, SeqMVModelConfig)
from .rendering import HistoryOptions, HISTORY_SELECTION


@dataclass(frozen=True)
class ImageOptions:
    image_resolution: int = 512 * 512
    image_min_pixels: int | None = None
    image_load_scale: Any = None
    image_load_max_long_edge: int | None = None
    image_load_smart_align: bool = False
    image_load_resample: str = "bilinear"


@dataclass(frozen=True)
class AuxiliaryOptions:
    enable_alpamayo_future_traj_tokens: bool = False
    alpamayo_add_special_tokens: bool = True
    alpamayo_keep_traj_embeddings_trainable_when_frozen: bool = True
    freeze_vision_tower: bool = False
    freeze_multi_modal_projector: bool = False
    freeze_language_model: bool = False
    finetuning_type: str = "full"
    gradient_checkpointing: bool = False


@dataclass(frozen=True)
class RSVLAConfig:
    native: SeqMVModelConfig
    history: dict
    image: ImageOptions
    auxiliary: AuxiliaryOptions
    backbone_path: Path
    checkpoint: Path | None
    action_path: Path
    action_document: dict
    fingerprint: str
    action_fingerprint: str


def _lower(value):
    if isinstance(value, dict):
        if len({str(k).lower() for k in value}) != len(value):
            raise ValueError("RSVLA configuration has a duplicate case-normalized key collision")
        return {str(k).lower(): _lower(v) for k,v in value.items()}
    if isinstance(value, list):
        return [_lower(v) for v in value]
    return value


def _asset(root, value, name, *, directory=False):
    if not isinstance(value, str) or not value:
        raise ValueError(f"RSVLA requires explicit {name}")
    path = Path(value).expanduser()
    path = path if path.is_absolute() else root / path
    path = path.resolve()
    if not (path.is_dir() if directory else path.exists()):
        raise ValueError(f"RSVLA {name} does not exist: {path}")
    return path


def compile_config(config, *, device=None):
    _lower(to_plain_mapping(config))  # Check collisions before shared normalization.
    cfg = model_config(config)
    unknown = set(cfg)-{"NAME","ASSET_ROOT","BACKBONE_PATH","CHECKPOINT","ACTION_SPACE_CONFIG","CONFIG"}
    if unknown:
        raise ValueError(f"Unsupported RSVLA model options: {sorted(unknown)}")
    root = _asset(Path.cwd(), cfg.get("ASSET_ROOT"), "ASSET_ROOT", directory=True)
    backbone = _asset(root, cfg.get("BACKBONE_PATH"), "BACKBONE_PATH", directory=True)
    action_path = _asset(root, cfg.get("ACTION_SPACE_CONFIG"), "ACTION_SPACE_CONFIG")
    checkpoint = _asset(root, cfg["CHECKPOINT"], "CHECKPOINT") if cfg.get("CHECKPOINT") else None
    document = json.loads(action_path.read_text(encoding="utf-8"))
    from .action_space import validate_action_space_config, action_space_fingerprint
    action = validate_action_space_config(document.get("action_space_cfg"))
    raw = _lower(cfg.get("CONFIG", {}))
    allowed = {"qwen", "mv", "scene", "depth", "action", "cascade", "query_head", "ld_head", "history", "image", "auxiliary"}
    if not isinstance(raw, dict):
        raise ValueError("RSVLA CONFIG must be a mapping")
    if set(raw) - allowed:
        raise ValueError(f"Unsupported RSVLA CONFIG sections: {set(raw) - allowed}")
    qwen = dict(raw.get("qwen", {}))
    if "model_name_or_path" in qwen and _asset(root, qwen.pop("model_name_or_path"), "QWEN.model_name_or_path", directory=True) != backbone:
        raise ValueError("QWEN.model_name_or_path conflicts with BACKBONE_PATH")
    if qwen.get("hf_config") is not None:
        raise ValueError("QWEN.hf_config override is unsupported; use the explicit backbone asset")
    if device is not None:
        if qwen.get("device") is not None and str(qwen["device"]) != str(device):
            raise ValueError("QWEN.device conflicts with runtime device")
        qwen["device"] = str(device)
    kwargs = qwen.get("init_kwargs", {}) or {}
    supported_load = {"torch_dtype", "dtype", "attn_implementation", "low_cpu_mem_usage"}
    if set(kwargs) - supported_load:
        raise ValueError(f"Unsupported QWEN.init_kwargs: {set(kwargs)-supported_load}")
    query = dict(raw.get("query_head", {}))
    nested_action = query.pop("integrated_xy_action_config_json", None)
    if nested_action is not None and _asset(root, nested_action, "integrated_xy_action_config_json") != action_path:
        raise ValueError("Integrated XY config conflicts with ACTION_SPACE_CONFIG")
    query["integrated_xy_action_config_json"] = str(action_path)
    try:
        native = SeqMVModelConfig(qwen=QwenLoadConfig(model_name_or_path=str(backbone), **qwen),
            mv=MVConfig(**raw.get("mv", {})), scene=SceneConfig(**raw.get("scene", {})),
            depth=DepthConfig(**raw.get("depth", {})), action=ActionExpertConfig(**raw.get("action", {})),
            cascade=CascadeExpertConfig(**raw.get("cascade", {})), query_head=QueryHeadConfig(**query),
            ld_head=LDHeadConfig(**raw.get("ld_head", {})))
        image = ImageOptions(**raw.get("image", {}))
        auxiliary = AuxiliaryOptions(**raw.get("auxiliary", {}))
    except TypeError as exc:
        raise ValueError(f"Invalid RSVLA configuration: {exc}") from exc
    if native.action != ActionExpertConfig() or native.cascade != CascadeExpertConfig():
        raise ValueError("RSVLA FF integration does not support action/cascade overrides")
    if native.depth != DepthConfig():
        raise ValueError("RSVLA FF integration does not support geometric/depth supervision")
    if not native.query_head.use_query_head or not native.scene.use_mv_scene_encoder or native.scene.mv_scene_inject_mode != "scene_only":
        raise ValueError("RSVLA FF requires query_head and scene_only scene encoder")
    if native.query_head.reward_training or not native.query_head.strip_gpt_response:
        raise ValueError("Reward training and LM response supervision are unsupported")
    if auxiliary.finetuning_type != "full":
        raise ValueError("Only ordinary full finetuning is supported")
    if auxiliary.freeze_language_model:
        raise ValueError("freeze_language_model is unsupported; use QWEN.freeze_qwen")
    if auxiliary.gradient_checkpointing:
        raise ValueError("AUXILIARY.gradient_checkpointing=true is unsupported: the source query wrapper "
                         "does not support gradient checkpointing; preserve its effective false default")
    if native.query_head.chunk_size != action["n_waypoints"] or native.query_head.action_dim != 2:
        raise ValueError("Query horizon/action dimension must match action_space_cfg")
    history = dict(raw.get("history", {}))
    prompt_fields = {field.name for field in fields(HistoryOptions)}
    unknown = set(history) - prompt_fields - set(HISTORY_SELECTION) - {"enable", "view_order"}
    if unknown:
        raise ValueError(f"Unsupported CONFIG.HISTORY fields: {sorted(unknown)}")
    history_options = HistoryOptions(**{k:v for k,v in history.items() if k in prompt_fields})
    from .image_load_resize import normalize_image_load_scale, normalize_image_min_pixels, resolve_image_load_resample
    normalize_image_load_scale(image.image_load_scale)
    normalize_image_min_pixels(image.image_min_pixels)
    resolve_image_load_resample(image.image_load_resample)
    if image.image_resolution < 1 or (image.image_load_max_long_edge is not None and image.image_load_max_long_edge < 1):
        raise ValueError("Image resolution/long edge must be positive")
    required = ["config.json", "tokenizer_config.json"]
    # Transformers 5 consolidated saves and older standalone image configs
    # are both supported native processor layouts.
    processor_files = [name for name in ("preprocessor_config.json", "processor_config.json")
                       if (backbone/name).is_file()]
    if not processor_files:
        raise ValueError("BACKBONE_PATH requires preprocessor_config.json or processor_config.json")
    if "processor_config.json" in processor_files:
        processor_document = json.loads((backbone/"processor_config.json").read_text(encoding="utf-8"))
        if "preprocessor_config.json" not in processor_files and not isinstance(processor_document.get("image_processor"), dict):
            raise ValueError("Consolidated processor_config.json requires an image_processor section")
    missing = [name for name in required if not (backbone/name).is_file()]
    if missing or not any((backbone/name).is_file() for name in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")):
        raise ValueError(f"BACKBONE_PATH lacks complete pretrained assets: {missing or 'weights'}")
    from .validation import validate_native, validate_scalars, validate_backbone_assets
    validate_backbone_assets(backbone)
    validate_native(native,auxiliary,json.loads((backbone/"config.json").read_text(encoding="utf-8")))
    validate_scalars(image,"image")
    validate_scalars(history_options,"history")
    if auxiliary.enable_alpamayo_future_traj_tokens and not isinstance(document.get("traj_tokenizer_cfg", {}).get("num_bins"), int):
        raise ValueError("Trajectory tokenizer extension requires traj_tokenizer_cfg.num_bins")
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True).encode())
    digest.update(action_path.read_bytes())
    for name in (*required, *processor_files, "tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json"):
        if (backbone/name).is_file():
            digest.update(name.encode() + (backbone/name).read_bytes())
    return RSVLAConfig(native, history, image, auxiliary, backbone, checkpoint, action_path, document,
                      digest.hexdigest(), action_space_fingerprint(document["action_space_cfg"]))
