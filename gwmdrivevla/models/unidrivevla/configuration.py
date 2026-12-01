# Modified for GWMDriveVLA: package namespace and integration names.
"""Stable public recipe boundary for UniDriveVLA's native Python configs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from gwmdrivevla.utils.config import ModelConfigError


_REMOVED_FIELDS = (
    "FLAVOR",
    "PUBLISHED_STAGE",
    "NATIVE_CONFIG_STAGE",
    "CHECKPOINT_ROLE",
    "OFFICIAL_CONFIG_FILE",
    "WORKING_DIRECTORY",
    "CONFIG_ENV",
    "NUM_GPUS",
)
_ASSET_ENVIRONMENT = {
    "VLM": "VLM_PRETRAINED_PATH",
    "OCCVAE": "OCCWORLD_VAE_PATH",
    "DATA_INFOS": "DATA_INFOS_ROOT",
    "DEEPSPEED": "DEEPSPEED_CONFIG",
    "STAGE1_CHECKPOINT": "STAGE1_CHECKPOINT",
}


@dataclass(frozen=True)
class UniDriveVLARecipe:
    name: str
    flavor: str
    config_file: str
    published_stage: str
    native_stage: str
    checkpoint_role: str
    mode: str
    required_assets: tuple[str, ...]
    default_assets: Mapping[str, str]


@dataclass(frozen=True)
class ResolvedUniDriveVLARecipe:
    recipe: UniDriveVLARecipe
    asset_root: Path
    project_root: Path
    config_path: Path
    working_directory: Path
    config_environment: Mapping[str, str]
    checkpoint: Path | None
    native_overrides: Mapping[str, Any]
    runtime_num_gpus: int
    source_identity: str


def _recipe(
    name: str,
    flavor: str,
    config_file: str,
    published_stage: str,
    native_stage: str,
    checkpoint_role: str,
    mode: str,
    required_assets: tuple[str, ...],
    **defaults: str,
) -> UniDriveVLARecipe:
    return UniDriveVLARecipe(
        name=name,
        flavor=flavor,
        config_file=config_file,
        published_stage=published_stage,
        native_stage=native_stage,
        checkpoint_role=checkpoint_role,
        mode=mode,
        required_assets=required_assets,
        default_assets=MappingProxyType(dict(defaults)),
    )


_NUSCENES_TRAIN_ASSETS = ("VLM", "OCCVAE", "DATA_INFOS", "DEEPSPEED")
_NUSCENES_STAGE2_ASSETS = _NUSCENES_TRAIN_ASSETS + ("STAGE1_CHECKPOINT",)
_NUSCENES_INFERENCE_ASSETS = ("VLM", "OCCVAE", "DATA_INFOS")
_BENCH_TRAIN_ASSETS = ("VLM", "DEEPSPEED")
_BENCH_STAGE2_ASSETS = _BENCH_TRAIN_ASSETS + ("STAGE1_CHECKPOINT",)
_BENCH_INFERENCE_ASSETS = ("VLM",)


RECIPES: Mapping[str, UniDriveVLARecipe] = MappingProxyType(
    {
        recipe.name: recipe
        for recipe in (
            _recipe(
                "nuscenes_stage1_2b",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage1_2b_no_cotraining.py",
                "stage2",
                "stage1",
                "none",
                "train",
                _NUSCENES_TRAIN_ASSETS,
                VLM="Qwen3-VL-2B-Instruct",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
            ),
            _recipe(
                "nuscenes_stage1_8b",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage1_8b_no_cotraining.py",
                "stage2",
                "stage1",
                "none",
                "train",
                _NUSCENES_TRAIN_ASSETS,
                VLM="Qwen3-VL-8B-Instruct",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
            ),
            _recipe(
                "nuscenes_stage2_2b",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
                "stage3",
                "stage2",
                "released_stage2_initializer",
                "train",
                _NUSCENES_STAGE2_ASSETS,
                VLM="Qwen3-VL-2B-Instruct",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
                STAGE1_CHECKPOINT="released_stage2/mp_rank_00_model_states.pt",
            ),
            _recipe(
                "nuscenes_stage2_8b",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_8b.py",
                "stage3",
                "stage2",
                "released_stage2_initializer",
                "train",
                _NUSCENES_STAGE2_ASSETS,
                VLM="Qwen3-VL-8B-Instruct",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
                STAGE1_CHECKPOINT="released_stage2/mp_rank_00_model_states.pt",
            ),
            _recipe(
                "nuscenes_stage3_2b_inference",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
                "stage3",
                "stage2",
                "released_stage3_overlay",
                "inference",
                _NUSCENES_INFERENCE_ASSETS,
                VLM="UniDriveVLA_Nusc_Base_Stage1",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
            ),
            _recipe(
                "nuscenes_stage3_8b_inference",
                "nuscenes",
                "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_8b.py",
                "stage3",
                "stage2",
                "released_stage3_overlay",
                "inference",
                _NUSCENES_INFERENCE_ASSETS,
                VLM="UniDriveVLA_Nusc_Large_Stage1",
                OCCVAE="occvae_latest.pth",
                DATA_INFOS="data/infos",
            ),
            _recipe(
                "bench2drive_stage1_2b",
                "bench2drive",
                "bench2drive/projects/configs/unidrivevla_b2d_stage1_unified_2b_no_cotraining.py",
                "stage2",
                "stage1",
                "none",
                "train",
                _BENCH_TRAIN_ASSETS,
                VLM="Qwen3-VL-2B-Instruct",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
            ),
            _recipe(
                "bench2drive_stage2_2b",
                "bench2drive",
                "bench2drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
                "stage3",
                "stage2",
                "released_stage2_initializer",
                "train",
                _BENCH_STAGE2_ASSETS,
                VLM="Qwen3-VL-2B-Instruct",
                DEEPSPEED="zero_configs/adam_zero1_bf16.json",
                STAGE1_CHECKPOINT="released_stage2/checkpoint.pt",
            ),
            _recipe(
                "bench2drive_stage3_2b_inference",
                "bench2drive",
                "bench2drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
                "stage3",
                "stage2",
                "released_full_checkpoint",
                "inference",
                _BENCH_INFERENCE_ASSETS,
                VLM="Qwen3-VL-2B-Instruct",
            ),
        )
    }
)


def _resolved_path(value: Any, root: Path) -> Path:
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _lower(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key).lower(): _lower(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lower(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_lower(item) for item in value)
    return value


def resolve_recipe(
    model_config: Mapping[str, Any],
    world_size: int,
    *,
    package_root: str | Path | None = None,
) -> ResolvedUniDriveVLARecipe:
    """Resolve public recipe and asset names without importing the native stack."""

    removed = [name for name in _REMOVED_FIELDS if name in model_config]
    if removed:
        raise ModelConfigError(
            "UniDriveVLA no longer accepts "
            + ", ".join(f"MODEL.{name}" for name in removed)
            + "; select MODEL.RECIPE and declare MODEL.ASSETS instead"
        )
    name = str(model_config.get("RECIPE", "")).lower()
    recipe = RECIPES.get(name)
    if recipe is None:
        raise ModelConfigError(
            f"Unknown UniDriveVLA recipe {name!r}; choose one of {sorted(RECIPES)}"
        )
    try:
        runtime_num_gpus = int(world_size)
    except (TypeError, ValueError) as exc:
        raise ModelConfigError("UniDriveVLA runtime world size must be an integer") from exc
    if runtime_num_gpus < 1:
        raise ModelConfigError("UniDriveVLA runtime world size must be positive")
    raw_root = model_config.get("ASSET_ROOT")
    if raw_root in (None, ""):
        raise ModelConfigError("UniDriveVLA requires MODEL.ASSET_ROOT")
    asset_root = Path(str(raw_root)).expanduser().resolve()
    raw_assets = model_config.get("ASSETS", {})
    if not isinstance(raw_assets, Mapping):
        raise ModelConfigError("UniDriveVLA MODEL.ASSETS must be a mapping")
    assets = {str(key).upper(): value for key, value in raw_assets.items()}
    project_value = assets.pop("PROJECT_ROOT", ".")
    working_directory = _resolved_path(project_value, asset_root)
    environment: dict[str, str] = {}
    for public_name in recipe.required_assets:
        raw_value = assets.pop(public_name, recipe.default_assets.get(public_name))
        if raw_value in (None, ""):
            raise ModelConfigError(
                f"UniDriveVLA recipe {name!r} requires MODEL.ASSETS.{public_name}"
            )
        environment[_ASSET_ENVIRONMENT[public_name]] = str(
            _resolved_path(raw_value, asset_root)
        )
    if assets:
        raise ModelConfigError(
            "UniDriveVLA MODEL.ASSETS contains unsupported names: "
            + ", ".join(sorted(assets))
        )
    if recipe.flavor == "bench2drive":
        environment["PROJECT_DIR"] = str(working_directory)
    environment["NUM_GPUS"] = str(runtime_num_gpus)
    selected_package_root = (
        Path(package_root).resolve()
        if package_root is not None
        else Path(__file__).resolve().parent
    )
    config_path = selected_package_root / recipe.config_file
    checkpoint_value = model_config.get("CHECKPOINT")
    checkpoint = (
        _resolved_path(checkpoint_value, asset_root)
        if checkpoint_value not in (None, "")
        else None
    )
    overrides = model_config.get("NATIVE_OVERRIDES", {})
    if not isinstance(overrides, Mapping):
        raise ModelConfigError("UniDriveVLA MODEL.NATIVE_OVERRIDES must be a mapping")
    identity_payload = {
        "recipe": recipe.name,
        "flavor": recipe.flavor,
        "config": recipe.config_file,
        "published_stage": recipe.published_stage,
        "native_stage": recipe.native_stage,
        "checkpoint_role": recipe.checkpoint_role,
    }
    source_identity = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return ResolvedUniDriveVLARecipe(
        recipe=recipe,
        asset_root=asset_root,
        project_root=selected_package_root / recipe.flavor,
        config_path=config_path,
        working_directory=working_directory,
        config_environment=MappingProxyType(environment),
        checkpoint=checkpoint,
        native_overrides=_freeze(_lower(overrides)),
        runtime_num_gpus=runtime_num_gpus,
        source_identity=source_identity,
    )


__all__ = [
    "RECIPES",
    "ResolvedUniDriveVLARecipe",
    "UniDriveVLARecipe",
    "resolve_recipe",
]
