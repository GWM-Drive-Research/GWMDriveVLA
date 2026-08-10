"""Official nuScenes scene-level split resolution."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..errors import SplitError


def resolve_scene_names(root: Path, version: str, split: str, config: Mapping[str, Any]) -> set[str]:
    explicit = config.get("SPLIT_SCENES")
    if isinstance(explicit, Mapping):
        values = explicit.get(split) or explicit.get(split.upper())
        if values is not None:
            return {str(value).strip() for value in values if str(value).strip()}
    elif explicit is not None:
        return {str(value).strip() for value in explicit if str(value).strip()}

    split_file = config.get("SPLIT_FILE")
    if split_file:
        path = Path(str(split_file)).expanduser()
        if not path.is_file():
            raise SplitError(f"nuScenes split file does not exist: {path}")
        return {
            line.strip()
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError as exc:
        raise SplitError(
            "Raw nuScenes reading requires SPLIT_SCENES/SPLIT_FILE or an installed nuscenes-devkit"
        ) from exc
    split_map = create_splits_scenes()
    split_key = split
    if version == "v1.0-mini" and split in {"train", "val"}:
        split_key = f"mini_{split}"
    if split_key not in split_map:
        raise SplitError(f"Unknown official nuScenes split {split!r} for version {version!r}")
    return set(split_map[split_key])
