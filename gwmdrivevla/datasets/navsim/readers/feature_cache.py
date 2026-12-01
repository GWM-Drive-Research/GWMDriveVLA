"""navsim feature_cache reader implementation."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...utils.geometry import quaternion_intrinsic_yaw, wrap_angle
from ...errors import DatasetConfigError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import load_tokens, unique_tokens

from ._shared import (
    NAVSIM_CAMERA_ORDER,
    _get,
    _json_images,
    _trajectory_from_scene_frames,
)

class NAVSIMFeatureCacheReader:
    source_type = "feature_cache"

    def __init__(self, config):
        from .factory import build_navsim_reader

        base_config = config.get("BASE")
        if not isinstance(base_config, Mapping):
            raise DatasetConfigError("NAVSIM feature_cache Reader requires a BASE mapping")
        inherited = {
            key: value
            for key, value in config.items()
            if key not in {"SOURCE", "TYPE", "BASE", "CACHE_ROOT", "TEMPLATE", "REQUIRED"}
        }
        inherited.update(base_config)
        self.base = build_navsim_reader(inherited)
        self.sample_ids = self.base.sample_ids
        self.cache_root = Path(str(config.get("CACHE_ROOT", ""))).expanduser()
        self.template = str(config.get("TEMPLATE", "{token}.pkl"))
        self.required = bool(config.get("REQUIRED", False))

    def __len__(self):
        return len(self.base)

    def get(self, index, required_fields):
        result = self.base.get(index, frozenset(set(required_fields) - {"navsim_feature"}))
        result["source"] = self.source_type
        if "navsim_feature" in required_fields:
            token = self.sample_ids[index]
            path = self.cache_root / self.template.format(token=token, sample_id=token)
            if path.is_file():
                result["navsim_feature"] = load_object(path)
            elif self.required:
                raise MissingDataError(f"Required NAVSIM feature cache does not exist: {path}")
            else:
                result["navsim_feature"] = None
        return result
