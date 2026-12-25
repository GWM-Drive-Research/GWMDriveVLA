# Modified for GWMDriveVLA: package integration and release scope.
"""Reader factory for navsim."""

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

from .scene import NAVSIMSceneReader
from .feature_cache import NAVSIMFeatureCacheReader

def build_navsim_reader(config):
    source = config.get("SOURCE", config)
    if isinstance(source, str):
        source = {"TYPE": source}
    if not isinstance(source, Mapping):
        raise DatasetConfigError("NAVSIM SOURCE must be a string or mapping")
    merged = dict(config)
    merged.update(source)
    source_type = str(source.get("TYPE", "scene_log")).lower()
    if source_type == "qwen_drive_json":
        from .qwendrive import NAVSIMQwenDriveJsonReader
        return NAVSIMQwenDriveJsonReader(merged)
    if source_type == "scene_log":
        return NAVSIMSceneReader(merged)
    if source_type == "autovla_json":
        from .autovla import NAVSIMAutoVLAJsonReader

        return NAVSIMAutoVLAJsonReader(merged)
    if source_type == "feature_cache":
        return NAVSIMFeatureCacheReader(merged)
    raise DatasetConfigError(f"Unsupported NAVSIM Reader type: {source_type}")
