# Modified for GWMDriveVLA: package integration and release scope.
"""Reader factory for nuscenes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import numpy as np
from ...utils.geometry import invert_transform, pose_matrix, quaternion_yaw, transform_points, wrap_angle
from ...errors import DatasetConfigError, DatasetFormatError, MissingDataError, SplitError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import resolve_scene_names

from .raw import NuScenesRawReader
from .info import NuScenesInfoReader
from .opendrivevla import OpenDriveVLAReader

def build_nuscenes_reader(config):
    source = config.get("SOURCE", {})
    if isinstance(source, str):
        source = {"TYPE": source}
    if not isinstance(source, Mapping):
        raise DatasetConfigError("nuScenes SOURCE must be a string or mapping")
    merged = dict(config)
    merged.update(source)
    source_type = str(source.get("TYPE", "raw")).lower()
    if source_type == "raw":
        return NuScenesRawReader(merged)
    if source_type == "autovla_json":
        from .autovla import AutoVLAJsonReader

        return AutoVLAJsonReader(merged)
    if source_type == "opendrivevla":
        return OpenDriveVLAReader(merged)
    if source_type in {"info", "uniad_info", "unidrive_info", "official_info"}:
        return NuScenesInfoReader(source_type, merged)
    raise DatasetConfigError(f"Unsupported nuScenes Reader type: {source_type}")
