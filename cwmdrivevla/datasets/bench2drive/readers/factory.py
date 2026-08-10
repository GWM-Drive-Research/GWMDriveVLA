"""Reader factory for bench2drive."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, DatasetFormatError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import resolve_routes

from .raw_route import Bench2DriveRawRouteReader
from .drivemoe import DriveMoEWindowReader
from .unidrivevla import UniDriveInfoReader

def build_bench2drive_reader(config):
    source = config.get("SOURCE", config)
    if isinstance(source, str):
        source = {"TYPE": source}
    if not isinstance(source, Mapping):
        raise DatasetConfigError("Bench2Drive SOURCE must be a string or mapping")
    merged = dict(config)
    merged.update(source)
    source_type = str(source.get("TYPE", "raw_route")).lower()
    if source_type == "raw_route":
        return Bench2DriveRawRouteReader(merged)
    if source_type == "drivemoe_window":
        return DriveMoEWindowReader(merged)
    if source_type in {"unidrive_info", "info", "official_info"}:
        return UniDriveInfoReader(merged)
    raise DatasetConfigError(f"Unsupported Bench2Drive Reader type: {source_type}")
