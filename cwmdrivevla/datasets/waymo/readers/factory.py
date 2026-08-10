"""Reader factory for waymo."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_records
from ...tasks.utils import array, first
from ..splits import official_split

from .autovla import WaymoAutoVLAJsonReader
from .official import WaymoE2EReader

def build_waymo_reader(config):
    source = config.get("SOURCE", config)
    if isinstance(source, str):
        source = {"TYPE": source}
    if not isinstance(source, Mapping):
        raise DatasetConfigError("Waymo SOURCE must be a string or mapping")
    merged = dict(config)
    merged.update(source)
    source_type = str(source.get("TYPE", "autovla_json")).lower()
    if source_type == "autovla_json":
        return WaymoAutoVLAJsonReader(merged)
    if source_type in {"waymo_e2e", "raw"}:
        return WaymoE2EReader(merged)
    raise DatasetConfigError(f"Unsupported Waymo Reader type: {source_type}")
