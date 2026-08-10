"""waymo autovla reader implementation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_records
from ...tasks.utils import array, first
from ..splits import official_split

from ._shared import (
    WAYMO_CAMERA_ORDER,
    _canonical_fields,
    _image_paths,
    _frame_to_record,
    _reconstruct_test_trajectory,
    _transform_trajectory,
    _get_action_instruction,
    _sequence,
    _calculate_heading,
)

class WaymoAutoVLAJsonReader:
    source_type = "autovla_json"

    def __init__(self, config):
        self.config = config
        values = config.get("PATHS")
        if values is None:
            values = [config.get("PATH") or config.get("ANN_FILE")]
        if not values or any(value is None for value in values):
            raise DatasetConfigError("Waymo AutoVLA JSON Reader requires PATH, ANN_FILE, or PATHS")
        ordered, records = [], {}
        for value in values:
            path = Path(str(value)).expanduser()
            files = (
                [candidate for candidate in discover_record_files(path, (".json", ".jsonl")) if not candidate.name.startswith("_")]
                if path.is_dir()
                else [path]
            )
            for file in files:
                for record in load_records(file):
                    token = first(record, "token", "sample_token", "id")
                    if token is None:
                        raise DatasetConfigError(f"Waymo AutoVLA record from {file} has no token/id")
                    token = str(token)
                    if token not in records:
                        ordered.append(token)
                    records[token] = dict(record)
        self.sample_ids = tuple(ordered)
        self.records_by_id = records
        self.sensor_root = Path(str(config["SENSOR_ROOT"])).expanduser() if config.get("SENSOR_ROOT") else None

    def __len__(self):
        return len(self.sample_ids)

    def get(self, index, required_fields):
        raw = self.records_by_id[self.sample_ids[index]]
        return _canonical_fields(raw, self.sample_ids[index], required_fields, self.config, self.sensor_root)
