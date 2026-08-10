"""waymo official reader implementation."""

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

class WaymoE2EReader:
    source_type = "waymo_e2e"

    def __init__(self, config):
        self.config = config
        self.loader = config.get("LOADER") or _OfficialWaymoLoader(config)
        values = getattr(self.loader, "sample_ids", None)
        if values is None:
            raise DatasetConfigError("Waymo E2E loader must expose sample_ids")
        self.sample_ids = tuple(dict.fromkeys(str(value) for value in values))

    def __len__(self):
        return len(self.sample_ids)

    def get(self, index, required_fields):
        token = self.sample_ids[index]
        frame = self.loader.get_frame(token)
        raw = _frame_to_record(
            frame,
            self.config,
            token=token,
            frame_loader=self.loader.get_frame,
        )
        if set(required_fields) & {"images"}:
            raw.update(self.loader.get_images(token))
        return _canonical_fields(raw, token, required_fields, self.config, None, source=self.source_type)

class _OfficialWaymoLoader:
    """Lazy equivalent of AutoVLA's TFRecord + LMDB + extracted-image loader."""

    def __init__(self, config):
        try:
            import lmdb
            import tensorflow as tf
            from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e_pb2
        except ImportError as exc:
            raise MissingDependencyError(
                "Raw Waymo E2E reading requires tensorflow, lmdb, and waymo-open-dataset; "
                "use SOURCE.TYPE=autovla_json for exported samples"
            ) from exc
        self._lmdb = lmdb
        self._tf = tf
        self._frame_type = e2e_pb2.E2EDFrame
        self.root = Path(str(config.get("DATASET_PATH", config.get("ROOT", "")))).expanduser()
        if not self.root.is_dir():
            raise MissingDataError(f"Waymo E2E root does not exist: {self.root}")
        self.split = official_split(config.get("DATASET_SPLIT", config.get("SPLIT", "training")))
        self.images_root = self.root / f"{self.split}_images"
        if not self.images_root.is_dir():
            raise MissingDataError(f"Waymo extracted image directory does not exist: {self.images_root}")
        self._scenes = self._build_scene_index(config)
        self.sample_ids = tuple(self._scenes)
        self._env = self._open_lmdb(config)

    def _open_lmdb(self, config):
        path = self.root / f"{self.split}_lmdb"
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            map_size = int(config.get("LMDB_MAP_SIZE", 1536 * 1024**3))
            environment = self._lmdb.open(str(path), map_size=map_size)
            pattern = str(self.root / f"{self.split}_*.tfrecord-*")
            files = self._tf.io.matching_files(pattern)
            dataset = self._tf.data.TFRecordDataset(files, compression_type="")
            with environment.begin(write=True) as transaction:
                for raw_record in dataset:
                    payload = bytes(raw_record.numpy())
                    frame = self._frame_type()
                    frame.ParseFromString(payload)
                    transaction.put(str(frame.frame.context.name).encode("utf-8"), payload)
            environment.sync()
            environment.close()
        return self._lmdb.open(str(path), readonly=True, lock=False, readahead=False)

    def _build_scene_index(self, config):
        raw_images_freq = int(config.get("RAW_IMAGES_FREQ", 10))
        model_freq = int(config.get("MODEL_FREQ", 2))
        model_history = int(config.get("MODEL_HIS_FRAMES", 8))
        frame_shift = int(config.get("FRAME_SHIFT", 0))
        interval = int(config.get("SCENE_FRAME_INTERVAL", 1))
        future_frames = int(config.get("MODEL_FUT_FRAMES", 10))
        frequency_ratio = max(raw_images_freq // model_freq, 1)
        history_span = frequency_ratio * (model_history - 1) + 1
        future_span = frequency_ratio * future_frames if self.split in {"val", "test"} else 0
        result = {}
        for sequence in sorted(path for path in self.images_root.iterdir() if path.is_dir()):
            front = sequence / "front"
            if not front.is_dir():
                continue
            frame_numbers = sorted(
                int(path.stem.rsplit("-", 1)[-1]) for path in front.glob("*.jpg")
            )
            if not frame_numbers:
                continue
            available = set(frame_numbers)
            start = frame_numbers[0] + history_span + frame_shift - 1
            stop = frame_numbers[-1] + 1 - future_span
            for current in range(start, stop, interval):
                frames = list(range(current - history_span + 1, current + 1, frequency_ratio))
                if any(frame not in available for frame in frames):
                    continue
                images = {}
                complete = True
                for camera in WAYMO_CAMERA_ORDER:
                    paths = [sequence / camera / f"{sequence.name}-{frame:03d}.jpg" for frame in frames]
                    if any(not path.is_file() for path in paths):
                        complete = False
                        break
                    images[f"{camera}_camera_paths"] = [path.as_posix() for path in paths]
                if complete:
                    result[f"{sequence.name}-{current:03d}"] = images
        return result

    def get_images(self, token):
        return dict(self._scenes[token])

    def get_frame(self, token):
        with self._env.begin() as transaction:
            payload = transaction.get(str(token).encode("utf-8"))
        if payload is None:
            raise MissingDataError(f"Waymo E2E token is absent from LMDB: {token}")
        frame = self._frame_type()
        frame.ParseFromString(payload)
        return frame
