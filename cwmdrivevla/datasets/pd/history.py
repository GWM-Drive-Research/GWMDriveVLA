"""Dense sidecar selection, exactly separated image and prompt timelines."""
from bisect import bisect_left
from collections import OrderedDict
import math

import numpy as np

from ..errors import DatasetConfigError, DatasetFormatError, MissingDataError
from .index import open_rows, read_row


def timestamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise DatasetFormatError("Native timestamp must be integer microseconds")
    try:
        return int(value)
    except (ValueError, TypeError) as exc:
        raise DatasetFormatError("Native timestamp must be integer microseconds") from exc


def local_xy(rows, indices, anchor):
    points = np.asarray([[rows[i]["ego_x"], rows[i]["ego_y"]] for i in indices], dtype=np.float64).reshape(-1, 2)
    delta = points - [anchor["ego_x"], anchor["ego_y"]]
    theta = float(anchor["ego_theta"])
    c, s = math.cos(theta), math.sin(theta)
    return delta @ np.array([[c, -s], [s, c]])


class HistoryReader:
    def __init__(self, source, resolver):
        self.source, self.resolver = source, resolver
        self.cache = OrderedDict()
        self.cache_size = int(source.get("SIDECAR_CACHE_SIZE", 2))
        self.max_rows = int(source.get("MAX_SIDECAR_ROWS", 100000))
        self.max_bytes = int(source.get("MAX_RECORD_BYTES", 16 * 1024 * 1024))
        self.max_sidecar_bytes = int(source.get("MAX_SIDECAR_BYTES", 64 * 1024 * 1024))
        if min(self.cache_size, self.max_rows, self.max_bytes, self.max_sidecar_bytes) < 1:
            raise DatasetConfigError("Sidecar cache/row/byte limits must be positive")
        self.frames = int(source.get("HISTORY_FRAMES", 3))
        self.dt = float(source.get("HISTORY_INTERVAL_SECONDS", .1))
        self.native_dt = float(source.get("NATIVE_INTERVAL_SECONDS", .1))
        self.text_frames = int(source.get("TEXT_HISTORY_FRAMES", 19))
        self.text_dt = float(source.get("TEXT_HISTORY_INTERVAL_SECONDS", .1))
        self.cameras = list(source.get("CAMERAS", []))
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise DatasetConfigError("SOURCE.CAMERAS requires an ordered, unique nonempty list")
        if self.frames < 1 or self.text_frames < 0 or not all(math.isfinite(v) and v > 0 for v in (self.dt, self.native_dt, self.text_dt)):
            raise DatasetConfigError("Invalid history count or interval")
        self.missing_view = str(source.get("MISSING_VIEW", "fill"))
        if self.missing_view not in {"fill", "error"}:
            raise DatasetConfigError("MISSING_VIEW must be fill or error; skipping changes rank steps")

    def load(self, path):
        key = str(path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if not path.is_file():
            raise MissingDataError(f"Native frames_index not found: {path}")
        rows, stamps = [], []
        with open_rows(path) as stream:
            while True:
                start = stream.tell()
                row = read_row(stream, self.max_bytes)
                if stream.tell() > self.max_sidecar_bytes:
                    raise DatasetFormatError("Sidecar exceeds MAX_SIDECAR_BYTES")
                if row is None:
                    if start == stream.tell():
                        break
                    continue
                stamp = timestamp(row.get("label_ts"))
                if stamps and stamp <= stamps[-1]:
                    raise DatasetFormatError("Sidecar timestamps must be strictly increasing")
                for field in ("ego_x", "ego_y", "ego_theta"):
                    if field not in row or not np.isfinite(float(row[field])):
                        raise DatasetFormatError(f"Sidecar requires finite {field}")
                rows.append(row)
                stamps.append(stamp)
                if len(rows) > self.max_rows:
                    raise DatasetFormatError("Sidecar exceeds MAX_SIDECAR_ROWS")
        if not rows:
            raise DatasetFormatError("Native sidecar is empty")
        self.cache[key] = rows, stamps
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return rows, stamps

    def _image(self, rows, center, camera):
        value = (rows[center].get("images") or {}).get(camera)
        if value or self.missing_view == "error":
            return value
        order = [i for distance in range(len(rows))
                 for i in ((center,) if distance == 0 else (center - distance, center + distance))
                 if 0 <= i < len(rows)]
        for index in order:
            value = (rows[index].get("images") or {}).get(camera)
            if value:
                return value
        for index in order:
            images = rows[index].get("images") or {}
            for name in self.cameras + list(images):
                if images.get(name):
                    return images[name]
        return None

    def context(self, record, record_path, *, include_images):
        stamp = timestamp(record.get("anchor_ts"))
        sidecar = record.get("frames_index")
        path = self.resolver.resolve(sidecar, root=record_path.parent) if sidecar else None
        if (path is None or not path.is_file()) and self.source.get("FRAMES_INDEX_ROOT") and record.get("clip_id"):
            path = self.resolver.resolve(str(record["clip_id"]) + "/clip_index.jsonl.gz", root=self.source["FRAMES_INDEX_ROOT"])
        if path is None:
            raise MissingDataError("Anchor requires frames_index or FRAMES_INDEX_ROOT + clip_id")
        rows, stamps = self.load(path)
        idx = min(bisect_left(stamps, stamp), len(stamps) - 1)
        if idx > 0 and abs(stamps[idx - 1] - stamp) < abs(stamps[idx] - stamp):
            idx -= 1
        anchor = rows[idx]
        stride = max(1, round(self.dt / self.native_dt))
        indices = [max(0, idx - i * stride) for i in range(self.frames - 1, -1, -1)]
        text_stride = max(1, round(self.text_dt / self.native_dt))
        text_indices = [max(0, idx - i * text_stride) for i in range(self.text_frames, 0, -1)]
        image_paths = []
        if include_images:
            for i in indices:
                for camera in self.cameras:
                    value = self._image(rows, i, camera)
                    if not value:
                        raise MissingDataError(f"Missing view {camera!r} at sidecar row {i}")
                    image_paths.append(self.resolver.resolve(value).as_posix())
        speed = float(anchor.get("speed_mps", 0.) or 0.)
        accel = 0.
        if idx > 0 and rows[idx - 1].get("speed_mps") is not None and anchor.get("speed_mps") is not None:
            accel = (speed - float(rows[idx - 1]["speed_mps"])) / ((stamps[idx] - stamps[idx - 1]) / 1e6)
        context = dict(source_type="anchor_jsonl", anchor_ts=stamp, selected_anchor_ts=stamps[idx],
                       camera_order=self.cameras, image_paths=image_paths, image_history_indices=indices,
                       image_history_timestamps=[stamps[i] for i in indices],
                       image_history_xy=local_xy(rows, indices, anchor).tolist(),
                       text_history_indices=text_indices, text_history_timestamps=[stamps[i] for i in text_indices],
                       text_history_xy=local_xy(rows, text_indices, anchor).tolist(),
                       navi_info=record.get("navi_info") or anchor.get("navi_info") or {},
                       ego_state=dict(speed_mps=speed, acceleration_mps2=accel,
                                      steering_angle=float(anchor.get("steering_angle", 0.) or 0.),
                                      ego_theta=float(anchor["ego_theta"])))
        # The native expander inherits this annotation from the current row.
        # Keep it physically separate from input context to avoid label leakage.
        inherited = {}
        if "reward_context" not in record and isinstance(anchor.get("reward_context"), dict):
            inherited["reward_context"] = anchor["reward_context"]
        return context, inherited
