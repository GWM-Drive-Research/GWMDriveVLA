"""Normalize prepared/anchor records without rendering or tokenizing prompts."""
from copy import deepcopy

import numpy as np

from ...errors import DatasetConfigError, DatasetFormatError
from ..history import HistoryReader, timestamp
from ..index import JSONLIndex, PathResolver


def input_turns(turns):
    if not isinstance(turns, list):
        raise DatasetFormatError("Prepared conversations must be a list")
    result = []
    for turn in turns:
        if not isinstance(turn, dict):
            raise DatasetFormatError("Prepared conversation turn must be an object")
        role = str(turn.get("from", turn.get("role", ""))).lower()
        if role in {"human", "user", "system"}:
            result.append(deepcopy(turn))
        elif role not in {"gpt", "assistant"}:
            raise DatasetFormatError(f"Unsupported prepared conversation role {role!r}")
    return result


def matrix(raw, key):
    if key not in raw:
        raise DatasetFormatError(f"Native annotation requires {key}")
    try:
        result = np.asarray(raw[key], dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise DatasetFormatError(f"Invalid native {key}") from exc
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise DatasetFormatError(f"Native {key} requires nonempty (horizon, 2) shape")
    if not np.isfinite(result).all():
        raise DatasetFormatError(f"Native {key} must be finite")
    return result


class NativeJSONLReader:
    def __init__(self, config):
        self.config = config
        self.source = config.get("SOURCE", {})
        self.source_type = str(self.source.get("TYPE", ""))
        if self.source_type not in {"prepared_jsonl", "anchor_jsonl"}:
            raise DatasetConfigError("PD/Thoru SOURCE.TYPE must be prepared_jsonl or anchor_jsonl")
        self.index = JSONLIndex(self.source, config.get("SPLIT", "train"))
        self.sample_ids, self.scene_ids = self.index.sample_ids, self.index.scene_ids
        self.sequence_ids = self.scene_ids
        self.bucket_ids = self.index.bucket_ids
        self.resolver = PathResolver(self.source)
        self.history = HistoryReader(self.source, self.resolver)
        self.task = config.get("TASKS", config.get("TARGETS", {})).get("PLANNING", {})
        self.task = self.task if isinstance(self.task, dict) else {}
        if "HORIZON_N_FUTURE" in self.source and "FUTURE_STEPS" in self.task:
            if int(self.source["HORIZON_N_FUTURE"]) != int(self.task["FUTURE_STEPS"]):
                raise DatasetConfigError("Source and planning horizon must agree; native targets cannot be resampled")
        if str(self.source.get("MIX_STRATEGY", "concat")) not in {"concat", "interleave_under", "interleave_over"}:
            raise DatasetConfigError("Unsupported native MIX_STRATEGY")

    def __len__(self):
        return len(self.index)

    def _prepared(self, record, include_images):
        if "system" not in record or "conversations" not in record:
            raise DatasetFormatError("Prepared records require system and conversations")
        native = dict(source_type=self.source_type, system=deepcopy(record["system"]),
                      conversations=input_turns(record["conversations"]),
                      camera_order=self.history.cameras, image_paths=[])
        for key in ("conversations_tl", "conversations_vqa"):
            if key in record:
                native[key] = input_turns(record[key])
        for key in ("navi_info", "speed_mps", "ego_state", "history_xy_ego", "history_dt_seconds"):
            if key in record:
                native[key] = deepcopy(record[key])
        if include_images:
            paths = record.get("images")
            if not isinstance(paths, list) or len(paths) != self.history.frames * len(self.history.cameras):
                raise DatasetFormatError("Prepared images must match HISTORY_FRAMES * CAMERAS in frame-major order")
            native["image_paths"] = [self.resolver.resolve(path).as_posix() for path in paths]
        return native

    def get(self, index, required_fields):
        record = self.index[index]
        inherited = {}
        if self.source_type == "anchor_jsonl":
            native, inherited = self.history.context(record, self.index.entries[index][0], include_images="images" in required_fields)
        else:
            native = self._prepared(record, "images" in required_fields)
        # Only input-side scalars/configuration; never copy the whole record here.
        if "speed_mps" in record:
            native["speed_mps"] = deepcopy(record["speed_mps"])
        native["render_config"] = dict(history_frames=self.history.frames,
            history_interval_seconds=self.history.dt, native_interval_seconds=self.history.native_dt,
            text_history_frames=self.history.text_frames, text_history_interval_seconds=self.history.text_dt,
            horizon_n_future=int(self.source.get("HORIZON_N_FUTURE", self.task.get("FUTURE_STEPS", 64))),
            prompt=deepcopy(self.source.get("PROMPT", {})))
        fields = dict(sample_id=record["id"], scene_id=record.get("clip_id"),
                      timestamp=timestamp(record["anchor_ts"]) if "anchor_ts" in record else None,
                      source=self.source_type, coordinate_system="x_forward_y_left_heading_ccw",
                      bucket=record.get("bucket", "default"), scenario_id=record.get("bucket", "default"),
                      native_input=native)
        if "images" in required_fields:
            fields["camera_names"] = self.history.cameras
            fields["images"] = {camera: native["image_paths"][i::len(self.history.cameras)]
                                for i, camera in enumerate(self.history.cameras)}
        if "ego_history" in required_fields and "image_history_xy" in native:
            fields["ego_history"] = np.asarray(native["image_history_xy"], dtype=np.float64)
        if "ego_status" in required_fields:
            fields["ego_status"] = deepcopy(native.get("ego_state", {"speed_mps": record.get("speed_mps")}))
        if "navigation_command" in required_fields:
            fields["navigation_command"] = deepcopy(native.get("navi_info", {}))
        if "planning_annotation" in required_fields:
            xy, actions = matrix(record, "waypoints"), matrix(record, "waypoints_unicycle")
            steps = int(self.source.get("HORIZON_N_FUTURE", self.task.get("FUTURE_STEPS", 64)))
            if len(xy) != len(actions) or len(xy) != steps:
                raise DatasetFormatError("Native annotation horizon mismatch; resampling unicycle labels is unsupported")
            interval = self.history.native_dt
            if float(self.task.get("INTERVAL_SECONDS", interval)) != interval:
                raise DatasetConfigError("Planning interval must equal NATIVE_INTERVAL_SECONDS for lossless source targets")
            source = deepcopy(record)
            source.update(deepcopy(inherited))
            source["bucket"] = fields["bucket"]
            source["decode_context"] = dict(speed_mps_present="speed_mps" in record,
                speed_mps=deepcopy(record.get("speed_mps")), native_input=deepcopy(native))
            fields["planning_annotation"] = dict(trajectory=xy, interval_seconds=interval,
                source=source, representation="absolute", coordinate_system=fields["coordinate_system"])
        return fields
