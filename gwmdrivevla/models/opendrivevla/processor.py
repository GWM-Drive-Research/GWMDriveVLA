# Modified for GWMDriveVLA: package namespace and integration names.
"""Official OpenDriveVLA prompt and UniAD feature packaging."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import re
from typing import Any

import numpy as np
import torch

from gwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy
from gwmdrivevla.engine import BaseProcessor, unbatch_canonical
from .llava.constants import (
    DEFAULT_ANSWER_END,
    DEFAULT_ANSWER_START,
    DEFAULT_COMMAND_END_TOKEN,
    DEFAULT_COMMAND_START_TOKEN,
    DEFAULT_EGO_END_TOKEN,
    DEFAULT_EGO_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_MAP_END_TOKEN,
    DEFAULT_MAP_START_TOKEN,
    DEFAULT_MAP_TOKEN,
    DEFAULT_OBJECT_TOKEN,
    DEFAULT_QUESTION_END,
    DEFAULT_QUESTION_START,
    DEFAULT_SCENE_END_TOKEN,
    DEFAULT_SCENE_START_TOKEN,
    DEFAULT_SCENE_TOKEN,
    DEFAULT_TRACK_END_TOKEN,
    DEFAULT_TRACK_START_TOKEN,
    DEFAULT_TRACK_TOKEN,
    DEFAULT_TRAJ_END_TOKEN,
    DEFAULT_TRAJ_START_TOKEN,
    DEFAULT_TRAJ_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    MAP_TOKEN_INDEX,
    OBJECT_TOKEN_INDEX,
    SCENE_TOKEN_INDEX,
    TRACK_TOKEN_INDEX,
)


SCENE = "<scene_start><SCENE><scene_end>"
TRACK = "<track_start><TRACK><track_end>"
MAP = "<map_start><MAP><map_end>"
TRAJECTORY = "<trajectory>"


def official_qwen_preprocess(
    sources: list[list[dict[str, str]]],
    tokenizer: Any,
    *,
    system_message: str,
) -> dict[str, torch.Tensor]:
    """OpenDriveVLA's official Qwen-2.5 token and label transform.

    This is the only training transform used by the released
    ``qwen_planning_oriented_vlm`` conversation.  It lives with the processor
    instead of retaining the upstream CLI/training application module.
    """

    roles = {"human": "user", "gpt": "assistant"}
    selected = copy.deepcopy(tokenizer)
    selected.add_tokens(
        [
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_SCENE_TOKEN,
            DEFAULT_TRACK_TOKEN,
            DEFAULT_MAP_TOKEN,
            DEFAULT_OBJECT_TOKEN,
        ],
        special_tokens=True,
    )
    token_replacements = {
        selected.convert_tokens_to_ids(DEFAULT_IMAGE_TOKEN): IMAGE_TOKEN_INDEX,
        selected.convert_tokens_to_ids(DEFAULT_SCENE_TOKEN): SCENE_TOKEN_INDEX,
        selected.convert_tokens_to_ids(DEFAULT_TRACK_TOKEN): TRACK_TOKEN_INDEX,
        selected.convert_tokens_to_ids(DEFAULT_MAP_TOKEN): MAP_TOKEN_INDEX,
        selected.convert_tokens_to_ids(DEFAULT_OBJECT_TOKEN): OBJECT_TOKEN_INDEX,
    }
    unmasked = {
        198,
        selected.convert_tokens_to_ids("<|im_start|>"),
        selected.convert_tokens_to_ids("<|im_end|>"),
        selected.convert_tokens_to_ids(DEFAULT_TRAJ_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_TRAJ_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_TRAJ_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_TRACK_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_TRACK_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_SCENE_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_SCENE_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_MAP_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_MAP_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_EGO_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_EGO_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_COMMAND_START_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_COMMAND_END_TOKEN),
        selected.convert_tokens_to_ids(DEFAULT_QUESTION_START),
        selected.convert_tokens_to_ids(DEFAULT_QUESTION_END),
        selected.convert_tokens_to_ids(DEFAULT_ANSWER_START),
        selected.convert_tokens_to_ids(DEFAULT_ANSWER_END),
    }
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    for source in sources:
        if source and roles.get(source[0].get("from")) != roles["human"]:
            source = source[1:]
        item_ids = list(
            selected.apply_chat_template(
                [{"role": "system", "content": system_message}]
            )
        )
        item_labels = [IGNORE_INDEX] * len(item_ids)
        for message in source:
            role = roles.get(message.get("role", message.get("from")), message.get("role", message.get("from")))
            content = message.get("content", message.get("value"))
            encoded = list(
                selected.apply_chat_template([{"role": role, "content": content}])
            )
            item_ids.extend(encoded)
            item_labels.extend(
                [IGNORE_INDEX] * len(encoded)
                if role in {"user", "system"}
                else encoded
            )
        if len(item_ids) != len(item_labels):
            raise RuntimeError("OpenDriveVLA Qwen input/label lengths diverged")
        for index, token in enumerate(item_ids):
            if token in unmasked:
                item_labels[index] = token
            item_ids[index] = token_replacements.get(token, token)
        model_max_length = int(getattr(selected, "model_max_length", len(item_ids)))
        item_ids = item_ids[:model_max_length]
        item_labels = item_labels[:model_max_length]
        input_ids.append(item_ids)
        labels.append(item_labels)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def parse_source_trajectory(text: str, *, steps: int = 6) -> np.ndarray:
    """Match the error-tolerant official parser in x-right/y-forward coordinates."""

    cleaned = re.sub(r"[a-zA-Z]", "", str(text))
    cleaned = re.sub(r"[\u4e00-\u9fff]", "", cleaned)
    cleaned = re.sub(r"(\d+)\.\.+", r"\1.", cleaned)
    cleaned = re.sub(r"[<>]", "", cleaned)
    cleaned = re.sub(r"(\d+\.\d+)\s+(\d+\.\d+)(?=\s*[,\)])", r"\1, \2", cleaned)
    cleaned = re.sub(r"(\d+\.\d+)-(\d+\.\d+)", r"\1, \2", cleaned)
    cleaned = re.sub(
        r"(\(\s*-?\d+\.\d+,\s*-?\d+\.\d+),\s*-?\d+\.\d+(\s*\))",
        r"\1\2",
        cleaned,
    )
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"(\d+\.\d+)\.(\d+)", r"\1\2", cleaned)
    cleaned = re.sub(r"(\d+)\.\.(\d+)", r"\1.\2", cleaned)
    cleaned = re.sub(r"(\d+)\.\-(\d+)", r"\1.\2", cleaned)
    pairs = re.findall(r"[\[\(]([-\deE.+]+),\s*([-\deE.+]+)[\]\)]", cleaned)
    points = [(float(x), float(y)) for x, y in pairs]
    if not points:
        raise ValueError(f"No trajectory coordinates found in OpenDriveVLA output: {text!r}")
    points = points[:steps]
    points.extend([points[-1]] * (steps - len(points)))
    return np.asarray(points, dtype=np.float32)


def parse_trajectory(text: str, *, steps: int = 6) -> np.ndarray:
    """Parse and convert x-right/y-forward text into x-forward/y-left."""

    source = parse_source_trajectory(text, steps=steps)
    return np.stack([source[:, 1], -source[:, 0]], axis=-1).astype(np.float32)


def _required(sample: Mapping[str, Any], path: str) -> Any:
    value: Any = sample
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"OpenDriveVLA requires canonical field {path}")
        value = value[part]
    if value is None:
        raise ValueError(f"OpenDriveVLA requires canonical field {path}")
    return value


def _command(value: Any) -> str:
    if isinstance(value, str):
        return value.lower()
    values = np.asarray(value).reshape(-1)
    if len(values) < 3:
        raise ValueError("OpenDriveVLA navigation.command vector must contain right/left/forward")
    if values[0] > 0:
        return "turn right"
    if values[1] > 0:
        return "turn left"
    if values[2] > 0:
        return "keep forward"
    raise ValueError("OpenDriveVLA navigation.command vector has no active command")


def _format_points(value: Any, *, limit: int | None = None) -> str:
    points = np.asarray(value, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"OpenDriveVLA trajectory must have shape (T,>=2), got {points.shape}")
    if limit is not None:
        points = points[:limit]
    return "[" + ",".join(f"({x:.2f},{y:.2f})" for x, y in points[:, :2]) + "]"


def _official_target_points(planning: Mapping[str, Any]) -> torch.Tensor:
    """Convert a canonical planning target to official x-right/y-forward text axes."""

    return convert_trajectory_xy(
        _required(planning, "trajectory"),
        source_coordinate_system=planning.get(
            "coordinate_system", "x_forward_y_left_z_up"
        ),
        source_representation=planning.get("representation", "absolute"),
        target_coordinate_system="x_right_y_forward",
        target_representation="absolute",
    )


def _is_cached_uniad(value: Any) -> bool:
    return isinstance(value, Mapping) and {"result_track", "result_seg"} <= set(value)


def validate_cached_uniad(value: Mapping[str, Any]) -> None:
    track, segmentation = value["result_track"], value["result_seg"]
    if not isinstance(track, Mapping) or not isinstance(segmentation, Mapping):
        raise ValueError("OpenDriveVLA cached UniAD result_track/result_seg must be mappings")
    for name in ("img_feat_2D", "track_query_embeddings"):
        if name not in track:
            raise ValueError(f"OpenDriveVLA cached UniAD result_track misses {name}")
    for name in ("chosen_output_query_things", "output_query_stuff"):
        if name not in segmentation:
            raise ValueError(f"OpenDriveVLA cached UniAD result_seg misses {name}")


class OpenDriveVLAProcessor(BaseProcessor):
    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        tokenizer: Any,
        train_formatter: Callable[[list[list[dict[str, str]]], Any], Mapping[str, Any]],
        eval_formatter: Callable[[str, Any], torch.Tensor],
    ) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer
        self.train_formatter = train_formatter
        self.eval_formatter = eval_formatter

    @classmethod
    def from_model(
        cls,
        config: Mapping[str, Any],
        model: Any,
    ) -> "OpenDriveVLAProcessor":
        del config
        return cls(
            model.model_config,
            tokenizer=model.tokenizer,
            train_formatter=model.train_formatter,
            eval_formatter=model.eval_formatter,
        )

    def prepare(self, canonical_batch: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        samples = unbatch_canonical(canonical_batch)
        if len(samples) != 1:
            raise ValueError("Official OpenDriveVLA UniAD vision tower supports batch size 1")
        sample = samples[0]
        question = self._question(sample)
        native: dict[str, Any] = {
            "sample_id": str(_required(sample, "meta.sample_id")),
            "question": question,
        }
        features = _required(sample, "features")
        feature = features.get("uniad") if isinstance(features, Mapping) else None
        if feature is None and isinstance(features, Mapping):
            # The NAVSIM reader keeps model-generated scene features in its
            # dataset-neutral slot. OpenDriveVLA's NAVSIM preprocessing creates
            # the same result_track/result_seg payload as its nuScenes UniAD
            # cache, so the processor owns this model-specific interpretation.
            feature = features.get("navsim")
        if feature is None:
            raise ValueError(
                "OpenDriveVLA requires canonical field features.uniad or features.navsim"
            )
        if _is_cached_uniad(feature):
            validate_cached_uniad(feature)
            native["uniad_pth"] = feature
        elif isinstance(feature, Mapping):
            native["uniad_data"] = feature
        else:
            raise ValueError(
                "OpenDriveVLA features.uniad must contain raw native UniAD data or cached results"
            )
        if training:
            planning = _required(sample, "targets.planning")
            target = _official_target_points(planning)
            answer = f"<traj_start>{_format_points(target, limit=6)}<traj_end>"
            conversations = [[
                {"from": "human", "value": question},
                {"from": "gpt", "value": answer},
            ]]
            tokenized = dict(self.train_formatter(conversations, self.tokenizer))
            model_max_length = int(
                getattr(self.tokenizer, "model_max_length", 2**63 - 1)
            )
            for key in ("input_ids", "labels"):
                value = tokenized[key]
                if isinstance(value, (list, tuple)) and len(value) == 1:
                    value = value[0]
                if getattr(value, "ndim", 0) == 1:
                    value = value.unsqueeze(0)
                native[key] = value[..., :model_max_length]
            native["attention_mask"] = native["input_ids"].ne(
                self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            )
        else:
            input_ids = self.eval_formatter(question, self.tokenizer)
            native["input_ids"] = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        return native

    @staticmethod
    def _question(sample: Mapping[str, Any]) -> str:
        history = np.asarray(_required(sample, "ego.history"), dtype=np.float32)
        if history.ndim != 2 or history.shape[0] < 2 or history.shape[1] < 2:
            raise ValueError("OpenDriveVLA ego.history needs at least two x/y positions")
        status_value = _required(sample, "ego.status")
        dataset = str(sample.get("meta", {}).get("dataset", "")).lower()
        if isinstance(status_value, Mapping):
            if dataset != "navsim":
                raise ValueError(
                    "OpenDriveVLA mapping-valued ego.status is supported only for NAVSIM"
                )
            history = OpenDriveVLAProcessor._navsim_history(history)
            ego = OpenDriveVLAProcessor._navsim_ego_message(status_value, history)
            mission = OpenDriveVLAProcessor._navsim_command(
                _required(sample, "navigation.command")
            )
        else:
            status = np.asarray(status_value, dtype=np.float32).reshape(-1)
            if len(status) < 9:
                raise ValueError(
                    "OpenDriveVLA ego.status must preserve official 9-value lcf state"
                )
            if history.shape[0] < 3:
                raise ValueError(
                    "OpenDriveVLA nuScenes ego.history needs at least three x/y positions"
                )
            recent_displacements = np.diff(history[-3:, :2], axis=0)
            acceleration = recent_displacements[-1] - recent_displacements[-2]
            ego = (
                f"- Velocity (vx,vy): ({status[0] * 0.5:.2f},{status[1] * 0.5:.2f})"
                f" - Heading Angular Velocity (v_yaw): ({status[4]:.2f})"
                f" - Acceleration (ax,ay): ({acceleration[0]:.2f},{acceleration[1]:.2f})"
                f" - Can Bus: ({status[2]:.2f},{status[3]:.2f})"
                f" - Heading Speed: ({status[7] * 0.5:.2f})"
                f" - Steering: ({status[8]:.2f})"
            )
            mission = _command(_required(sample, "navigation.command"))
        return (
            f"Scene information: {SCENE}\n"
            f"Object-wise tracking information: {TRACK}\n"
            f"Map information: {MAP}\n"
            f"Ego states: {ego}\n"
            f"Historical trajectory (last 2 seconds): {_format_points(history, limit=4)}\n"
            f"Mission goal: {mission}\n"
            f"Planning trajectory: {TRAJECTORY}"
        )

    @staticmethod
    def _navsim_history(history: np.ndarray) -> np.ndarray:
        points = np.stack([-history[-4:, 1], history[-4:, 0]], axis=-1).astype(
            np.float32
        )
        if len(points) == 1:
            return np.repeat(points, 4, axis=0)
        if len(points) < 4:
            points = np.concatenate(
                [np.repeat(points[:1], 4 - len(points), axis=0), points], axis=0
            )
        previous = 2.0 * points[0] - points[1]
        return np.concatenate([previous[None], points], axis=0)[:4]

    @staticmethod
    def _navsim_ego_message(
        status: Mapping[str, Any], history_source: np.ndarray
    ) -> str:
        velocity = np.asarray(status.get("velocity", []), dtype=np.float32).reshape(-1)
        vx_forward = float(velocity[0]) if len(velocity) else 0.0
        vy_left = float(velocity[1]) if len(velocity) > 1 else 0.0
        vx_right = -0.5 * vy_left
        vy_forward = 0.5 * vx_forward
        differences = np.diff(history_source, axis=0)
        acceleration = (
            differences[-1] - differences[-2]
            if len(differences) >= 2
            else np.zeros(2, dtype=np.float32)
        )
        return (
            f"- Velocity (vx,vy): ({vx_right:.2f},{vy_forward:.2f})"
            " - Heading Angular Velocity (v_yaw): (0.00)"
            f" - Acceleration (ax,ay): ({acceleration[0]:.2f},{acceleration[1]:.2f})"
            " - Can Bus: (0.00,0.00)"
            f" - Heading Speed: ({vy_forward:.2f})"
            " - Steering: (0.00)"
        )

    @staticmethod
    def _navsim_command(value: Any) -> str:
        command = np.asarray(value).reshape(-1)
        if len(command) >= 3:
            index = int(command.argmax())
            if index == 0:
                return "turn left"
            if index == 2:
                return "turn right"
        return "keep forward"


Processor = OpenDriveVLAProcessor


__all__ = [
    "OpenDriveVLAProcessor",
    "Processor",
    "parse_source_trajectory",
    "parse_trajectory",
    "validate_cached_uniad",
]
