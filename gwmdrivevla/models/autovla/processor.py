# Modified for GWMDriveVLA: package namespace and integration names.
"""Canonical sample conversion for the official AutoVLA runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch

from gwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy
from gwmdrivevla.engine import BaseProcessor, unbatch_canonical


_CAMERA_ALIASES = {
    "front_camera": ("front_camera", "CAM_FRONT", "cam_f0", "front"),
    "front_left_camera": ("front_left_camera", "CAM_FRONT_LEFT", "cam_l0", "front_left"),
    "front_right_camera": ("front_right_camera", "CAM_FRONT_RIGHT", "cam_r0", "front_right"),
}


def _required(mapping: Mapping[str, Any], path: str, model: str = "AutoVLA") -> Any:
    value: Any = mapping
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"{model} requires canonical field {path}")
        value = value[part]
    if value is None:
        raise ValueError(f"{model} requires canonical field {path}")
    return value


def _vector_magnitude(value: Any, *, field: str) -> float:
    if isinstance(value, Mapping):
        value = value.get(field, value.get({"velocity": "speed", "acceleration": "accel"}[field]))
    if value is None:
        raise ValueError(f"AutoVLA requires canonical field ego.status.{field}")
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if not len(array):
        raise ValueError(f"AutoVLA requires non-empty ego.status.{field}")
    return float(np.linalg.norm(array[:2])) if len(array) > 1 else float(array[0])


def _camera_images(images: Mapping[str, Any]) -> dict[str, Any]:
    output = {}
    for official_name, aliases in _CAMERA_ALIASES.items():
        value = next((images[name] for name in aliases if name in images), None)
        if value is None:
            raise ValueError(
                f"AutoVLA requires camera {official_name}; accepted aliases={list(aliases)}"
            )
        frames = list(value) if isinstance(value, (list, tuple)) else [value]
        if len(frames) != 4:
            raise ValueError(
                f"AutoVLA requires four 2 Hz frames for {official_name}, got {len(frames)}"
            )
        output[official_name] = frames
    return output


def _stack(values: list[Any], *, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensors = [torch.as_tensor(value, dtype=dtype) for value in values]
    try:
        return torch.stack(tensors)
    except RuntimeError as exc:
        raise ValueError("AutoVLA requires equal-shaped targets within a batch") from exc


class AutoVLAProcessor(BaseProcessor):
    """Build the feature dictionary used by upstream ``AutoVLA.get_prompt``.

    ``training_batch_builder`` is the official-tokenization bridge. It receives a list of
    per-sample dictionaries and returns the tensor mapping consumed by SFTAutoVLA. Keeping this
    hook explicit lets dependency-light tests use the same path without importing Qwen-VL.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        training_batch_builder: Callable[[list[dict[str, Any]]], Mapping[str, Any]] | None = None,
        action_encoder: Callable[[Any], Any] | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__(config)
        self.training_batch_builder = training_batch_builder
        self.action_encoder = action_encoder
        self.stage = str(stage or self.config.get("STAGE", "sft")).lower()

    @classmethod
    def from_model(
        cls,
        config: Mapping[str, Any],
        model: Any,
    ) -> "AutoVLAProcessor":
        """Build tokenizer-only helpers after the native model exists."""

        official_config = model.official_config
        action_encoder = None
        batch_builder = None
        with model.official_environment():
            codebook = official_config.get("model", {}).get("codebook_cache_path")
            if codebook:
                action_encoder = AutoVLAActionEncoder(codebook)
            if model.stage == "sft":
                batch_builder = AutoVLASFTBatchBuilder(
                    model.inference_core,
                    official_config,
                )
        return cls(
            model.model_config,
            training_batch_builder=batch_builder,
            action_encoder=action_encoder,
            stage=model.stage,
        )

    def prepare(self, canonical_batch: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        samples = unbatch_canonical(canonical_batch)
        prepared = [self._prepare_sample(sample, training=training) for sample in samples]
        if training and self.stage in {"rft", "grpo"}:
            if len(prepared) != 1:
                raise ValueError("Official AutoVLA GRPO supports batch size 1")
            return {
                "input_features": prepared[0]["input_features"],
                "token": prepared[0]["sample_id"],
            }
        if training and self.training_batch_builder is not None:
            return dict(self.training_batch_builder(prepared))
        native: dict[str, Any] = {
            "input_features": [item["input_features"] for item in prepared],
            "sample_id": [item["sample_id"] for item in prepared],
        }
        if training:
            native["gt_trajectory"] = _stack(
                [item["gt_trajectory"] for item in prepared], dtype=torch.float32
            )
            native["gt_action"] = _stack(
                [item["gt_action"] for item in prepared], dtype=torch.long
            )
            native["has_cot"] = torch.as_tensor(
                [item["has_cot"] for item in prepared], dtype=torch.bool
            )
        return native

    def _prepare_sample(self, sample: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        images = _required(sample, "sensors.images")
        if not isinstance(images, Mapping):
            raise ValueError("AutoVLA requires sensors.images to be a camera mapping")
        status = _required(sample, "ego.status")
        command = _required(sample, "navigation.command")
        if isinstance(status, Mapping):
            velocity = _vector_magnitude(status, field="velocity")
            acceleration = _vector_magnitude(status, field="acceleration")
        else:
            state = np.asarray(status, dtype=np.float32).reshape(-1)
            if len(state) < 2:
                raise ValueError(
                    "AutoVLA array-valued ego.status requires at least velocity and acceleration"
                )
            velocity, acceleration = float(state[0]), float(state[1])
        feature = {
            "images": _camera_images(images),
            "sensor_data_path": self.config.get("SENSOR_DATA_PATH"),
            "vehicle_velocity": velocity,
            "vehicle_acceleration": acceleration,
            "driving_command": str(command),
        }
        item: dict[str, Any] = {
            "input_features": feature,
            "sample_id": str(_required(sample, "meta.sample_id")),
            "dataset": str(_required(sample, "meta.dataset")).lower(),
        }
        if training:
            planning = _required(sample, "targets.planning")
            trajectory = convert_trajectory_xy(
                _required(planning, "trajectory"),
                source_coordinate_system=planning.get(
                    "coordinate_system", "x_forward_y_left_z_up"
                ),
                source_representation=planning.get("representation", "absolute"),
                target_coordinate_system="x_forward_y_left_z_up",
                target_representation="absolute",
            )
            action_tokens = planning.get("action_tokens") if isinstance(planning, Mapping) else None
            if action_tokens is None and self.action_encoder is not None:
                action_tokens = self.action_encoder(trajectory)
            if action_tokens is None:
                raise ValueError(
                    "AutoVLA SFT requires targets.planning.action_tokens generated from its codebook"
                )
            language = sample.get("targets", {}).get("language") or {}
            reasoning = language.get("reasoning") if isinstance(language, Mapping) else None
            item.update(
                gt_trajectory=trajectory,
                gt_action=action_tokens,
                reasoning=reasoning,
                has_cot=bool(reasoning),
            )
        return item


class AutoVLAActionEncoder:
    """Continuous-trajectory to official codebook-index conversion.

    The calculation follows AutoVLA's deterministic K=1 target builder but has no NAVSIM or
    NuPlan dependency, so canonical Dataset output can be trained on any supported source.
    """

    def __init__(self, codebook_path: str | Path) -> None:
        path = Path(codebook_path).expanduser()
        if not path.is_file():
            raise ValueError(f"AutoVLA codebook does not exist: {path}")
        with path.open("rb") as stream:
            value = pickle.load(stream)
        try:
            codebook = value["token_all"]["veh"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"AutoVLA codebook has no token_all.veh entry: {path}") from exc
        tensor = torch.as_tensor(codebook, dtype=torch.float32)
        if tensor.ndim != 4 or tensor.shape[-2:] != (4, 2):
            raise ValueError(
                f"AutoVLA vehicle codebook must have shape (N,S,4,2), got {tuple(tensor.shape)}"
            )
        self.token_contours = tensor[:, -1].contiguous()

    @torch.no_grad()
    def __call__(self, trajectory: Any) -> torch.Tensor:
        values = torch.as_tensor(trajectory, dtype=torch.float32)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError(
                f"AutoVLA action encoding needs trajectory shape (T,>=2), got {tuple(values.shape)}"
            )
        positions = values[:, :2]
        if values.shape[1] >= 3:
            headings = values[:, 2]
        else:
            deltas = torch.diff(
                torch.cat([torch.zeros((1, 2), dtype=values.dtype), positions], dim=0), dim=0
            )
            headings = torch.atan2(deltas[:, 1], deltas[:, 0])
        previous_position = torch.zeros(2, dtype=values.dtype)
        previous_heading = torch.tensor(0.0, dtype=values.dtype)
        indices = []
        for position, heading in zip(positions, headings):
            cosine, sine = previous_heading.cos(), previous_heading.sin()
            rotation = torch.stack(
                [torch.stack([cosine, sine]), torch.stack([-sine, cosine])]
            )
            world_contours = self.token_contours @ rotation + previous_position
            target = _vehicle_contour(position, heading)
            index = torch.norm(world_contours - target, dim=-1).sum(-1).argmin()
            selected = world_contours[index]
            previous_position = selected.mean(0)
            edge = selected[0] - selected[3]
            previous_heading = torch.atan2(edge[1], edge[0])
            indices.append(index)
        return torch.stack(indices)


def _vehicle_contour(position: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    width, length = 2.0, 4.8
    cosine, sine = heading.cos() * 0.5, heading.sin() * 0.5
    length_cos, length_sin = length * cosine, length * sine
    width_cos, width_sin = width * cosine, width * sine
    x, y = position
    return torch.stack(
        [
            torch.stack([x + length_cos - width_sin, y + length_sin + width_cos]),
            torch.stack([x + length_cos + width_sin, y + length_sin - width_cos]),
            torch.stack([x - length_cos + width_sin, y - length_sin - width_cos]),
            torch.stack([x - length_cos - width_sin, y - length_sin + width_cos]),
        ]
    )


class AutoVLASFTBatchBuilder:
    """Build the official Qwen2.5-VL SFT tensors from prepared canonical samples."""

    def __init__(self, native_core: Any, official_config: Mapping[str, Any]) -> None:
        self.core = native_core
        self.processor = native_core.processor
        model_cfg = official_config.get("model", {})
        self.assistant_id = list(model_cfg.get("tokens", {}).get("assistant_id", [151644, 77091]))
        self.use_cot = bool(model_cfg.get("use_cot", False))

    def __call__(self, items: list[dict[str, Any]]) -> Mapping[str, Any]:
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise RuntimeError(
                "AutoVLA SFT tokenization requires qwen-vl-utils in the selected environment"
            ) from exc
        texts, image_inputs, video_inputs = [], [], []
        for item in items:
            messages = self._messages(item)
            images, videos = process_vision_info(messages)
            texts.append(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    add_vision_id=True,
                )
            )
            image_inputs.append(images)
            video_inputs.extend(videos)
        batch = self.processor(
            text=texts,
            images=image_inputs if image_inputs and image_inputs[0] is not None else None,
            videos=video_inputs if video_inputs and video_inputs[0] is not None else None,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        assistant = torch.as_tensor(self.assistant_id, device=labels.device)
        for row in range(labels.shape[0]):
            starts = [
                index
                for index in range(labels.shape[1] - len(assistant) + 1)
                if torch.equal(labels[row, index : index + len(assistant)], assistant)
            ]
            if not starts:
                raise ValueError("AutoVLA tokenizer output has no assistant marker")
            # Upstream SFT masks before the first response, not the extra
            # assistant header appended by add_generation_prompt=True.
            labels[row, : starts[0]] = -100
        batch["labels"] = labels
        batch["gt_trajectory"] = _stack(
            [item["gt_trajectory"] for item in items], dtype=torch.float32
        )
        batch["gt_action"] = _stack([item["gt_action"] for item in items], dtype=torch.long)
        batch["has_cot"] = torch.as_tensor(
            [self._has_complex_cot(item) for item in items], dtype=torch.bool
        )
        return batch

    def _messages(self, item: Mapping[str, Any]) -> list[dict[str, Any]]:
        feature = item["input_features"]
        images = feature["images"]
        root = feature.get("sensor_data_path")

        def urls(camera: str) -> list[str]:
            values = [str(Path(root) / value) if root else str(value) for value in images[camera]]
            return [f"file://{value}" for value in values]

        video_cfg = getattr(self.core, "video_conf", {})
        minimum = video_cfg.get("min_pixels", 28 * 28 * 128)
        maximum = video_cfg.get("max_pixels", 28 * 28 * 128)
        user = [
            {"type": "text", "text": "The autonomous vehicle is equipped with three cameras mounted at the front, left, and right, enabling a comprehensive perception of the surrounding environment."},
            {"type": "text", "text": "The first video presents the front view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
            {"type": "video", "min_pixels": minimum, "max_pixels": maximum, "video": urls("front_camera")},
            {"type": "text", "text": "The second video presents the front-left view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
            {"type": "video", "min_pixels": minimum, "max_pixels": maximum, "video": urls("front_left_camera")},
            {"type": "text", "text": "The third video presents the front-right view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
            {"type": "video", "min_pixels": minimum, "max_pixels": maximum, "video": urls("front_right_camera")},
            {
                "type": "text",
                "text": (
                    f"The current velocity of the vehicle is {feature['vehicle_velocity']:.3f} m/s, "
                    f"and the current acceleration is {feature['vehicle_acceleration']:.3f} m/s². "
                    f"The driving instruction is: {str(feature['driving_command']).lower()}. "
                    "Based on this information, plan the action trajectory for the autonomous vehicle over the next five seconds."
                ),
            },
        ]
        action_text = self.core.action_tokenizer(
            torch.as_tensor(item["gt_action"]).cpu().numpy()
        )
        reasoning = item.get("reasoning")
        if self.use_cot:
            answer = self._cot_answer(item, action_text)
            system = (
                "You are an Advanced Driver Assistance and Full Self-Driving System. "
                "You will receive visual observations from the ego vehicle's cameras and dynamic "
                "information about the vehicle's current state. Your task is to predict the optimal "
                "driving action for the next five seconds.\n\n"
                "First, carefully analyze the surrounding environment by considering traffic lights, "
                "the movements of other vehicles and pedestrians, lane markings, and any other "
                "relevant factors.\n\nIf necessary, use step-by-step reasoning (Chain-of-Thought) "
                "to arrive at the best driving action. Otherwise, you may directly predict the final "
                "driving action.\n\nPresent the final action clearly after your reasoning steps."
            )
        else:
            answer = f"<answer>\nThe final output action is: {action_text}\n</answer>"
            system = (
                "You are an Advanced Driver Assistance and Full Self-Driving System. You will be "
                "provided with video observations from the ego vehicle's surrounding cameras, along "
                "with the vehicle's current dynamic states. Your task is to predict the most "
                "appropriate driving action for the next five seconds."
            )
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]

    @staticmethod
    def _has_complex_cot(item: Mapping[str, Any]) -> bool:
        reasoning = item.get("reasoning")
        if isinstance(reasoning, str):
            return bool(reasoning.strip())
        return isinstance(reasoning, (list, tuple)) and len(reasoning) == 5

    def _cot_answer(self, item: Mapping[str, Any], action_text: str) -> str:
        reasoning = item.get("reasoning")
        if self._has_complex_cot(item):
            if isinstance(reasoning, (list, tuple)):
                values = [str(value) for value in reasoning]
                if values[4] == "STOP\n":
                    values[4] = "stop"
                thought = (
                    "This is a complex scenario requiring additional reasoning.\n"
                    f"### Scene Description:\n{values[0]}\n\n"
                    f"### Critical Object Description:\n{values[1] + values[2]}\n\n"
                    f"### Reasoning on Intent:\n{values[3]}\n\n"
                    f"### Best Driving Action:\n{values[4]}\n"
                )
            else:
                thought = (
                    "This is a complex scenario requiring additional reasoning.\n"
                    f"{reasoning}\n"
                )
        else:
            thought = "This is a straightforward scenario, and a direct decision can be made.\n"
        return (
            f"<think>\n{thought}</think>\n<answer>\n"
            f"The final output action is: {action_text}\n</answer>"
        )


Processor = AutoVLAProcessor


__all__ = [
    "AutoVLAActionEncoder",
    "AutoVLAProcessor",
    "AutoVLASFTBatchBuilder",
    "Processor",
]
