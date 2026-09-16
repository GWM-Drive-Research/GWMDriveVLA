"""Seven-camera, state, routing, and flow input construction for DriveMoE."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy
from cwmdrivevla.engine import BaseProcessor, unbatch_canonical

from .normalization import load_statistics, recover_actions, standardize


CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_HISTORY",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def _required(mapping: Mapping[str, Any], path: str) -> Any:
    value: Any = mapping
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"DriveMoE requires canonical field {path}")
        value = value[part]
    if value is None:
        raise ValueError(f"DriveMoE requires canonical field {path}")
    return value


def _camera(images: Mapping[str, Any], name: str) -> list[Any]:
    aliases = {
        "CAM_FRONT": ("CAM_FRONT", "front", "rgb_front"),
        "CAM_FRONT_LEFT": ("CAM_FRONT_LEFT", "front_left", "rgb_front_left"),
        "CAM_FRONT_RIGHT": ("CAM_FRONT_RIGHT", "front_right", "rgb_front_right"),
        "CAM_BACK": ("CAM_BACK", "back", "rgb_back"),
        "CAM_BACK_LEFT": ("CAM_BACK_LEFT", "back_left", "rgb_back_left"),
        "CAM_BACK_RIGHT": ("CAM_BACK_RIGHT", "back_right", "rgb_back_right"),
    }[name]
    value = next((images[key] for key in aliases if key in images), None)
    if value is None:
        raise ValueError(f"DriveMoE requires camera {name}")
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _previous_front(value: Any) -> Any:
    if not isinstance(value, (str, Path)):
        return value
    path = Path(value)
    try:
        index = int(path.stem)
    except ValueError as exc:
        raise ValueError(
            "DriveMoE needs two front frames or a numeric front image filename"
        ) from exc
    return path.with_name(f"{max(index - 1, 0):05d}{path.suffix}")


def _official_random_resized_crop(image: Any, scale: Any, ratio: Any, seed: Any, tf: Any):
    """DriveMoE's stateless TensorFlow crop, kept at the model preprocessing boundary."""

    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
    elif image.shape.ndims != 4:
        raise ValueError("DriveMoE augmentation expects an HWC or NHWC image")
    batch_size = tf.shape(image)[0]
    log_ratio = (tf.math.log(ratio[0]), tf.math.log(ratio[1]))
    height = tf.shape(image)[1]
    width = tf.shape(image)[2]
    random_scales = tf.random.stateless_uniform(
        (batch_size,), seed, scale[0], scale[1]
    )
    random_ratios = tf.exp(
        tf.random.stateless_uniform(
            (batch_size,), seed, log_ratio[0], log_ratio[1]
        )
    )
    new_heights = tf.clip_by_value(tf.sqrt(random_scales / random_ratios), 0, 1)
    new_widths = tf.clip_by_value(tf.sqrt(random_scales * random_ratios), 0, 1)
    height_offsets = tf.random.stateless_uniform(
        (batch_size,), seed, 0, 1 - new_heights
    )
    width_offsets = tf.random.stateless_uniform(
        (batch_size,), seed, 0, 1 - new_widths
    )
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )
    image = tf.image.crop_and_resize(
        image, bounding_boxes, tf.range(batch_size), (height, width)
    )
    return image[0] if image.shape[0] == 1 else image


def _official_augment_image(image: Any, tf: Any) -> Any:
    """Apply the official DriveMoE image augmentation in its original order."""

    original_dtype = image.dtype
    image = tf.image.convert_image_dtype(image, tf.float32)
    seed = tf.random.uniform([2], maxval=tf.dtypes.int32.max, dtype=tf.int32)
    operations = (
        ("random_resized_crop", {"scale": [0.8, 1.0], "ratio": [0.9, 1.1]}),
        ("random_brightness", [0.1]),
        ("random_contrast", [0.9, 1.1]),
        ("random_saturation", [0.9, 1.1]),
        ("random_hue", [0.05]),
    )
    tensorflow_operations = {
        "random_brightness": tf.image.stateless_random_brightness,
        "random_contrast": tf.image.stateless_random_contrast,
        "random_saturation": tf.image.stateless_random_saturation,
        "random_hue": tf.image.stateless_random_hue,
    }
    for name, arguments in operations:
        seed = tf.random.stateless_uniform(
            [2], seed, maxval=tf.dtypes.int32.max, dtype=tf.int32
        )
        if name == "random_resized_crop":
            image = _official_random_resized_crop(
                image, seed=seed, tf=tf, **arguments
            )
        else:
            image = tensorflow_operations[name](image, *arguments, seed=seed)
        image = tf.clip_by_value(image, 0, 1)
    return tf.image.convert_image_dtype(image, original_dtype, saturate=True)


@lru_cache(maxsize=1)
def _tensorflow_for_preprocessing():
    """Bind TensorFlow to the current Torch rank without preallocating its GPU."""
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    if devices:
        index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        if not 0 <= index < len(devices):
            raise RuntimeError(f"TensorFlow has no GPU matching Torch device {index}")
        selected = devices[index]
        try:
            tf.config.set_visible_devices([selected], "GPU")
            tf.config.experimental.set_memory_growth(selected, True)
        except RuntimeError as exc:
            # An already initialized, correctly scoped client is safe to reuse.
            if (tf.config.get_visible_devices("GPU") != [selected]
                    or not tf.config.experimental.get_memory_growth(selected)):
                raise RuntimeError(
                    "TensorFlow initialized before DriveMoE GPU isolation; "
                    "start a fresh evaluation process"
                ) from exc
    return tf


def _official_image_loader(value: Any, size: tuple[int, int]) -> torch.Tensor:
    """Read and augment one image exactly at the official DriveMoE processor boundary."""

    try:
        tf = _tensorflow_for_preprocessing()
        import torchvision.transforms as transforms
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "DriveMoE image paths require tensorflow, torchvision, and Pillow"
        ) from exc
    image = Image.open(value) if isinstance(value, (str, Path)) else Image.fromarray(
        np.asarray(value, dtype=np.uint8)
    )
    image = transforms.Resize(size)(image).convert("RGB")
    tensor = torch.tensor(np.asarray(image), dtype=torch.float32)
    tensor = torch.clamp(torch.round(tensor), 0, 255).to(torch.uint8)
    augmented = _official_augment_image(tf.convert_to_tensor(tensor.numpy()), tf)
    return torch.as_tensor(augmented.numpy().astype(np.uint8))


def _to_chw_uint8(value: Any, loader: Callable[[Any, tuple[int, int]], Any] | None) -> torch.Tensor:
    if loader is not None:
        value = loader(value, (224, 224))
    elif isinstance(value, (str, Path)):
        raise ValueError("DriveMoE image paths require the official image loader")
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3:
        raise ValueError(f"DriveMoE image must have 3 dimensions, got {tuple(tensor.shape)}")
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(2, 0, 1)
    if tensor.shape[0] != 3:
        raise ValueError(f"DriveMoE image must have three channels, got {tuple(tensor.shape)}")
    return tensor.to(torch.uint8)


class DriveMoEProcessor(BaseProcessor):
    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_model: Any,
        model_processor: Any,
        image_loader: Callable[[Any, tuple[int, int]], Any] | None = None,
    ) -> None:
        super().__init__(config)
        statistics = self.config.get("STATISTICS") or self.config.get("STATISTICS_PATH")
        if statistics is None:
            raise ValueError("DriveMoE requires MODEL.STATISTICS or MODEL.STATISTICS_PATH")
        self.statistics = load_statistics(statistics)
        self.native_model = native_model
        self.model_processor = model_processor
        self.image_loader = image_loader
        self.flow_sampling = str(self.config.get("FLOW_SAMPLING", "beta")).lower()
        if self.flow_sampling not in {"beta", "uniform"}:
            raise ValueError("DriveMoE FLOW_SAMPLING must be beta or uniform")

    @classmethod
    def from_model(
        cls, config: Mapping[str, Any], model: Any
    ) -> "DriveMoEProcessor":
        processor_config = dict(model.model_config)
        processor_config["STATISTICS"] = model.statistics
        processor_config.pop("STATISTICS_PATH", None)
        processor_config.setdefault(
            "FLOW_SAMPLING", model._official_value("flow_sampling", "beta")
        )
        processor_config.setdefault(
            "FLOW_ALPHA", model._official_value("flow_alpha", 1.5)
        )
        processor_config.setdefault(
            "FLOW_BETA", model._official_value("flow_beta", 1.0)
        )
        processor_config.setdefault(
            "FLOW_SIG_MIN", model._official_value("flow_sig_min", 0.001)
        )
        return cls(
            processor_config,
            native_model=model.native_model,
            model_processor=model.model_processor,
            image_loader=_official_image_loader,
        )

    def prepare(self, canonical_batch: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        samples = unbatch_canonical(canonical_batch)
        images = torch.stack([self._images(sample) for sample in samples])
        texts = [str(self.config.get("PROMPT", "predict trajectory")) for _ in samples]
        encoded = self.model_processor(text=texts, images=images)
        dtype = next(
            (parameter.dtype for parameter in self.native_model.parameters() if parameter.is_floating_point()),
            torch.float32,
        )
        causal_mask, vlm_positions, proprio_positions, action_positions = (
            self.native_model.build_causal_mask_and_position_ids(
                encoded["attention_mask"], dtype
            )
        )
        native: dict[str, Any] = {
            "input_ids": encoded["input_ids"],
            "pixel_values": encoded["pixel_values"].to(dtype),
            "vlm_position_ids": vlm_positions,
            "proprio_position_ids": proprio_positions,
            "action_position_ids": action_positions,
            "proprios": torch.stack([self._state(sample) for sample in samples]).to(dtype),
            "waypoints": torch.stack([self._waypoint(sample) for sample in samples]).to(dtype),
        }
        if training:
            native["actions"] = torch.stack([self._actions(sample) for sample in samples]).to(dtype)
            native["camera_ids"] = torch.as_tensor(
                [int(_required(sample, "targets.camera_routing.class_id")) for sample in samples],
                dtype=torch.long,
            )
            native["scenario_ids"] = torch.as_tensor(
                [int(_required(sample, "targets.scenario_routing.class_id")) for sample in samples],
                dtype=torch.long,
            )
            native["causal_mask"] = causal_mask
            native["t"] = self._sample_time(len(samples)).to(dtype)
        else:
            image_text_proprio_mask, action_mask = (
                self.native_model.split_full_mask_into_submasks(causal_mask)
            )
            native["image_text_proprio_mask"] = image_text_proprio_mask
            native["action_mask"] = action_mask
        return native

    def _images(self, sample: Mapping[str, Any]) -> torch.Tensor:
        source = _required(sample, "sensors.images")
        if not isinstance(source, Mapping):
            raise ValueError("DriveMoE sensors.images must be a camera mapping")
        front = _camera(source, "CAM_FRONT")
        current = front[-1]
        history = front[-2] if len(front) >= 2 else _previous_front(current)
        # Preserve TorchDataset.__getitem__'s load order because every call
        # consumes TensorFlow augmentation state.  Reorder only after loading
        # to match the seven-view tensor expected by DriveMoE.infer_action.
        load_values = [
            current,
            history,
            _camera(source, "CAM_BACK")[-1],
            _camera(source, "CAM_FRONT_LEFT")[-1],
            _camera(source, "CAM_FRONT_RIGHT")[-1],
            _camera(source, "CAM_BACK_LEFT")[-1],
            _camera(source, "CAM_BACK_RIGHT")[-1],
        ]
        loaded = [_to_chw_uint8(value, self.image_loader) for value in load_values]
        return torch.stack([loaded[index] for index in (0, 1, 3, 4, 2, 5, 6)])

    def _state(self, sample: Mapping[str, Any]) -> torch.Tensor:
        status = _required(sample, "ego.status")
        if not isinstance(status, Mapping):
            raise ValueError("DriveMoE ego.status must retain named history arrays")
        speed = standardize(_required(status, "speed"), self.statistics["speed"]).reshape(-1, 1)
        acceleration = standardize(
            _required(status, "acceleration"), self.statistics["acceleration"]
        ).reshape(speed.shape[0], -1)
        angular = standardize(
            _required(status, "angular_velocity"), self.statistics["angular_velocity"]
        ).reshape(speed.shape[0], -1)
        heading = standardize(
            _required(status, "heading"), self.statistics["theta"]
        ).reshape(speed.shape[0], 1)
        navigation = _required(sample, "navigation")
        if not isinstance(navigation, Mapping):
            raise ValueError("DriveMoE navigation must be a mapping")
        route = navigation.get("route")
        if route is None:
            target = np.asarray(_required(sample, "navigation.target_point"))
            route = np.broadcast_to(target[:2], (speed.shape[0], 2))
        route = np.asarray(route, dtype=np.float32)
        if route.ndim != 2 or route.shape[1] < 2:
            raise ValueError("DriveMoE navigation.route must have shape [history, 2]")
        if route.shape[0] != speed.shape[0]:
            raise ValueError(
                "DriveMoE navigation history must match the ego-state history: "
                f"got {route.shape[0]} route steps and {speed.shape[0]} state steps"
            )
        target = torch.stack(
            [
                standardize(route[:, 0], self.statistics["command_far_x"]),
                standardize(route[:, 1], self.statistics["command_far_y"]),
            ],
            dim=-1,
        )
        return torch.cat([speed, acceleration, angular, heading, target], dim=-1)

    def _waypoint(self, sample: Mapping[str, Any]) -> torch.Tensor:
        target = np.asarray(_required(sample, "navigation.target_point"), dtype=np.float32)
        return torch.stack(
            [
                standardize(target[0], self.statistics["command_far_x"]),
                standardize(target[1], self.statistics["command_far_y"]),
            ]
        )

    def _actions(self, sample: Mapping[str, Any]) -> torch.Tensor:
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
        return torch.stack(
            [
                standardize(trajectory[:, 0], self.statistics["fur_x"]),
                standardize(trajectory[:, 1], self.statistics["fur_y"]),
            ],
            dim=-1,
        )

    def _sample_time(self, batch_size: int) -> torch.Tensor:
        if self.flow_sampling == "uniform":
            epsilon = 1e-5
            return (torch.rand(1) + torch.arange(batch_size) / batch_size) % (1 - epsilon)
        alpha = float(self.config.get("FLOW_ALPHA", 1.5))
        beta = float(self.config.get("FLOW_BETA", 1.0))
        maximum = 1 - float(self.config.get("FLOW_SIG_MIN", 0.001))
        return maximum * (1 - torch.distributions.Beta(alpha, beta).sample((batch_size,)))

    def recover_actions(self, value: Any) -> torch.Tensor:
        return recover_actions(value, self.statistics)


Processor = DriveMoEProcessor


__all__ = ["CAMERA_ORDER", "DriveMoEProcessor", "Processor"]
