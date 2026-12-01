# Modified for GWMDriveVLA: package namespace and integration names.
"""Exact ReCogDrive front-camera prompt and native planner input packing."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from gwmdrivevla.engine import BaseProcessor, unbatch_canonical

from gwmdrivevla.utils.config import model_config


def _finite(value, shape, name):
    if value is None:
        raise ValueError(f"ReCogDrive requires {name}")
    tensor = torch.as_tensor(
        np.array(value, copy=True) if isinstance(value, np.ndarray) else value, dtype=torch.float32
    )
    if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
        raise ValueError(
            f"ReCogDrive {name} must be finite with shape {shape}, got {tuple(tensor.shape)}"
        )
    return tensor


def build_question(history, command):
    def number(value):
        value = float(value)
        return f"{value:+.2f}" if abs(round(value, 2)) > 1e-2 else "0.0"

    direction = ("turn left", "go straight", "turn right")[int(command.argmax())]
    motion = " ".join(
        f"   - t-{3-index}: ({number(pose[0])}, {number(pose[1])}, {number(pose[2])})"
        for index, pose in enumerate(history)
    )
    return (
        "<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
        "1. Visual perception from front camera view\n"
        f"2. Historical motion context (last 4 timesteps):{motion}\n"
        f"3. Active navigation command: [{direction.upper()}]"
        "\nOutput requirements:\n- Predict 8 future trajectory points\n"
        "- Each point format: (x:float, y:float, heading:float)\n"
        "- Use [PT, ...] to encapsulate the trajectory\n"
        "- Maintain numerical precision to 2 decimal places"
    )


def prepare_image(value):
    from PIL import Image
    from gwmdrivevla.models.recogdrive.native.utils.internvl_preprocess import build_transform, dynamic_preprocess

    if isinstance(value, (str, Path)):
        with Image.open(value) as stream:
            image = stream.convert("RGB")
    else:
        array = np.asarray(value)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("ReCogDrive camera input must be a path or HWC RGB uint8 image")
        image = Image.fromarray(array)
    tiles = dynamic_preprocess(image, image_size=448, max_num=12, use_thumbnail=True)
    transform = build_transform(448)
    return torch.stack([transform(tile) for tile in tiles])


class DriveBaseProcessor(BaseProcessor):
    def __init__(self, config, *, image_transform=None):
        super().__init__(config)
        settings = model_config(config).get("CONFIG", {})
        self.width = 3584 if str(model_config(config).get("CONFIG", {}).get("VLM_SIZE", "8b")).lower() == "8b" else 1536
        self.cached = bool(settings.get("USE_CACHED_VLM", False))
        self.image_transform = image_transform or prepare_image

    def prepare(self, canonical_batch, *, training):
        samples = unbatch_canonical(canonical_batch)
        entries = [self._sample(sample, training=training) for sample in samples]
        result = {
            name: torch.stack([entry[name] for entry in entries])
            for name in ("history_trajectory", "high_command_one_hot", "status_feature")
        }
        if self.cached:
            lengths = {tuple(entry["last_hidden_state"].shape) for entry in entries}
            if len(lengths) != 1:
                raise ValueError("ReCogDrive cached hidden states must have equal token lengths")
            result["last_hidden_state"] = torch.stack([e["last_hidden_state"] for e in entries])
        else:
            result["pixel_values"] = torch.cat([entry["pixel_values"] for entry in entries])
            result["num_patches_list"] = [len(entry["pixel_values"]) for entry in entries]
            result["questions"] = [entry["question"] for entry in entries]
        if training:
            result["trajectory"] = torch.stack([entry["trajectory"] for entry in entries])
        return result

    def _sample(self, sample, *, training):
        coordinate = str(sample["meta"].get("coordinate_system") or "")
        if not coordinate.startswith("x_forward_y_left"):
            raise ValueError("ReCogDrive requires current-ego x-forward/y-left history coordinates")
        history = _finite(sample["ego"].get("history"), (4, 3), "ego.history (x,y,heading)")
        if not torch.allclose(history[-1], torch.zeros(3), atol=1e-3):
            raise ValueError("ReCogDrive ego.history must be relative to the current ego pose")
        command = _finite(sample["navigation"].get("command"), (4,), "navigation.command")
        if not ((command == 0) | (command == 1)).all() or command.sum() != 1:
            raise ValueError(
                "ReCogDrive command must preserve the four-way NAVSIM one-hot encoding"
            )
        if command[3] != 0:
            raise ValueError(
                "ReCogDrive upstream prompt defines only left/straight/right; fourth command is unsupported"
            )
        status = sample["ego"].get("status")
        if not isinstance(status, Mapping):
            raise ValueError("ReCogDrive ego.status requires velocity and acceleration")
        if status.get("velocity") is None or status.get("acceleration") is None:
            raise ValueError("ReCogDrive ego.status requires velocity and acceleration")
        state = torch.cat(
            [
                command,
                _finite(status["velocity"], (2,), "ego.status.velocity"),
                _finite(status["acceleration"], (2,), "ego.status.acceleration"),
            ]
        )
        entry = {
            "history_trajectory": history,
            "high_command_one_hot": command,
            "status_feature": _finite(state, (8,), "native status_feature"),
        }
        if self.cached:
            cache = sample["features"].get("navsim")
            if not isinstance(cache, Mapping) or cache.get("last_hidden_state") is None:
                raise ValueError(
                    "ReCogDrive cached mode requires features.navsim.last_hidden_state"
                )
            hidden = torch.as_tensor(cache["last_hidden_state"], dtype=torch.float32)
            if hidden.ndim != 2 or hidden.shape[1] != self.width or hidden.shape[0] == 0:
                raise ValueError("DriveBase hidden state does not match the configured VLM width")
            if not torch.isfinite(hidden).all():
                raise ValueError("ReCogDrive hidden state contains NaN/Inf")
            entry["last_hidden_state"] = hidden
        else:
            images = sample["sensors"].get("images")
            if not isinstance(images, Mapping) or images.get("cam_f0") is None:
                raise ValueError("ReCogDrive requires sensors.images.cam_f0")
            image = images["cam_f0"]
            if isinstance(image, (list, tuple)):
                if not image:
                    raise ValueError("ReCogDrive front camera history is empty")
                image = image[-1]
            entry["pixel_values"] = self.image_transform(image)
            entry["question"] = build_question(history, command)
        if training:
            target = sample["targets"].get("planning", {})
            if (
                target.get("representation") != "absolute"
                or not str(target.get("coordinate_system", "")).startswith("x_forward_y_left")
                or float(target.get("interval_seconds", 0)) != 0.5
            ):
                raise ValueError("ReCogDrive IL targets require absolute ego poses at 0.5 seconds")
            mask = target.get("mask")
            if (
                mask is None
                or tuple(np.shape(mask)) != (8,)
                or not torch.as_tensor(mask).bool().all()
            ):
                raise ValueError(
                    "ReCogDrive native IL loss has no mask; all eight target poses must be valid"
                )
            entry["trajectory"] = _finite(target.get("trajectory"), (8, 3), "planning.trajectory")
        return entry


Processor = DriveBaseProcessor
