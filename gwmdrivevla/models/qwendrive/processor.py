# Modified for GWMDriveVLA: package namespace and integration names.
"""Pack historical inputs only; keep official prompt and camera resize sizes."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from gwmdrivevla.engine import BaseProcessor, unbatch_canonical


def finite(value, shape, name):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"QwenDrive {name} requires finite {shape} at 10Hz")
    return result


def history(value, width, name):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != width or len(value) == 0:
        raise ValueError(f"QwenDrive {name} needs nonempty original 10Hz history")
    if len(value) < 16:
        value = np.concatenate(
            [np.repeat(value[:1], 16 - len(value), axis=0), value], axis=0
        )
    return finite(value[-16:], (16, width), name)


def image_source(value):
    if isinstance(value, (str, Path, Image.Image)):
        return value
    array = np.asarray(value)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            "QwenDrive cameras require HWC RGB uint8 pixels or image paths"
        )
    return Image.fromarray(array)


class QwenDriveProcessor(BaseProcessor):
    def prepare(self, canonical_batch, *, training):
        if training:
            raise ValueError(
                "QwenDrive inference-only adapter does not implement training"
            )
        return {"scenes": [self._sample(s) for s in unbatch_canonical(canonical_batch)]}

    @staticmethod
    def _sample(sample):
        if not str(sample["meta"].get("coordinate_system", "")).startswith(
            "x_forward_y_left"
        ):
            raise ValueError(
                "QwenDrive requires current-ego x-forward/y-left coordinates"
            )
        data = sample["features"].get("navsim")
        if not isinstance(data, Mapping) or not isinstance(
            data.get("qwen_drive"), Mapping
        ):
            raise ValueError(
                "QwenDrive needs qwen_drive_json inputs with original 10Hz history"
            )
        data = data["qwen_drive"]
        poses = history(sample["ego"]["history"], 3, "ego.history")
        if not np.allclose(poses[-1], 0, atol=1e-3):
            raise ValueError("QwenDrive history must end at the current ego origin")
        command = finite(sample["navigation"]["command"], (4,), "navigation.command")
        index = int(command.argmax())
        if (
            not np.all((command == 0) | (command == 1))
            or command.sum() != 1
            or index == 3
        ):
            raise ValueError(
                "QwenDrive command supports only left/straight/right one-hot"
            )
        nav_command = data["nav_command"]
        if nav_command not in (0, 1, 2) or nav_command != (1, 0, 2)[index]:
            raise ValueError(
                "QwenDrive integer command and NAVSIM one-hot command disagree"
            )
        status = sample["ego"]["status"]
        frames = []
        for camera, sizes in zip(
            ("cam_f0", "cam_l0", "cam_r0"), data["frame_sizes"], strict=True
        ):
            images = sample["sensors"]["images"].get(camera)
            if not isinstance(images, (list, tuple)) or len(images) != 4:
                raise ValueError(
                    f"QwenDrive {camera} requires four original camera timestamps"
                )
            frames.append(
                [
                    {
                        "image": image_source(value),
                        "target_size": tuple(int(x) for x in size)
                        if np.all(size)
                        else None,
                    }
                    for value, size in zip(images, sizes, strict=True)
                ]
            )
        return {
            "frames": frames,
            "history": poses,
            "history_velocity": history(
                data["history_velocity"], 2, "history_velocity"
            ),
            "history_acceleration": history(
                data["history_acceleration"], 2, "history_acceleration"
            ),
            "ego_velocity": finite(status["velocity"], (2,), "ego_velocity"),
            "ego_acceleration": finite(
                status["acceleration"], (2,), "ego_acceleration"
            ),
            "driving_command": command,
            "nav_command": int(nav_command),
            "instruction_text": data["instruction_text"],
            "token": sample["meta"]["sample_id"],
        }


Processor = QwenDriveProcessor
