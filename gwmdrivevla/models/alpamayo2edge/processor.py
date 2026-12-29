"""Keep real native camera/history tensors on CPU until official preprocessing."""
from dataclasses import dataclass
from collections.abc import Mapping

import torch

from gwmdrivevla.engine.batch import unbatch_canonical
from gwmdrivevla.engine.processor import BaseProcessor

CAMERA_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
INPUT_KEYS = ("image_frames", "camera_indices", "absolute_timestamps",
              "ego_history_xyz", "ego_history_rot")


@dataclass(frozen=True)
class NativeSample:
    # Intentionally not a Mapping: engine.move_to_device must not move uint8
    # images to CUDA before the upstream CPU resize/normalization operation.
    data: dict


def native_sample(source):
    if not isinstance(source, Mapping):
        raise ValueError("Alpamayo2Edge needs features.physicalai with native raw inputs")
    missing = [key for key in (*INPUT_KEYS, "nav_text") if key not in source]
    if missing:
        raise ValueError(f"Missing native Alpamayo2Edge inputs: {missing}")
    result = {}
    for key in INPUT_KEYS:
        value = torch.as_tensor(source[key]).detach().cpu().contiguous()
        result[key] = value
    image = result["image_frames"]
    if image.dtype != torch.uint8 or image.ndim != 5 or tuple(image.shape[:3]) != (22, 1, 3):
        raise ValueError("image_frames must be raw CPU uint8 [22,1,3,H,W], not cached VLM features")
    if min(image.shape[-2:]) <= 0:
        raise ValueError("Images must have positive height and width")
    ids, counts = result["camera_indices"].unique(return_counts=True)
    if result["camera_indices"].dtype != torch.int64 or result["camera_indices"].shape != (22,) or dict(zip(ids.tolist(), counts.tolist())) != CAMERA_COUNTS:
        raise ValueError("Require real cameras 0/1/2/3/5/6 with 3/5/3/3/3/5 frames")
    stamps = result["absolute_timestamps"]
    if stamps.dtype != torch.int64 or tuple(stamps.shape) not in {(22,), (22, 1)}:
        raise ValueError("Capture timestamps must be int64 microseconds for all 22 frames")
    for key, shape in [("ego_history_xyz", (1, 20, 3)), ("ego_history_rot", (1, 20, 3, 3))]:
        value = result[key]
        if tuple(value.shape) != shape or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{key} requires finite {shape}; no padding/interpolation of missing history")
    if not torch.allclose(result["ego_history_xyz"][0, -1], torch.zeros_like(result["ego_history_xyz"][0, -1]), atol=1e-3):
        raise ValueError("History must end at the current ego origin")
    if not torch.allclose(result["ego_history_rot"][0, -1].float(), torch.eye(3), atol=1e-3):
        raise ValueError("History rotations must be expressed in the current ego frame")
    nav = source["nav_text"]
    if isinstance(nav, str):
        nav = [nav]
    if not isinstance(nav, (list, tuple)) or len(nav) != 1 or not isinstance(nav[0], str) or not nav[0].strip():
        raise ValueError("A nonempty externally supplied navigation instruction is required")
    result["nav_text"] = list(nav)
    if "camera_pixel_bounds" in source:
        result["camera_pixel_bounds"] = source["camera_pixel_bounds"]
    # Whitelist only model inputs. Future trajectory/score labels never cross
    # the processor boundary, even when included in the source mapping.
    return NativeSample(result)


class Processor(BaseProcessor):
    def prepare(self, canonical_batch, *, training):
        if training:
            raise ValueError("Alpamayo2Edge integration is inference-only")
        samples = []
        for sample in unbatch_canonical(canonical_batch):
            coordinate = sample["meta"].get("coordinate_system")
            if coordinate != "x_forward_y_left_z_up":
                raise ValueError("Alpamayo2Edge requires current-ego x_forward_y_left_z_up coordinates")
            samples.append(native_sample(sample["features"].get("physicalai")))
        return {"samples": samples}
