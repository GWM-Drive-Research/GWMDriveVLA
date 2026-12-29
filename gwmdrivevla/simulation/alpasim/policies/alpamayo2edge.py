"""Edge transfer to the existing nuPlan/MTGS track, with explicit camera provenance.

MTGS has no independent front telephoto camera. Its rectified real front image
is cropped to a 30-degree horizontal field of view for that input. This is a
declared transfer protocol, not the official PhysicalAI/NuRec benchmark.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..calibration import rectify_rgb
from ..contracts import OnlinePlan
from .common import route_in_pose

FRONT_OFFSETS = (-2000000, -1000000, -500000, -100000, 0)
OTHER_OFFSETS = (-1000000, -100000, 0)
VIEWS = (
    (0, "CAM_FRONT_LEFT"), (1, "CAM_FRONT"), (2, "CAM_FRONT_RIGHT"),
    (3, "CAM_BACK_LEFT"), (5, "CAM_BACK_RIGHT"), (6, "CAM_FRONT"),
)


def observation_requirements():
    names = tuple(dict.fromkeys(name for _, name in VIEWS))
    return {
        "camera_order": list(names),
        "camera_history_offsets_us": {name: list(FRONT_OFFSETS if name == "CAM_FRONT" else OTHER_OFFSETS) for name in names},
        "ego_history_offsets_us": list(range(-1900000, 1, 100000)),
        "sync_tolerance_us": 1000,
        "future_times_s": [round(i / 10, 1) for i in range(1, 65)],
        "stateful": False,
    }


def telephoto_crop(rgb, intrinsics, horizontal_fov_degrees=30.0):
    """Crop an observed image at its principal point; never pad missing pixels."""
    import cv2

    h, w = rgb.shape[:2]
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape != (3, 3) or k[0, 0] <= 0 or not np.isfinite(k).all():
        raise ValueError("Invalid front-camera intrinsics")
    crop_w = int(round(2 * k[0, 0] * math.tan(math.radians(horizontal_fov_degrees) / 2)))
    crop_h = int(round(crop_w * h / w))
    x0, y0 = int(round(k[0, 2] - crop_w / 2)), int(round(k[1, 2] - crop_h / 2))
    x1, y1 = x0 + crop_w, y0 + crop_h
    if crop_w <= 0 or crop_h <= 0 or x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ValueError("Real front image does not cover a 30-degree telephoto crop")
    image = cv2.resize(rgb[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)
    audit = {"source": "rectified_CAM_FRONT", "operation": "principal_point_crop_then_resize",
             "crop_xyxy": [x0, y0, x1, y1], "source_hw": [h, w],
             "actual_horizontal_fov_degrees": math.degrees(2 * math.atan(crop_w / (2 * k[0, 0])))}
    return np.ascontiguousarray(image), audit


def build_edge_sample(observation):
    """Use only real past RPC frames, ego poses, and the simulator's legal route."""
    import torch

    if len(observation.ego_times_us) != 20:
        raise ValueError("Edge requires twenty observed history poses")
    expected = np.arange(-1900000, 1, 100000) + observation.time_now_us
    if np.max(np.abs(observation.ego_times_us - expected)) > 1000:
        raise ValueError("Edge history cadence differs from 10 Hz")
    groups, ids, times, frame_audits = [], [], [], []
    image_shape = None
    for camera, name in VIEWS:
        frames = observation.cameras[name]
        offsets = FRONT_OFFSETS if name == "CAM_FRONT" else OTHER_OFFSETS
        if len(frames) != len(offsets):
            raise ValueError("Missing real camera history: " + name)
        actual = np.array([frame.timestamp_us for frame in frames])
        if np.max(np.abs(actual - (np.asarray(offsets) + observation.time_now_us))) > 1000:
            raise ValueError("Camera capture timestamps differ: " + name)
        if any(frame.timestamp_us > observation.time_now_us for frame in frames):
            raise ValueError("Future camera frame")
        images = []
        for frame in frames:
            rgb, calibration = rectify_rgb(frame, observation.calibration[name])
            audit = {"edge_camera_id": camera, "source_camera": name, "timestamp_us": frame.timestamp_us,
                     "independent_telephoto_camera": False if camera == 6 else None}
            if camera == 6:
                rgb, crop = telephoto_crop(rgb, calibration.intrinsics)
                audit.update(crop)
            if image_shape is not None and image_shape != rgb.shape:
                raise ValueError("MTGS camera image resolutions differ")
            image_shape = rgb.shape
            images.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0))
            frame_audits.append(audit)
        groups.append(torch.stack(images))
        ids.extend([camera] * len(images))
        times.extend(actual.tolist())
    relative = np.linalg.inv(observation.anchor_to_local)[None] @ observation.ego_poses_to_local
    route = route_in_pose(observation, observation.anchor_to_local)
    if not len(route):
        raise ValueError("No legal navigation route observed")
    bearing = math.atan2(float(route[-1, 1]), float(route[-1, 0]))
    nav = "Follow the route and turn right." if bearing < -.35 else "Follow the route and turn left." if bearing > .35 else "Continue along the current route."
    sample = {"image_frames": torch.cat(groups).contiguous(),
              "camera_indices": torch.tensor(ids, dtype=torch.int64),
              "absolute_timestamps": torch.tensor(times, dtype=torch.int64),
              "ego_history_xyz": torch.from_numpy(relative[:, :3, 3].astype(np.float32)).unsqueeze(0),
              "ego_history_rot": torch.from_numpy(relative[:, :3, :3].astype(np.float32)).unsqueeze(0),
              "nav_text": [nav]}
    audit = {"protocol": "alpamayo2edge-mtgs-transfer-v1", "official_NuRec_reproduction": False,
             "frames": frame_audits, "ego_times_us": observation.ego_times_us.tolist(),
             "navigation_source": "current_legal_map_route_bearing", "nav_text": nav,
             "ground_truth_trajectory_used": False}
    return sample, audit


class Alpamayo2EdgePolicy:
    def __init__(self, model, processor, manifest, sha):
        self.model, self.manifest, self.sha = model, manifest, sha

    def reset(self):
        # The native sampler keeps no trajectory state between requests.
        pass

    def predict(self, observation):
        sample, audit = build_edge_sample(observation)
        result = self.model({"samples": [SimpleNamespace(data=sample)]})[0]
        planning = result["planning"]
        if planning.get("coordinate_system") != "x_forward_y_left_z_up" or planning.get("representation") != "absolute":
            raise ValueError("Unexpected native Edge trajectory coordinate system")
        trajectory = np.asarray(planning["trajectory"], dtype=np.float64)
        if trajectory.shape != (64, 3) or planning["interval_seconds"] != .1:
            raise ValueError("Native Edge forecast grid changed")
        directory = os.environ.get("ALPASIM_WORKER_EVIDENCE")
        if directory:
            with (Path(directory) / "edge-input-provenance.jsonl").open("a") as stream:
                stream.write(json.dumps(audit, allow_nan=False) + "\n")
        return OnlinePlan(trajectory[:, :2], np.arange(1, 65) / 10., trajectory[:, 2], self.sha)
