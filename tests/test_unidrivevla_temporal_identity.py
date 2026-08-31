from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import torch

from cwmdrivevla.datasets.dataset_template import DatasetTemplate


def test_nuscenes_info_reader_preserves_vad_temporal_tokens(monkeypatch):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    native = {
        "token": "sample-b",
        "scene_token": "scene-1",
        "timestamp": 1_533_201_470_948_018,
    }
    vad = {
        "token": "sample-b",
        "prev_idx": "sample-a",
        "next_idx": "sample-c",
        "gt_ego_his_trajs": np.zeros((4, 2), dtype=np.float32),
    }
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([native], {"version": "v1.0-trainval"}),
    )
    monkeypatch.setattr(
        module,
        "_load_context_by_id",
        lambda _path: {"sample-b": vad},
    )
    reader = module.NuScenesInfoReader(
        "unidrive_info",
        {"ANN_FILE": "native.pkl", "CONTEXT_CACHE": "vad.pkl"},
    )

    fields = reader.get(0, {"ego_history"})

    assert fields["sample_id"] == "sample-b"
    assert fields["prev_token"] == "sample-a"
    assert fields["next_token"] == "sample-c"


def test_nuscenes_info_reader_preserves_official_float64_geometry(monkeypatch):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    sensor_to_lidar = np.asarray(
        [
            [0.99999991, -0.00041327, 0.00010233],
            [0.00041325, 0.99999989, -0.00019876],
            [-0.00010241, 0.00019872, 0.99999997],
        ],
        dtype=np.float64,
    )
    sensor_translation = np.asarray(
        [1.7214458123, 0.0123456789, 1.4936482711], dtype=np.float64
    )
    intrinsic = np.asarray(
        [
            [1266.417203046554, 0.0, 816.2670197447984],
            [0.0, 1266.417203046554, 491.50706579294757],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    raw = {
        "token": "sample-b",
        "scene_token": "scene-1",
        "timestamp": 1_533_201_470_948_018,
        "ego2global_translation": [123.123456789, -45.987654321, 1.25],
        "ego2global_rotation": [0.9999999, 0.0001, -0.0002, 0.0003],
        "lidar2ego_translation": [0.943713234, 0.002233781, 1.840230222],
        "lidar2ego_rotation": [0.9999998, -0.0002, 0.0001, 0.0004],
        "cams": {
            "CAM_FRONT": {
                "data_path": "front.jpg",
                "sensor2lidar_rotation": sensor_to_lidar,
                "sensor2lidar_translation": sensor_translation,
                "cam_intrinsic": intrinsic,
            }
        },
    }
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([raw], {"version": "v1.0-trainval"}),
    )
    reader = module.NuScenesInfoReader("unidrive_info", {"ANN_FILE": "native.pkl"})

    fields = reader.get(
        0, {"ego_pose", "lidar", "projection", "calibration"}
    )

    assert fields["ego_pose"].dtype == np.float64
    assert fields["lidar"]["lidar_to_ego"].dtype == np.float64
    assert fields["projection"]["CAM_FRONT"].dtype == np.float64
    assert fields["calibration"]["CAM_FRONT"]["lidar_to_camera"].dtype == np.float64
    assert fields["calibration"]["CAM_FRONT"]["intrinsic"].dtype == np.float64
    inverse_rotation = np.linalg.inv(sensor_to_lidar)
    inverse_translation = sensor_translation @ inverse_rotation.T
    lidar_to_camera = np.eye(4, dtype=np.float64)
    lidar_to_camera[:3, :3] = inverse_rotation.T
    lidar_to_camera[3, :3] = -inverse_translation
    viewpad = np.eye(4, dtype=np.float64)
    viewpad[:3, :3] = intrinsic
    np.testing.assert_array_equal(
        fields["projection"]["CAM_FRONT"], viewpad @ lidar_to_camera.T
    )


def test_dataset_template_preserves_temporal_tokens_in_canonical_meta():
    template = SimpleNamespace(
        dataset_name="nuScenes",
        split="val",
        reader=SimpleNamespace(source_type="unidrive_info"),
    )

    sample = DatasetTemplate.build_sample(
        template,
        {
            "sample_id": "sample-b",
            "scene_id": "scene-1",
            "timestamp": 1_533_201_470_948_018,
            "source": "unidrive_info",
            "prev_token": "sample-a",
            "next_token": "sample-c",
        },
    )

    assert sample["meta"]["sample_id"] == "sample-b"
    assert sample["meta"]["prev_token"] == "sample-a"
    assert sample["meta"]["next_token"] == "sample-c"


def test_unidrivevla_processor_keeps_temporal_identity_wrapper_only():
    module = importlib.import_module("cwmdrivevla.models.unidrivevla.processor")
    processor = module.UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"},
        native_transform=lambda _sample, *, training: {
            "img": torch.zeros(1, 3, 2, 2),
            "projection_mat": torch.eye(4).unsqueeze(0),
            "image_wh": torch.tensor([[2.0, 2.0]]),
        },
    )
    canonical_batch = {
        "meta": {
            "sample_id": ["sample-b"],
            "scene_id": ["scene-1"],
            "timestamp": [1_533_201_470_948_018],
            "prev_token": ["sample-a"],
            "next_token": ["sample-c"],
        },
        "sensors": {
            "images": [{"CAM_FRONT": "front.jpg"}],
            "camera_names": [["CAM_FRONT"]],
            "projection": [{"CAM_FRONT": np.eye(4, dtype=np.float32)}],
            "image_size": [{"CAM_FRONT": (2, 2)}],
            "calibration": [{}],
            "lidar": [{}],
        },
        "ego": {
            "history": [np.zeros((4, 2), dtype=np.float32)],
            "pose": [np.eye(4, dtype=np.float32)],
            "status": [None],
        },
        "navigation": {"command": [None]},
        "features": {},
        "targets": {},
    }

    native = processor.prepare(canonical_batch, training=False)

    meta = native["img_metas"][0]
    temporal = meta["_cwmdrivevla_temporal"]
    assert temporal == {
        "scene_token": "scene-1",
        "token": "sample-b",
        "prev_token": "sample-a",
        "next_token": "sample-c",
        "timestamp": 1_533_201_470.948018,
        "camera_names": ["CAM_FRONT"],
    }
    assert not {
        "sample_idx", "token", "scene_token", "prev_token", "next_token",
        "camera_names",
    } & set(meta)
