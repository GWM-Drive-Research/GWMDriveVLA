from __future__ import annotations

from copy import deepcopy
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cwmdrivevla.datasets.transforms.unidrivevla import OfficialUniDriveImageTransform


def _processor_module():
    return importlib.import_module("cwmdrivevla.models.unidrivevla.processor")


def _entry():
    try:
        return importlib.import_module("cwmdrivevla.models.unidrivevla.unidrivevla")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Task7 same-name entry is missing: {exc}")


class DataContainer:
    def __init__(self, data):
        self.data = data


def _canonical(histories, *, scene_ids=None):
    count = len(histories)
    scene_ids = scene_ids or [f"scene-{index}" for index in range(count)]
    return {
        "meta": {
            "sample_id": [f"sample-{index}" for index in range(count)],
            "scene_id": scene_ids,
            "timestamp": [index * 500_000 for index in range(count)],
        },
        "sensors": {
            "images": [{"CAM_FRONT": np.zeros((2, 3, 3), dtype=np.uint8)} for _ in range(count)],
            "camera_names": [["CAM_FRONT"] for _ in range(count)],
            "projection": [{"CAM_FRONT": np.eye(4, dtype=np.float32)} for _ in range(count)],
            "image_size": [{"CAM_FRONT": (2, 3)} for _ in range(count)],
            "calibration": [{} for _ in range(count)],
            "lidar": [{} for _ in range(count)],
        },
        "ego": {
            "history": histories,
            "pose": [np.eye(4, dtype=np.float32) for _ in range(count)],
            "status": [None for _ in range(count)],
        },
        "navigation": {"command": [None for _ in range(count)]},
        "features": {},
        "targets": {},
    }


def test_from_model_reuses_only_model_owned_native_transform():
    module = _processor_module()
    transform = object()
    model = SimpleNamespace(native_transform=transform, flavor="nuscenes", checkpoint_role="none")
    processor = module.UniDriveVLAProcessor.from_model(
        {"MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"}}, model
    )
    assert processor.native_transform is transform
    assert processor.flavor == "nuscenes"


def test_history_transform_is_exact_once_truncated_and_never_padded():
    module = _processor_module()
    processor = module.UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"}
    )
    batch = _canonical(
        [
            np.asarray([[1, 0], [2, 0], [3, 0], [4, 0], [99, 0]], dtype=np.float32),
            np.asarray([[2, 1], [3, -1]], dtype=np.float32),
        ]
    )
    native = processor.prepare(batch, training=False)
    assert isinstance(native["hist_traj"], list)
    torch.testing.assert_close(
        native["hist_traj"][0],
        torch.tensor([[-9.0, 0.0], [-7.0, 0.0], [-4.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(
        native["hist_traj"][1], torch.tensor([[-3.0, 1.0], [0.0, 0.0]])
    )
    assert native["hist_traj"][1].shape == (2, 2)


def test_final_nuscenes_history_missing_or_short_fails_with_sample_context():
    module = _processor_module()
    processor = module.UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "released_stage3_overlay"}
    )
    with pytest.raises(ValueError, match="sample-0.*ego_history"):
        processor.prepare(_canonical([None]), training=False)
    with pytest.raises(ValueError, match="sample-0.*four history"):
        processor.prepare(
            _canonical([np.asarray([[1, 0], [2, 0]], dtype=np.float32)]),
            training=False,
        )


def test_official_datacontainers_are_unwrapped_without_touching_tensor_data():
    module = _processor_module()
    tensor = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)

    def transform(_sample, *, training):
        assert training is False
        return {
            "img": DataContainer([[tensor]]),
            "projection_mat": DataContainer([torch.eye(4).unsqueeze(0)]),
            "image_wh": DataContainer([torch.tensor([[3.0, 2.0]])]),
            "img_metas": DataContainer([[{"official": True}]]),
        }

    processor = module.UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"}, native_transform=transform
    )
    native = processor.prepare(
        _canonical([np.zeros((4, 2), dtype=np.float32)]), training=False
    )
    assert native["img"].shape == (1, 2, 3, 3)
    torch.testing.assert_close(native["img"][0], tensor)
    assert native["img_metas"][0]["official"] is True
    assert tensor.shape == (2, 3, 3)


def test_native_transform_fields_must_be_consistent_across_batch_slots():
    module = _processor_module()
    calls = 0

    def transform(_sample, *, training):
        nonlocal calls
        del training
        calls += 1
        result = {"img": torch.zeros(3, 2, 2), "img_metas": {}}
        if calls == 1:
            result["focal"] = torch.tensor([1.0])
        return result

    processor = module.UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"}, native_transform=transform
    )
    with pytest.raises(ValueError, match="focal.*batch slots"):
        processor.prepare(
            _canonical([np.zeros((4, 2)), np.zeros((4, 2))]), training=False
        )


def test_official_image_transform_delays_projection_precision_cast_until_native_output():
    observed = {}

    def loader(raw):
        observed["loader_projection_dtype"] = raw["lidar2img"][0].dtype
        observed["loader_intrinsic_dtype"] = raw["cam_intrinsic"][0].dtype
        raw["img"] = [np.zeros((4, 6, 3), dtype=np.uint8)]
        raw["img_shape"] = [(4, 6, 3)]
        return raw

    def resize(raw):
        observed["resize_projection_dtype"] = raw["lidar2img"][0].dtype
        # Stand in for the official float64 augmentation multiplication.
        augmentation = np.eye(4, dtype=np.float64)
        augmentation[0, 0] = 1.0000001192092896
        raw["lidar2img"] = [augmentation @ raw["lidar2img"][0]]
        return raw

    transform = OfficialUniDriveImageTransform(
        loader=loader,
        resize=resize,
        photometric=None,
        data_aug_conf={
            "H": 4,
            "W": 6,
            "final_dim": (4, 6),
            "resize_lim": (1.0, 1.0),
            "bot_pct_lim": (0.0, 0.0),
            "rand_flip": False,
            "rot_lim": (0.0, 0.0),
            "rot3d_range": (0.0, 0.0),
        },
    )
    projection = np.eye(4, dtype=np.float64)
    projection[0, 3] = 1024.0001220703125
    intrinsic = np.asarray(
        [[1266.417203046554, 0.0, 816.2670197447984],
         [0.0, 1266.417203046554, 491.50706579294757],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    sample = {
        "sensors": {
            "images": {"CAM_FRONT": "front.jpg"},
            "camera_names": ["CAM_FRONT"],
            "projection": {"CAM_FRONT": projection},
            "calibration": {"CAM_FRONT": {"intrinsic": intrinsic}},
        }
    }

    native = transform(sample, training=False)

    assert observed == {
        "loader_projection_dtype": np.dtype(np.float64),
        "loader_intrinsic_dtype": np.dtype(np.float64),
        "resize_projection_dtype": np.dtype(np.float64),
    }
    assert native["projection_mat"].dtype == torch.float32
    expected = (np.diag([1.0000001192092896, 1.0, 1.0, 1.0]) @ projection).astype(
        np.float32
    )
    np.testing.assert_array_equal(native["projection_mat"].numpy()[0], expected)


def _released_stage3_batch():
    batch = _canonical([np.zeros((4, 2), dtype=np.float32)])
    raw_trajectory = np.asarray(
        [
            [0.0, -0.0],
            [0.125, 0.25],
            [-0.5, 1.0],
            [1.25, -2.5],
            [0.03125, 0.0625],
            [-0.125, 0.5],
        ],
        dtype=np.float32,
    )
    raw_mask = np.asarray([1.0, 1.0, 1.0, 1.0, 0.0, -0.0], dtype=np.float32)
    positions = np.cumsum(raw_trajectory, axis=0)
    canonical_trajectory = positions.copy()
    canonical_trajectory[:, 0] = positions[:, 1]
    canonical_trajectory[:, 1] = -positions[:, 0]
    batch["targets"] = {
        "planning": [
            {
                "trajectory": canonical_trajectory,
                "mask": raw_mask.astype(np.bool_),
                "representation": "absolute",
                "coordinate_system": "x_forward_y_left_z_up",
                "interval_seconds": 0.5,
                "source": {
                    "format": "nuscenes_info.gt_ego_fut_trajs",
                    "trajectory": raw_trajectory,
                    "mask": raw_mask,
                    "representation": "offset",
                    "coordinate_system": "x_right_y_forward",
                    "interval_seconds": 0.5,
                },
            }
        ]
    }
    batch["ego"]["status"][0] = np.asarray([1.0, 2.0], dtype=np.float32)
    batch["navigation"]["command"][0] = np.asarray(
        [0.0, 1.0, 0.0], dtype=np.float32
    )
    batch["sensors"]["calibration"][0] = {
        "CAM_FRONT": {"intrinsic": np.diag([1000.0, 1000.0, 1.0])}
    }
    return batch, raw_trajectory, raw_mask

def test_official_image_transform_accepts_carla_memory_frames_without_loader():
    loader_calls = []

    def loader(_raw):
        loader_calls.append(True)
        raise AssertionError("path loader must not receive simulator arrays")

    def resize(raw):
        assert raw["img"][0].dtype == np.float32
        raw["img_shape"] = [raw["img"][0].shape]
        return raw

    transform = OfficialUniDriveImageTransform(
        loader=loader,
        resize=resize,
        photometric=None,
        data_aug_conf={
            "H": 2,
            "W": 3,
            "final_dim": (2, 3),
            "resize_lim": (1.0, 1.0),
            "bot_pct_lim": (0.0, 0.0),
            "rand_flip": False,
            "rot_lim": (0.0, 0.0),
            "rot3d_range": (0.0, 0.0),
        },
    )
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    sample = {
        "sensors": {
            "images": {"CAM_FRONT": image},
            "camera_names": ["CAM_FRONT"],
            "projection": {"CAM_FRONT": np.eye(4)},
        }
    }

    native = transform(sample, training=False)

    assert loader_calls == []
    torch.testing.assert_close(
        native["img"], torch.from_numpy(image.transpose(2, 0, 1)[None]).float()
    )


def test_processor_keeps_official_global_transforms_float64():
    processor = _processor_module().UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"}
    )
    batch = _canonical([np.zeros((4, 2), dtype=np.float32)])
    ego_to_global = np.eye(4, dtype=np.float64)
    ego_to_global[:3, 3] = [123.123456789, -45.987654321, 1.25]
    lidar_to_ego = np.eye(4, dtype=np.float64)
    lidar_to_ego[:3, 3] = [0.943713234, 0.002233781, 1.840230222]
    batch["ego"]["pose"][0] = ego_to_global
    batch["sensors"]["lidar"][0] = {"lidar_to_ego": lidar_to_ego}

    native = processor.prepare(batch, training=False)

    meta = native["img_metas"][0]
    assert meta["T_global"].dtype == np.float64
    assert meta["T_global_inv"].dtype == np.float64
    np.testing.assert_array_equal(meta["T_global"], ego_to_global @ lidar_to_ego)
    np.testing.assert_allclose(
        meta["T_global_inv"], np.linalg.inv(ego_to_global @ lidar_to_ego), rtol=0, atol=0
    )


def test_processor_emits_inference_planning_mask_as_official_gt_only_key():
    processor = _processor_module().UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "none"}
    )
    batch = _canonical([np.zeros((4, 2), dtype=np.float32)])
    batch["targets"] = {
        "planning": [{
            "trajectory": np.zeros((6, 2), dtype=np.float32),
            "mask": np.asarray([1, 1, 1, 0, 0, 0], dtype=np.bool_),
            "representation": "offset",
            "coordinate_system": "x_forward_y_left_z_up",
        }]
    }

    native = processor.prepare(batch, training=False)

    assert "gt_ego_fut_trajs" not in native
    assert "gt_ego_fut_masks" in native
    torch.testing.assert_close(
        native["gt_ego_fut_masks"],
        torch.tensor([[True, True, True, False, False, False]]),
    )


def test_released_stage3_eval_uses_exact_source_and_official_key_surface():
    processor = _processor_module().UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "released_stage3_overlay"}
    )
    batch, raw_trajectory, raw_mask = _released_stage3_batch()

    native = processor.prepare(batch, training=False)

    assert set(native) == {
        "img",
        "projection_mat",
        "image_wh",
        "timestamp",
        "img_metas",
        "ego_status",
        "hist_traj",
        "gt_ego_fut_cmd",
        "gt_ego_fut_trajs",
        "gt_ego_fut_masks",
    }
    assert "focal" not in native
    assert native["gt_ego_fut_trajs"].shape == (1, 6, 2)
    assert native["gt_ego_fut_masks"].shape == (1, 6)
    assert native["gt_ego_fut_trajs"].dtype == torch.float32
    assert native["gt_ego_fut_masks"].dtype == torch.float32
    assert native["gt_ego_fut_trajs"][0].cpu().numpy().tobytes() == (
        raw_trajectory.tobytes()
    )
    assert native["gt_ego_fut_masks"][0].cpu().numpy().tobytes() == raw_mask.tobytes()


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_source",
        "wrong_format",
        "wrong_trajectory_dtype",
        "wrong_mask_dtype",
        "wrong_trajectory_shape",
        "wrong_mask_shape",
        "wrong_representation",
        "wrong_coordinate_system",
        "wrong_interval",
        "stale_canonical_trajectory",
        "stale_canonical_mask",
    ],
)
def test_released_stage3_eval_rejects_missing_invalid_or_stale_source(mutation):
    processor = _processor_module().UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "released_stage3_overlay"}
    )
    batch, _raw_trajectory, _raw_mask = _released_stage3_batch()
    batch = deepcopy(batch)
    planning = batch["targets"]["planning"][0]
    source = planning["source"]
    if mutation == "missing_source":
        planning.pop("source")
    elif mutation == "wrong_format":
        source["format"] = "other"
    elif mutation == "wrong_trajectory_dtype":
        source["trajectory"] = source["trajectory"].astype(np.float64)
    elif mutation == "wrong_mask_dtype":
        source["mask"] = source["mask"].astype(np.bool_)
    elif mutation == "wrong_trajectory_shape":
        source["trajectory"] = source["trajectory"][:-1]
    elif mutation == "wrong_mask_shape":
        source["mask"] = source["mask"][:-1]
    elif mutation == "wrong_representation":
        source["representation"] = "absolute"
    elif mutation == "wrong_coordinate_system":
        source["coordinate_system"] = "x_forward_y_left_z_up"
    elif mutation == "wrong_interval":
        source["interval_seconds"] = 1.0
    elif mutation == "stale_canonical_trajectory":
        planning["trajectory"][0, 0] += np.float32(1.0)
    elif mutation == "stale_canonical_mask":
        planning["mask"][0] = False
    else:
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match="lossless planning source"):
        processor.prepare(batch, training=False)


def test_model_strips_wrapper_temporal_metadata_before_official_forward():
    class Native(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.received = None

        def forward(self, **kwargs):
            self.received = kwargs
            return [{}]

    native_model = Native()
    model = _entry().UniDriveVLAModel(
        {
            "RUN": {"MODE": "inference"},
            "DATA": {"NAME": "NuScenesDataset", "TASKS": {"planning": {}}},
            "MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"},
        },
        native_model=native_model,
        official_config={},
        native_transform=object(),
        configured_num_gpus=None,
        runtime_num_gpus=1,
    )
    model.eval()
    batch = {
        "img": torch.zeros(1, 1, 3, 2, 2),
        "img_metas": [{
            "T_global": np.eye(4),
            "T_global_inv": np.eye(4),
            "timestamp": 1.0,
            "_cwmdrivevla_temporal": {
                "scene_token": "scene-1",
                "token": "sample-1",
                "prev_token": "",
                "next_token": "sample-2",
                "timestamp": 1.0,
            },
        }],
    }

    model(batch)

    assert native_model.received is not None
    assert native_model.received["return_loss"] is False
    assert native_model.received["rescale"] is True
    assert set(native_model.received["img_metas"][0]) == {
        "T_global", "T_global_inv", "timestamp"
    }


def test_prediction_decode_validates_batch_lengths_nesting_and_task_payloads():
    native_model = torch.nn.Linear(1, 1)
    model = _entry().UniDriveVLAModel(
        {
            "RUN": {"MODE": "inference"},
            "DATA": {"NAME": "NuScenesDataset", "TASKS": {"planning": {}}},
            "MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"},
        },
        native_model=native_model,
        official_config={},
        native_transform=object(),
        configured_num_gpus=None,
        runtime_num_gpus=1,
    )
    canonical = _canonical([np.zeros((4, 2)), np.zeros((4, 2))])
    native_batch = {
        "img_metas": [
            {"T_global": np.eye(4), "scene_token": "a", "timestamp": 0.0},
            {"T_global": np.eye(4), "scene_token": "b", "timestamp": 0.0},
        ]
    }
    outputs = [
        {"img_bbox": {"final_planning": np.asarray([[1, 2], [3, 4]])}},
        {"img_bbox": {"final_planning": np.asarray([[5, 6], [7, 8]])}},
    ]
    predictions = model.get_predictions(outputs, native_batch, canonical)
    assert len(predictions) == 2
    np.testing.assert_array_equal(
        predictions[1]["planning"]["trajectory"], np.asarray([[6, -5], [8, -7]], dtype=np.float32)
    )
    assert predictions[1]["planning"]["coordinate_system"] == "x_forward_y_left_z_up"
    np.testing.assert_array_equal(outputs[1]["img_bbox"]["final_planning"], [[5, 6], [7, 8]])
    assert predictions[0]["planning"]["representation"] == "absolute"
    with pytest.raises(ValueError, match="outputs=1.*metas=2.*samples=2"):
        model.get_predictions(outputs[:1], native_batch, canonical)
    with pytest.raises(TypeError, match="mixed.*nesting"):
        model.get_predictions([outputs[0], outputs[1]["img_bbox"]], native_batch, canonical)
    with pytest.raises(TypeError, match="img_bbox"):
        model.get_predictions(
            [outputs[0]["img_bbox"], outputs[1]["img_bbox"]],
            native_batch,
            canonical,
        )
