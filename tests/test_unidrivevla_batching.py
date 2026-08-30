from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch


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


def test_prediction_decode_validates_batch_lengths_nesting_and_task_payloads():
    native_model = torch.nn.Linear(1, 1)
    model = _entry().UniDriveVLAModel(
        {
            "RUN": {"MODE": "inference"},
            "MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"},
            "TASKS": {"planning": {}},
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
        predictions[1]["planning"]["trajectory"], np.asarray([[5, 6], [7, 8]], dtype=np.float32)
    )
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
