from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from cwmdrivevla.datasets.errors import DatasetConfigError
from cwmdrivevla.datasets.nuscenes.readers._shared import _info_planning
from cwmdrivevla.datasets.tasks.planning import PlanningTask
from cwmdrivevla.datasets.transforms.trajectory import (
    RandomTrajectoryJitter,
    convert_trajectory_xy,
)


def _official_future() -> tuple[np.ndarray, np.ndarray]:
    trajectory = np.asarray(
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
    mask = np.asarray([1.0, 1.0, 1.0, 1.0, 0.0, -0.0], dtype=np.float32)
    return trajectory, mask


def _planning_annotation() -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    trajectory, mask = _official_future()
    planning = _info_planning(
        {
            "gt_ego_fut_trajs": trajectory,
            "gt_ego_fut_masks": mask,
            "gt_ego_fut_cmd": np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
        },
        {"INTERVAL_SECONDS": 0.5},
    )
    assert planning is not None
    return planning, trajectory, mask


def test_info_planning_preserves_official_float32_source_bytes():
    planning, trajectory, mask = _planning_annotation()

    source = planning["source"]
    assert source["format"] == "nuscenes_info.gt_ego_fut_trajs"
    assert source["representation"] == "offset"
    assert source["coordinate_system"] == "x_right_y_forward"
    assert source["interval_seconds"] == 0.5
    assert source["trajectory"].dtype == np.float32
    assert source["mask"].dtype == np.float32
    assert source["trajectory"].shape == (6, 2)
    assert source["mask"].shape == (6,)
    assert source["trajectory"].tobytes() == trajectory.tobytes()
    assert source["mask"].tobytes() == mask.tobytes()
    assert planning["trajectory"].dtype == np.float32
    assert planning["mask"].dtype == np.bool_
    assert planning["representation"] == "absolute"
    assert planning["coordinate_system"] == "x_forward_y_left_z_up"


def _reader(monkeypatch, config: dict[str, object]):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    trajectory, mask = _official_future()
    primary = {
        "token": "sample-1",
        "scene_token": "scene-1",
        "timestamp": 1_000_000,
        "cams": {"CAM_FRONT": {"data_path": "primary.jpg"}},
        "gt_ego_fut_trajs": trajectory,
        "gt_ego_fut_masks": mask,
        "gt_ego_his_trajs": np.full((4, 2), -1.0, dtype=np.float32),
        "ego_status": np.asarray([1.0, 2.0], dtype=np.float32),
    }
    context = {
        "token": "sample-1",
        "cams": {"CAM_FRONT": {"data_path": "wrong-context.jpg"}},
        "gt_ego_fut_trajs": np.full((6, 2), 99.0, dtype=np.float32),
        "gt_ego_fut_masks": np.zeros(6, dtype=np.float32),
        "gt_ego_his_trajs": np.arange(8, dtype=np.float32).reshape(4, 2),
        "ego_status": np.asarray([99.0, 99.0], dtype=np.float32),
    }
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([primary], {"version": "v1.0-trainval"}),
    )
    monkeypatch.setattr(module, "_load_context_by_id", lambda _path: {"sample-1": context})
    reader = module.NuScenesInfoReader(
        "unidrive_info",
        {"ANN_FILE": "primary.pkl", "CONTEXT_CACHE": "context.pkl", **config},
    )
    return reader, primary, context


def test_selective_context_overlay_only_replaces_requested_history(monkeypatch):
    reader, primary, context = _reader(
        monkeypatch, {"CONTEXT_FIELDS": ["gt_ego_his_trajs"]}
    )

    merged = reader._merge_context(
        primary,
        "sample-1",
        {"ego_history", "planning_annotation", "ego_status"},
    )

    assert merged["cams"] is primary["cams"]
    assert merged["gt_ego_fut_trajs"] is primary["gt_ego_fut_trajs"]
    assert merged["gt_ego_fut_masks"] is primary["gt_ego_fut_masks"]
    assert merged["ego_status"] is primary["ego_status"]
    assert merged["gt_ego_his_trajs"] is context["gt_ego_his_trajs"]


def test_selective_context_overlay_does_not_delete_missing_primary_values(monkeypatch):
    reader, primary, context = _reader(
        monkeypatch, {"CONTEXT_FIELDS": ["gt_ego_his_trajs", "missing_optional"]}
    )
    context.pop("missing_optional", None)

    merged = reader._merge_context(primary, "sample-1", {"ego_history"})

    assert "missing_optional" not in merged
    assert merged["gt_ego_his_trajs"] is context["gt_ego_his_trajs"]


def test_context_overlay_without_field_projection_retains_legacy_behavior(monkeypatch):
    reader, primary, context = _reader(monkeypatch, {})

    merged = reader._merge_context(primary, "sample-1", {"ego_history"})

    assert merged["cams"] is context["cams"]
    assert merged["gt_ego_fut_trajs"] is context["gt_ego_fut_trajs"]
    assert merged["ego_status"] is context["ego_status"]


def test_info_reader_resolves_converter_prefixed_paths_against_raw_root(
    monkeypatch, tmp_path
):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    (tmp_path / "v1.0-trainval").mkdir()
    record = {
        "token": "sample-1",
        "scene_token": "scene-1",
        "cams": {
            "CAM_FRONT": {
                "data_path": "data/nuscenes/samples/CAM_FRONT/image.jpg",
                "sensor2lidar_rotation": np.eye(3),
                "sensor2lidar_translation": np.zeros(3),
                "cam_intrinsic": np.eye(3),
            }
        },
        "lidar_path": "data/nuscenes/samples/LIDAR_TOP/points.bin",
    }
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([record], {}),
    )
    reader = module.NuScenesInfoReader(
        "unidrive_info",
        {"ANN_FILE": "infos.pkl", "ROOT": str(tmp_path)},
    )

    fields = reader.get(0, {"images", "lidar"})

    assert fields["images"]["CAM_FRONT"] == (
        tmp_path / "samples" / "CAM_FRONT" / "image.jpg"
    ).as_posix()
    assert fields["lidar"]["path"] == (
        tmp_path / "samples" / "LIDAR_TOP" / "points.bin"
    ).as_posix()


@pytest.mark.parametrize(
    "context_fields",
    ["gt_ego_his_trajs", [""], [1], ["gt_ego_his_trajs", None]],
)
def test_context_field_projection_rejects_malformed_configuration(
    monkeypatch, context_fields
):
    with pytest.raises(DatasetConfigError, match="CONTEXT_FIELDS"):
        _reader(monkeypatch, {"CONTEXT_FIELDS": context_fields})


def test_planning_task_keeps_source_only_without_resampling():
    planning, trajectory, mask = _planning_annotation()

    target = PlanningTask.build(
        {"planning_annotation": planning},
        {"FUTURE_STEPS": 6, "INTERVAL_SECONDS": 0.5},
    )

    assert target["source"] is not planning["source"]
    assert target["source"]["trajectory"] is not planning["source"]["trajectory"]
    assert target["source"]["mask"] is not planning["source"]["mask"]
    assert target["source"]["trajectory"].tobytes() == trajectory.tobytes()
    assert target["source"]["mask"].tobytes() == mask.tobytes()


def test_planning_task_drops_source_when_horizon_is_resampled():
    planning, _trajectory, _mask = _planning_annotation()

    target = PlanningTask.build(
        {"planning_annotation": planning},
        {"FUTURE_STEPS": 3, "INTERVAL_SECONDS": 1.0},
    )

    assert "source" not in target


def test_jitter_removes_lossless_source_after_numeric_mutation():
    planning, _trajectory, _mask = _planning_annotation()
    target = PlanningTask.build(
        {"planning_annotation": planning},
        {"FUTURE_STEPS": 6, "INTERVAL_SECONDS": 0.5},
    )
    sample = {"targets": {"planning": target}}

    result = RandomTrajectoryJitter(std=0.1, probability=1.0, seed=7)(sample)

    assert "source" not in result["targets"]["planning"]
    assert "source" in sample["targets"]["planning"]


def test_noop_jitter_retains_lossless_source():
    planning, _trajectory, _mask = _planning_annotation()
    target = PlanningTask.build(
        {"planning_annotation": planning},
        {"FUTURE_STEPS": 6, "INTERVAL_SECONDS": 0.5},
    )

    result = RandomTrajectoryJitter(std=0.0, probability=1.0, seed=7)(
        {"targets": {"planning": target}}
    )

    assert "source" in result["targets"]["planning"]


def test_identity_conversion_preserves_float32_payload_and_signed_zero_bytes():
    value = np.asarray(
        [[0.0, -0.0], [-0.0, 0.0], [1.25, -2.5]], dtype=np.float32
    )

    converted = convert_trajectory_xy(
        value,
        source_coordinate_system="x_right_y_forward",
        source_representation="offset",
        target_coordinate_system="x_right_y_forward",
        target_representation="offset",
    )

    assert converted.dtype == torch.float32
    assert converted.cpu().numpy().tobytes() == value.tobytes()
