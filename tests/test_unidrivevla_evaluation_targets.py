from __future__ import annotations

import importlib

import numpy as np

from cwmdrivevla.datasets.tasks.map import MapTask
from cwmdrivevla.datasets.tasks.motion import MotionTask
from cwmdrivevla.evaluation.ground_truth import DatasetGroundTruthProvider
from cwmdrivevla.evaluation.nuscenes.map import _average_precision
from cwmdrivevla.models.unidrivevla.output_adapter import UniDriveVLAOutputAdapter


def _info_record() -> dict[str, object]:
    future = np.zeros((4, 3, 2), dtype=np.float32)
    future[0] = [[1.0, 0.0], [1.0, 1.0], [9.0, 9.0]]
    future[1] = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    future[2] = [[-1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]
    return {
        "token": "sample-1",
        "scene_token": "scene-1",
        "timestamp": 1_000_000,
        "lidar2ego_translation": [0.0, 0.0, 0.0],
        "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
        "ego2global_translation": [10.0, 20.0, 0.0],
        "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
        "gt_boxes": np.asarray(
            [
                [1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [2.0, 3.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [3.0, 4.0, 0.0, 1.0, 1.0, 1.8, 0.0],
                [4.0, 5.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        "gt_names": np.asarray(["car", "truck", "pedestrian", "barrier"]),
        "gt_velocity": np.zeros((4, 2), dtype=np.float32),
        "valid_flag": np.ones(4, dtype=np.bool_),
        "gt_agent_fut_trajs": future,
        "gt_agent_fut_masks": np.asarray(
            [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]], dtype=np.float32
        ),
        "map_annos": {
            0: [np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)],
            1: [np.asarray([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32)],
        },
    }


def test_info_reader_exposes_official_map_and_motion_evaluation_targets(monkeypatch):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([_info_record()], {}),
    )
    reader = module.NuScenesInfoReader(
        "unidrive_info", {"ANN_FILE": "infos.pkl", "INTERVAL_SECONDS": 0.5}
    )

    fields = reader.get(0, {"map_annotation", "motion_annotation"})
    map_target = MapTask.build(fields, {})
    motion_target = MotionTask.build(fields, {})

    assert map_target["coordinate_system"] == "ego_x_forward_y_left"
    provider = DatasetGroundTruthProvider(
        [{"meta": {"sample_id": "sample-1"}, "targets": {"motion": motion_target}}]
    )
    evaluation = provider.get("sample-1", "motion")
    assert evaluation["coordinate_system"] == "nuscenes_motion_official"
    assert evaluation["translation_coordinate_system"] == "global_nuscenes"
    assert evaluation["trajectory_coordinate_system"] == "nuscenes_lidar"
    assert evaluation["representation"] == "absolute"
    assert evaluation["interval_seconds"] == 0.5
    assert evaluation["labels"] == ["car", "car", "pedestrian"]
    np.testing.assert_allclose(
        evaluation["translations"],
        [[11.0, 22.0, 0.0], [12.0, 23.0, 0.0], [13.0, 24.0, 0.0]],
    )
    assert [trajectory.shape for trajectory in evaluation["trajectories"]] == [
        (2, 2),
        (3, 2),
        (1, 2),
    ]
    np.testing.assert_allclose(
        evaluation["trajectories"][0], [[2.0, 2.0], [3.0, 3.0]]
    )


def test_output_adapter_uses_official_motion_class_mapping():
    adapter = UniDriveVLAOutputAdapter(tasks=("motion",), motion_threshold=0.2)
    item = {
        "img_bbox": {
            "boxes_3d": np.asarray(
                [
                    [0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                    [1.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                    [45.0, 0.0, 0.0, 2.0, 1.0, 1.5, 0.0],
                    [3.0, 0.0, 0.0, 1.0, 1.0, 1.8, 0.0],
                    [49.5, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                ],
                dtype=np.float32,
            ),
            "scores_3d": np.asarray([0.9, 0.8, 0.7, 0.6, 0.95], dtype=np.float32),
            "labels_3d": np.asarray([0, 1, 7, 8, 0], dtype=np.int64),
            "trajs_3d": np.zeros((5, 2, 3, 2), dtype=np.float32),
        }
    }

    transform = np.eye(4, dtype=np.float64)
    transform[:2, 3] = [10.0, 20.0]
    lidar_to_ego = np.eye(4, dtype=np.float64)
    lidar_to_ego[0, 3] = 1.0
    result = adapter.decode(
        item,
        {
            "meta": {"sample_id": "sample-1"},
            "sensors": {"lidar": {"lidar_to_ego": lidar_to_ego}},
        },
        {"T_global": transform},
    )

    assert result["motion"]["labels"] == ["car", "car", "car", "pedestrian"]
    assert result["motion"]["coordinate_system"] == "nuscenes_motion_official"
    assert result["motion"]["translation_coordinate_system"] == "global_nuscenes"
    assert result["motion"]["trajectory_coordinate_system"] == "nuscenes_lidar"
    np.testing.assert_allclose(result["motion"]["translations"][0], [10.0, 20.0, 0.0])
    np.testing.assert_allclose(result["motion"]["trajectories"], 0.0)


def test_motion_ground_truth_applies_official_ego_range(monkeypatch):
    module = importlib.import_module("cwmdrivevla.datasets.nuscenes.readers.info")
    record = _info_record()
    record["lidar2ego_translation"] = [1.0, 0.0, 0.0]
    record["gt_boxes"] = np.asarray(
        [[49.5, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]], dtype=np.float32
    )
    record["gt_names"] = np.asarray(["car"])
    record["gt_velocity"] = np.zeros((1, 2), dtype=np.float32)
    record["valid_flag"] = np.ones(1, dtype=np.bool_)
    record["gt_agent_fut_trajs"] = np.zeros((1, 3, 2), dtype=np.float32)
    record["gt_agent_fut_masks"] = np.ones((1, 3), dtype=np.float32)
    monkeypatch.setattr(
        module,
        "load_records",
        lambda _path, *, return_metadata: ([record], {}),
    )
    reader = module.NuScenesInfoReader("unidrive_info", {"ANN_FILE": "infos.pkl"})

    motion = MotionTask.build(reader.get(0, {"motion_annotation"}), {})

    assert motion["evaluation"]["labels"] == []


def test_map_average_precision_uses_official_numpy_tie_order():
    # UniDriveVLA's official evaluator uses np.argsort(-scores).  NumPy's
    # default ordering of equal values is not required to match Python's
    # stable ordering; reproducing it matters for quantized confidences.
    outcomes = [
        (0.0, False),
        (0.0, False),
        (1.0, True),
        (1.0, False),
    ]

    assert _average_precision(outcomes, count=1) == 0.5
