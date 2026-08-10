"""Shared implementation helpers for waymo readers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_records
from ...tasks.utils import array, first
from ..splits import official_split

WAYMO_CAMERA_ORDER = (
    "front",
    "front_left",
    "front_right",
    "back",
    "back_left",
    "back_right",
    "left",
    "right",
)

def _canonical_fields(raw, token, required_fields, config, sensor_root, source="autovla_json"):
    required = set(required_fields)
    command = first(raw, "instruction", "driving_command", "command")
    history = first(raw, "his_trajectory", "history_trajectory")
    result = {
        "sample_id": str(token),
        "scene_id": first(raw, "scene_id", "segment_id", "context_name"),
        "timestamp": first(raw, "timestamp"),
        "source": source,
        "coordinate_system": "x_forward_y_left_heading_ccw",
    }
    if "images" in required:
        images = _image_paths(raw, sensor_root)
        result.update(images=images, camera_names=[name for name in WAYMO_CAMERA_ORDER if name in images])
    if "ego_status" in required:
        result["ego_status"] = {
            "velocity": first(raw, "velocity", default=[]),
            "acceleration": first(raw, "acceleration", default=[]),
            "history_action": first(raw, "his_ego_action", "history_action"),
        }
    if "ego_history" in required:
        result["ego_history"] = None if history is None else array(history, np.float32)
    if "navigation_command" in required:
        result["navigation_command"] = command
    if "planning_annotation" in required:
        trajectory = first(raw, "gt_trajectory", "trajectory", "future_trajectory")
        if trajectory is None:
            raise MissingDataError(f"Waymo sample {token} has no ground-truth planning trajectory")
        model_frequency = float(config.get("MODEL_FREQ", 2.0))
        result["planning_annotation"] = {
            "trajectory": array(trajectory, np.float32),
            "mask": first(raw, "future_mask", "trajectory_mask"),
            "history": None if history is None else array(history, np.float32),
            "command": command,
            "interval_seconds": float(config.get("INTERVAL_SECONDS", 1.0 / model_frequency)),
            "coordinate_system": "x_forward_y_left_heading_ccw",
            "representation": "absolute",
            "preference_trajectories": first(raw, "preference_trajectories", default=[]),
            "preference_scores": first(raw, "preference_scores", default=[]),
        }
    if "language_annotation" in required:
        result["language_annotation"] = {
            "instruction": command,
            "reasoning": first(raw, "cot_output", "cot", "reasoning"),
            "answer": first(raw, "answer", "response"),
            "conversation": first(raw, "conversation", "conversations", "messages"),
            "future_action": first(raw, "fut_ego_action", "future_action"),
        }
    return result

def _image_paths(raw, sensor_root):
    result = {}
    for camera in WAYMO_CAMERA_ORDER:
        values = first(raw, f"{camera}_camera_paths", f"{camera}_camera", camera)
        if values is None:
            continue
        if not isinstance(values, (list, tuple)):
            values = [values]
        paths = []
        for value in values:
            path = Path(str(value))
            if sensor_root is not None and not path.is_absolute():
                path = sensor_root / path
            paths.append(path.as_posix())
        result[camera] = paths
    return result

def _frame_to_record(frame, config, *, token=None, frame_loader=None):
    past = frame.past_states
    future = frame.future_states
    ratio = max(int(float(config.get("RAW_TRAJECTORY_FREQ", 4)) / float(config.get("MODEL_FREQ", 2))), 1)
    past_x, past_y = _sequence(past, "pos_x"), _sequence(past, "pos_y")
    future_x, future_y = _sequence(future, "pos_x"), _sequence(future, "pos_y")
    split = official_split(config.get("DATASET_SPLIT", config.get("SPLIT", "training")))
    if split == "test" and token is not None and frame_loader is not None:
        trajectory = _reconstruct_test_trajectory(token, frame, frame_loader, ratio)
        selected_x, selected_y = trajectory[:, 0], trajectory[:, 1]
    else:
        selected_x, selected_y = future_x[1::ratio], future_y[1::ratio]
        trajectory = np.stack(
            [selected_x, selected_y, _calculate_heading(selected_x, selected_y)], axis=-1
        ) if len(selected_x) else np.empty((0, 3), dtype=np.float32)
    intent = {0: "unknown", 1: "go straight", 2: "go left", 3: "go right"}.get(int(frame.intent), "unknown")
    preferences, scores = [], []
    for value in list(getattr(frame, "preference_trajectories", []) or []):
        score = float(value.preference_score)
        if score < 0:
            continue
        preferences.append(np.stack([_sequence(value, "pos_x"), _sequence(value, "pos_y")], axis=-1).tolist())
        scores.append(score)
    velocity_x, velocity_y = _sequence(past, "vel_x"), _sequence(past, "vel_y")
    acceleration_x, acceleration_y = _sequence(past, "accel_x"), _sequence(past, "accel_y")
    history_positions = np.stack([past_x[1::ratio], past_y[1::ratio]], axis=-1)
    history_velocity = np.stack([velocity_x[3::ratio], velocity_y[3::ratio]], axis=-1)
    history_action = _get_action_instruction(history_positions, history_velocity)
    if split == "test":
        future_action = "unknown"
    else:
        future_positions = np.stack([selected_x, selected_y], axis=-1)
        if len(future_positions) >= 2:
            future_velocity = np.diff(future_positions, axis=0) * float(config.get("RAW_TRAJECTORY_FREQ", 4))
            future_velocity = np.concatenate([future_velocity, future_velocity[-1:]], axis=0)
            action_velocity = future_velocity[1:13:ratio]
            if not len(action_velocity):
                action_velocity = future_velocity[-1:]
            future_action = _get_action_instruction(future_positions, action_velocity)
        else:
            future_action = "unknown"
    return {
        "velocity": [float(velocity_x[-1]), float(velocity_y[-1])],
        "acceleration": [float(acceleration_x[-1]), float(acceleration_y[-1])],
        "instruction": intent,
        "his_trajectory": history_positions,
        "his_ego_action": history_action,
        "gt_trajectory": trajectory,
        "preference_trajectories": preferences,
        "preference_scores": scores,
        "fut_ego_action": future_action,
    }

def _reconstruct_test_trajectory(token, frame, frame_loader, ratio):
    try:
        base, number = str(token).rsplit("-", 1)
        frame_35 = frame_loader(f"{base}-{int(number) + 35:03d}")
        frame_50 = frame_loader(f"{base}-{int(number) + 50:03d}")
    except (ValueError, MissingDataError) as exc:
        raise MissingDataError(
            f"Waymo test sample {token} needs the official +35 and +50 frames"
        ) from exc
    history = np.stack([_sequence(frame.past_states, "pos_x"), _sequence(frame.past_states, "pos_y")], axis=-1)
    history_35 = np.stack([_sequence(frame_35.past_states, "pos_x"), _sequence(frame_35.past_states, "pos_y")], axis=-1)
    history_50 = np.stack([_sequence(frame_50.past_states, "pos_x"), _sequence(frame_50.past_states, "pos_y")], axis=-1)
    history_50_in_35 = _transform_trajectory(history_50[-8:-6], history_35[-2:], history_50)
    history_35_full = np.vstack([history_35, history_50_in_35[-6:]])
    history_35_in_base = _transform_trajectory(history_35_full[:2], history[-2:], history_35_full)
    x, y = history_35_in_base[2:, 0], history_35_in_base[2:, 1]
    return np.stack([x[1::ratio], y[1::ratio], _calculate_heading(x, y)[1::ratio]], axis=-1).astype(np.float32)

def _transform_trajectory(source_points, target_points, trajectory):
    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)
    if source_points.shape != (2, 2) or target_points.shape != (2, 2):
        raise MissingDataError("Waymo test trajectory reconstruction needs two alignment poses")
    source_mean = source_points.mean(axis=0)
    target_mean = target_points.mean(axis=0)
    u, _, vt = np.linalg.svd((source_points - source_mean).T @ (target_points - target_mean))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = target_mean - rotation @ source_mean
    return (rotation @ np.asarray(trajectory, dtype=np.float64).T).T + translation

def _get_action_instruction(trajectory, velocity):
    trajectory = np.asarray(trajectory, dtype=np.float32)
    velocity = np.asarray(velocity, dtype=np.float32)
    if not len(trajectory) or not len(velocity):
        return "unknown"
    speeds = np.linalg.norm(velocity, axis=1)
    current_speed, final_speed = float(speeds[0]), float(speeds[-1])
    if current_speed < 0.3 and final_speed < 0.3:
        speed = "stop"
    elif final_speed < 0.3:
        speed = "a deceleration to zero"
    elif abs(final_speed - current_speed) < 0.8:
        speed = "a constant speed"
    elif final_speed > current_speed:
        speed = "a quick acceleration" if final_speed > 2 * current_speed else "an acceleration"
    else:
        speed = "a quick deceleration" if current_speed > 2 * final_speed else "a deceleration"
    if speed == "stop":
        return "STOP"
    final_lateral = float(trajectory[-1, 1])
    if np.all(np.abs(trajectory[:, 1]) < 2.0):
        behavior = "move forward"
    elif final_lateral > 0:
        behavior = "turn left" if abs(final_lateral) > 4.0 else "change lane to left"
    elif final_lateral < 0:
        behavior = "turn right" if abs(final_lateral) > 4.0 else "change lane to right"
    else:
        behavior = "move forward"
    return f"{behavior} with {speed}"

def _sequence(value, name):
    return np.asarray(list(getattr(value, name)), dtype=np.float32)

def _calculate_heading(x, y, static_threshold=0.07):
    points = np.stack([np.concatenate([[0.0], x]), np.concatenate([[0.0], y])], axis=-1)
    differences = np.diff(points, axis=0)
    distance = np.linalg.norm(differences, axis=-1)
    headings = np.arctan2(differences[:, 1], differences[:, 0] + 1e-4)
    moving = np.flatnonzero(distance >= static_threshold)
    for index in np.flatnonzero(distance < static_threshold):
        if not len(moving):
            headings[index] = 0.0
        else:
            headings[index] = headings[moving[np.argmin(np.abs(moving - index))]]
    return headings.astype(np.float32)
