"""Coordinate transforms shared by all physical datasets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def quaternion_wxyz(value: Any) -> np.ndarray:
    """Normalize common quaternion containers to a unit ``[w, x, y, z]`` array."""

    if isinstance(value, Mapping):
        if all(key in value for key in ("w", "x", "y", "z")):
            array = np.asarray([value["w"], value["x"], value["y"], value["z"]], dtype=np.float64)
        elif "rotation" in value:
            return quaternion_wxyz(value["rotation"])
        else:
            raise ValueError("Quaternion mapping must contain w/x/y/z")
    elif hasattr(value, "elements"):
        array = np.asarray(value.elements, dtype=np.float64)
    elif isinstance(value, (Sequence, np.ndarray)):
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    else:
        raise TypeError(f"Unsupported quaternion type: {type(value).__name__}")
    if array.size != 4:
        raise ValueError(f"Quaternion must have four values, got shape {array.shape}")
    magnitude_squared = float(np.dot(array, array))
    if magnitude_squared <= 1e-24:
        raise ValueError("Quaternion norm must be positive")
    # Match pyquaternion's normalization semantics used by the official
    # nuScenes pipelines.  Re-normalizing an already-unit quaternion changes a
    # few float64 bits and is enough to perturb BF16 model outputs.
    if abs(1.0 - magnitude_squared) >= 1e-14:
        array = array / np.sqrt(magnitude_squared)
    return array


def quaternion_to_rotation_matrix(value: Any) -> np.ndarray:
    """Convert a nuScenes-style WXYZ quaternion to a 3x3 rotation matrix."""

    w, x, y, z = quaternion_wxyz(value)
    q_matrix = np.asarray(
        [
            [w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w],
        ],
        dtype=np.float64,
    )
    q_bar_matrix = np.asarray(
        [
            [w, -x, -y, -z],
            [x, w, z, -y],
            [y, -z, w, x],
            [z, y, -x, w],
        ],
        dtype=np.float64,
    )
    return np.dot(q_matrix, q_bar_matrix.conj().transpose())[1:, 1:]


def quaternion_yaw(value: Any) -> float:
    rotation = quaternion_to_rotation_matrix(value)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def quaternion_intrinsic_yaw(value: Any) -> float:
    """Match ``pyquaternion.Quaternion.yaw_pitch_roll[0]`` used by NAVSIM."""

    w, x, y, z = quaternion_wxyz(value)
    return float(np.arctan2(2 * (w * z - x * y), 1 - 2 * (y * y + z * z)))


def pose_matrix(translation: Any, rotation: Any) -> np.ndarray:
    """Build a homogeneous transform mapping local coordinates to parent coordinates."""

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quaternion_to_rotation_matrix(rotation)
    vector = np.asarray(translation, dtype=np.float64).reshape(-1)
    if vector.size < 3:
        raise ValueError("Pose translation must contain at least three values")
    matrix[:3, 3] = vector[:3]
    return matrix


def invert_transform(matrix: Any) -> np.ndarray:
    """Invert a rigid 4x4 transform without a generic matrix inverse."""

    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"Rigid transform must be 4x4, got {transform.shape}")
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def transform_points(points: Any, matrix: Any) -> np.ndarray:
    """Transform Nx2/Nx3 points while preserving extra feature columns."""

    values = np.asarray(points)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"Points must have shape (N, >=2), got {values.shape}")
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"Transform must be 4x4, got {transform.shape}")
    xyz = np.zeros((values.shape[0], 3), dtype=np.float64)
    xyz[:, : min(3, values.shape[1])] = values[:, : min(3, values.shape[1])]
    homogeneous = np.concatenate([xyz, np.ones((len(values), 1), dtype=np.float64)], axis=1)
    transformed = (transform @ homogeneous.T).T[:, :3]
    if values.shape[1] > 3:
        transformed = np.concatenate([transformed, values[:, 3:]], axis=1)
    return transformed.astype(np.result_type(values.dtype, np.float32), copy=False)


def relative_pose(origin_translation: Any, origin_rotation: Any, translation: Any, rotation: Any) -> np.ndarray:
    """Return ``translation/rotation`` expressed in an origin ego frame as x/y/z/yaw."""

    origin = pose_matrix(origin_translation, origin_rotation)
    target = pose_matrix(translation, rotation)
    relative = invert_transform(origin) @ target
    return np.asarray(
        [relative[0, 3], relative[1, 3], relative[2, 3], np.arctan2(relative[1, 0], relative[0, 0])],
        dtype=np.float32,
    )


def wrap_angle(angle: Any) -> Any:
    """Wrap radians to the half-open interval ``[-pi, pi)``."""

    values = np.asarray(angle)
    wrapped = (values + np.pi) % (2 * np.pi) - np.pi
    if np.isscalar(angle):
        return float(wrapped)
    return wrapped
