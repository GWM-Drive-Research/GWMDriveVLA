"""Image paths, loading, and point projection helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..errors import MissingDataError, MissingDependencyError


def load_image(path: str | Path, *, mode: str = "RGB") -> Any:
    source = Path(path)
    if not source.is_file():
        raise MissingDataError(f"Image file does not exist: {source}")
    try:
        from PIL import Image
    except ImportError as exc:
        raise MissingDependencyError("Pillow is required when Dataset image decoding is enabled") from exc
    with Image.open(source) as image:
        return image.convert(mode).copy()


def project_sparse_depth(
    points: Any,
    projection: Any,
    image_size: tuple[int, int] | list[int],
    *,
    max_depth: float = 60.0,
    min_depth: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points and keep the nearest positive depth at each pixel."""

    cloud = np.asarray(points, dtype=np.float32)
    matrix = np.asarray(projection, dtype=np.float64)
    if cloud.ndim != 2 or cloud.shape[1] < 3:
        raise ValueError(f"Point cloud must have shape (N, >=3), got {cloud.shape}")
    if matrix.shape not in {(3, 4), (4, 4)}:
        raise ValueError(f"Projection must be 3x4 or 4x4, got {matrix.shape}")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_size must contain positive height and width")
    homogeneous = np.concatenate([cloud[:, :3], np.ones((len(cloud), 1), dtype=np.float32)], axis=1)
    projected = (matrix @ homogeneous.T).T
    depth_values = projected[:, 2]
    valid = np.isfinite(projected).all(axis=1) & (depth_values >= min_depth) & (depth_values <= max_depth)
    u = np.rint(projected[:, 0] / np.maximum(depth_values, 1e-12)).astype(np.int64)
    v = np.rint(projected[:, 1] / np.maximum(depth_values, 1e-12)).astype(np.int64)
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    depth = np.full((height, width), -1.0, dtype=np.float32)
    for pixel_u, pixel_v, point_depth in zip(u[valid], v[valid], depth_values[valid], strict=False):
        current = depth[pixel_v, pixel_u]
        if current < 0 or point_depth < current:
            depth[pixel_v, pixel_u] = float(point_depth)
    return depth, depth >= 0
