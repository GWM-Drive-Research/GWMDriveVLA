"""Precomputed or sparse LiDAR-to-camera depth target construction."""

from __future__ import annotations

import numpy as np

from ..errors import MissingDataError
from ..utils.image import project_sparse_depth
from .utils import array, first


class DepthTask:
    required_fields = frozenset({"depth_annotation"})

    @staticmethod
    def build(fields, config):
        source = fields.get("depth_annotation")
        if source is None and all(name in fields for name in ("lidar_points", "projection", "image_size")):
            source = fields
        if source is None:
            raise MissingDataError("Requested depth target requires Reader field 'depth_annotation'")
        max_depth = float(config.get("MAX_DEPTH", 60.0))
        min_depth = float(config.get("MIN_DEPTH", 0.1))

        precomputed = first(source, "depth", "depth_maps", "gt_depth")
        if precomputed is not None:
            if not isinstance(precomputed, dict):
                precomputed = {"default": precomputed}
            depth_maps = {str(name): array(value, np.float32) for name, value in precomputed.items()}
            raw_masks = first(source, "valid_mask", "masks")
            if raw_masks is None:
                masks = {
                    name: np.isfinite(value) & (value >= min_depth) & (value <= max_depth)
                    for name, value in depth_maps.items()
                }
            else:
                if not isinstance(raw_masks, dict):
                    raw_masks = {"default": raw_masks}
                masks = {str(name): array(value, np.bool_) for name, value in raw_masks.items()}
            return {"depth": depth_maps, "valid_mask": masks, "max_depth": max_depth}

        points = first(source, "lidar_points", "points")
        projections = first(source, "projection", "projections")
        image_sizes = first(source, "image_size", "image_sizes")
        if points is None or projections is None or image_sizes is None:
            raise MissingDataError(
                "Depth annotation needs precomputed depth or lidar_points/projection/image_size"
            )
        depth_maps = {}
        masks = {}
        for name, projection in projections.items():
            if name not in image_sizes:
                from ..errors import MissingDataError

                raise MissingDataError(f"Missing image_size for depth camera {name}")
            depth_maps[name], masks[name] = project_sparse_depth(
                points,
                projection,
                image_sizes[name],
                max_depth=max_depth,
                min_depth=min_depth,
            )
        return {"depth": depth_maps, "valid_mask": masks, "max_depth": max_depth}
