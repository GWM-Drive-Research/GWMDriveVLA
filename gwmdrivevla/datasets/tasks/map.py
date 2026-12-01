"""Vector and raster map target construction."""

from __future__ import annotations

import numpy as np

from .utils import array, first, require_field


class MapTask:
    required_fields = frozenset({"map_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "map_annotation")
        vectors = first(source, "vectors", "polylines", "map_geoms", default=[])
        labels = array(first(source, "labels", "classes", default=np.zeros(len(vectors))), np.int64).reshape(-1)
        masks = first(source, "mask", "valid_mask")
        if masks is None:
            masks = np.ones(len(vectors), dtype=np.bool_)
        return {
            "vectors": list(vectors) if isinstance(vectors, (list, tuple)) else vectors,
            "labels": labels,
            "raster": first(source, "raster", "segmentation", "map_mask"),
            "valid_mask": array(masks, np.bool_),
            "coordinate_system": first(source, "coordinate_system", default=fields.get("coordinate_system")),
        }
