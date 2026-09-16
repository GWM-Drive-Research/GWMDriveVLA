"""
Vision extraction from Qwen3-VL (v2).
"""

from .patching import patch_get_image_features, patch_rope_index_ignore_vision_grids

__all__ = [
    "patch_get_image_features",
    "patch_rope_index_ignore_vision_grids",
]

