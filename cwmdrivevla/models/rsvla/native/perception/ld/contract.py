"""Canonical LD (vectorized lane / map element) contract for FlexDrive.

Every quantity here is ego-frame, metric, X forward / Y left, matching the
thoru ``lanes_ego`` producer in ``thoru_data/tools/_thoru_io.py``.

Capacity is deliberately pinned to what the thoru perception summarizer
actually emits rather than to a larger nominal contract:

* ``_polyline_from_points`` rejects a vertex when ``abs(x) > radius_m`` or
  ``abs(y) > radius_m`` with ``radius_m=80``, i.e. a square box, hence
  :data:`LD_ROI_M`.
* ``perception_context_for_ts`` caps at ``max_lanes=32`` and
  ``max_points_per_lane=64``, hence :data:`LD_TARGET_SLOTS` /
  :data:`LD_POINTS`.

Note that ``max_points_per_lane`` is a *truncation* in the producer (it breaks
out of the vertex loop at 64), not a resample, so long polylines lose their
tail before they ever reach this contract.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

# (x_min, x_max, y_min, y_max) in metres, ego frame.
LD_ROI_M: tuple[float, float, float, float] = (-80.0, 80.0, -80.0, 80.0)

LD_NUM_QUERIES = 64
LD_TARGET_SLOTS = 32
LD_POINTS = 64
LD_NATIVE_POINTS = 20

LD_CLASS_VOCABULARY: tuple[str, ...] = (
    "padding",
    "lane_line",
    "centerline",
    "boundary_or_curb",
    "stopline",
)
LD_NUM_CLASSES = len(LD_CLASS_VOCABULARY)

# thoru emits only open polylines; there is no crosswalk / road-marker / area
# class in ``_summarize_lanes``. Matching therefore never needs the cyclic
# permutation enumeration that closed contours require.
LD_AREA_CLASS_IDS: frozenset[int] = frozenset()

LANE_TYPE_TO_CLASS: Mapping[str, int] = MappingProxyType(
    {
        "laneline": 1,
        "centerline": 2,
        "left_boundary": 3,
        "right_boundary": 3,
        "curb": 3,
        "stopline": 4,
    }
)

LD_POINTS_KEY = "ld_points"
LD_POINT_VALID_KEY = "ld_point_valid"
LD_VALID_KEY = "ld_valid"
LD_CLASS_KEY = "ld_class"
LD_AVAILABLE_KEY = "ld_available"

LD_BATCH_KEYS: tuple[str, ...] = (
    LD_POINTS_KEY,
    LD_POINT_VALID_KEY,
    LD_VALID_KEY,
    LD_CLASS_KEY,
    LD_AVAILABLE_KEY,
)

# Production Path A matching / loss weights.
LD_MATCH_CLASS_WEIGHT = 2.0
LD_MATCH_POINT_WEIGHT = 5.0
LD_DIRECTION_WEIGHT = 0.005
LD_FOCAL_ALPHA = 0.25
LD_FOCAL_GAMMA = 2.0
# Background queries are down-weighted in the classification averaging factor
# rather than through a class-balanced cross entropy.
LD_BACKGROUND_AVG_FACTOR_WEIGHT = 0.1

SAFE_SEGMENT_NORM_EPS = 1.0e-6


__all__ = [
    "LANE_TYPE_TO_CLASS",
    "LD_AREA_CLASS_IDS",
    "LD_AVAILABLE_KEY",
    "LD_BACKGROUND_AVG_FACTOR_WEIGHT",
    "LD_BATCH_KEYS",
    "LD_CLASS_KEY",
    "LD_CLASS_VOCABULARY",
    "LD_DIRECTION_WEIGHT",
    "LD_FOCAL_ALPHA",
    "LD_FOCAL_GAMMA",
    "LD_MATCH_CLASS_WEIGHT",
    "LD_MATCH_POINT_WEIGHT",
    "LD_NATIVE_POINTS",
    "LD_NUM_CLASSES",
    "LD_NUM_QUERIES",
    "LD_POINTS",
    "LD_POINTS_KEY",
    "LD_POINT_VALID_KEY",
    "LD_ROI_M",
    "LD_TARGET_SLOTS",
    "LD_VALID_KEY",
    "SAFE_SEGMENT_NORM_EPS",
]
