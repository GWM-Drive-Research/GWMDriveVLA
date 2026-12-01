"""Route-command selection shared by closed-loop policies."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

import numpy as np


EARTH_RADIUS_EQUATOR = 6_378_137.0


class RoutePlanner:
    def __init__(
        self,
        min_distance: float,
        max_distance: float,
        *,
        latitude_reference: float = 42.0,
        longitude_reference: float = 2.0,
    ) -> None:
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)
        self.latitude_reference = float(latitude_reference)
        self.longitude_reference = float(longitude_reference)
        self.route: deque[tuple[np.ndarray, Any]] = deque()

    def reset(self) -> None:
        self.route.clear()

    def set_route(
        self,
        global_plan: Iterable[tuple[Any, Any]],
        *,
        gps: bool = False,
    ) -> None:
        self.reset()
        for position, command in global_plan:
            if gps:
                if not isinstance(position, Mapping):
                    raise TypeError("GPS routes require lat/lon mappings")
                point = self.gps_to_location((position["lat"], position["lon"]))
            elif hasattr(position, "location"):
                point = np.asarray(
                    [position.location.x, position.location.y], dtype=np.float64
                )
            else:
                point = np.asarray(position, dtype=np.float64)
            if point.shape != (2,):
                raise ValueError("route positions must contain two coordinates")
            self.route.append((point, command))

    def step(self, position: Sequence[float]) -> tuple[np.ndarray, Any]:
        if not self.route:
            raise RuntimeError("route is empty")
        if len(self.route) == 1:
            return self.route[0]
        current = np.asarray(position, dtype=np.float64)
        to_pop = 0
        farthest_in_range = -math.inf
        cumulative_distance = 0.0
        for index in range(1, len(self.route)):
            if cumulative_distance > self.max_distance:
                break
            cumulative_distance += float(
                np.linalg.norm(self.route[index][0] - self.route[index - 1][0])
            )
            distance = float(np.linalg.norm(self.route[index][0] - current))
            if distance <= self.min_distance and distance > farthest_in_range:
                farthest_in_range = distance
                to_pop = index
        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.popleft()
        return self.route[1]

    def gps_to_location(self, gps: Sequence[float]) -> np.ndarray:
        latitude, longitude = (float(gps[0]), float(gps[1]))
        scale = math.cos(math.radians(self.latitude_reference))
        reference_y = scale * EARTH_RADIUS_EQUATOR * math.log(
            math.tan(math.radians(90.0 + self.latitude_reference) / 2.0)
        )
        current_y = scale * EARTH_RADIUS_EQUATOR * math.log(
            math.tan(math.radians(latitude + 90.0) / 2.0)
        )
        current_x = longitude * math.pi * EARTH_RADIUS_EQUATOR * scale / 180.0
        reference_x = (
            scale
            * self.longitude_reference
            * math.pi
            * EARTH_RADIUS_EQUATOR
            / 180.0
        )
        return np.asarray([current_x - reference_x, reference_y - current_y])


__all__ = ["RoutePlanner"]
