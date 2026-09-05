"""CARLA-independent data and scoring primitives for Bench2Drive."""

from .routes import RouteDefinition, parse_routes
from .statistics import RouteStatistics, TrafficEvent, compute_route_statistics

__all__ = [
    "RouteDefinition",
    "RouteStatistics",
    "TrafficEvent",
    "compute_route_statistics",
    "parse_routes",
]
