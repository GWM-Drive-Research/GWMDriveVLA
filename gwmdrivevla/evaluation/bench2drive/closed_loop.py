"""Official Bench2Drive closed-loop route, ability, efficiency and comfort metrics."""

from __future__ import annotations

import json
import math
import pickle
import re
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator

ABILITY_SCENARIOS = {
    "overtaking": frozenset(
        {
            "Accident", "AccidentTwoWays", "ConstructionObstacle",
            "ConstructionObstacleTwoWays", "HazardAtSideLaneTwoWays",
            "HazardAtSideLane", "ParkedObstacleTwoWays", "ParkedObstacle",
            "VehicleOpensDoorTwoWays",
        }
    ),
    "merging": frozenset(
        {
            "CrossingBicycleFlow", "EnterActorFlow", "HighwayExit",
            "InterurbanActorFlow", "HighwayCutIn", "InterurbanAdvancedActorFlow",
            "MergerIntoSlowTrafficV2", "MergerIntoSlowTraffic",
            "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionRightTurn",
            "NonSignalizedJunctionLeftTurnEnterFlow", "ParkingExit",
            "SequentialLaneChange", "SignalizedJunctionLeftTurn",
            "SignalizedJunctionRightTurn", "SignalizedJunctionLeftTurnEnterFlow",
        }
    ),
    "emergency_brake": frozenset(
        {
            "BlockedIntersection", "DynamicObjectCrossing", "HardBreakRoute",
            "OppositeVehicleTakingPriority", "OppositeVehicleRunningRedLight",
            "ParkingCutIn", "PedestrianCrossing", "ParkingCrossingPedestrian",
            "StaticCutIn", "VehicleTurningRoute", "VehicleTurningRoutePedestrian",
            "ControlLoss",
        }
    ),
    "give_way": frozenset({"InvadingTurn", "YieldToEmergencyVehicle"}),
    "traffic_signs": frozenset(
        {
            "BlockedIntersection", "OppositeVehicleTakingPriority",
            "OppositeVehicleRunningRedLight", "PedestrianCrossing",
            "VehicleTurningRoute", "VehicleTurningRoutePedestrian", "EnterActorFlow",
            "CrossingBicycleFlow", "NonSignalizedJunctionLeftTurn",
            "NonSignalizedJunctionRightTurn", "NonSignalizedJunctionLeftTurnEnterFlow",
            "SignalizedJunctionLeftTurn", "SignalizedJunctionRightTurn",
            "SignalizedJunctionLeftTurnEnterFlow", "T_Junction",
            "VanillaNonSignalizedTurn", "VanillaSignalizedTurnEncounterGreenLight",
            "VanillaSignalizedTurnEncounterRedLight",
            "VanillaNonSignalizedTurnEncounterStopsign",
        }
    ),
}

_TELEMETRY_FIELDS = (
    "acceleration", "angular_velocity", "forward_vector", "right_vector",
    "location", "rotation",
)
_MIN_SPEED_PATTERN = re.compile(r"\b\d+\.?\d*%")


def _score(record: Mapping[str, Any], field: str) -> float:
    scores = record.get("scores")
    value = scores.get(field) if isinstance(scores, Mapping) else None
    if not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"closed_loop.scores.{field} must be finite")
    return float(value)


def _success(record: Mapping[str, Any]) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    infractions = record.get("infractions")
    if not isinstance(infractions, Mapping):
        raise ValueError("closed_loop.infractions must be a mapping")
    for name, values in infractions.items():
        if name != "min_speed_infractions" and len(values) > 0:
            return False
    return True


def bench2drive_route_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not records:
        return {"route_count": 0.0, "driving_score": 0.0, "success_rate": 0.0}
    return {
        "route_count": float(len(records)),
        "driving_score": sum(_score(record, "score_composed") for record in records)
        / len(records),
        "success_rate": sum(_success(record) for record in records) / len(records),
    }


def _empty_infraction(record: Mapping[str, Any], name: str) -> bool:
    infractions = record.get("infractions")
    if not isinstance(infractions, Mapping) or name not in infractions:
        raise ValueError(f"closed_loop.infractions.{name} is required")
    return len(infractions[name]) == 0


def bench2drive_ability_metrics(
    records: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[str, float]:
    counts = {name: [0, 0] for name in ABILITY_SCENARIOS}
    for record in records:
        route_id = record["route_id"]
        route_metadata = metadata.get(route_id)
        if not isinstance(route_metadata, Mapping):
            raise ValueError(f"route {route_id} is missing route metadata")
        scenario = route_metadata.get("scenario_type")
        success = _success(record)
        for name, scenarios in ABILITY_SCENARIOS.items():
            if scenario in scenarios:
                counts[name][1] += 1
                counts[name][0] += int(success)
        if scenario in ABILITY_SCENARIOS["traffic_signs"]:
            junction = route_metadata.get("junction_completion")
            if not isinstance(junction, Real) or not math.isfinite(float(junction)):
                raise ValueError(f"route {route_id} requires junction_completion")
            passed = _score(record, "score_route") / 100.0 > float(junction)
            traffic_success = (
                passed
                and _empty_infraction(record, "stop_infraction")
                and _empty_infraction(record, "red_light")
            )
            counts["traffic_signs"][1] += 1
            counts["traffic_signs"][0] += int(traffic_success)
    result = {}
    for name, (successes, opportunities) in counts.items():
        if not opportunities:
            if allow_partial:
                continue
            raise ValueError(f"no route covers Bench2Drive ability {name}")
        result[f"ability_{name}"] = successes / opportunities
    if not result:
        raise ValueError("no route covers any Bench2Drive ability")
    result["ability_mean"] = sum(result.values()) / len(result)
    return result


def bench2drive_driving_efficiency_metrics(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Report observed-route efficiency and its coverage without imputing gaps."""
    route_values = []
    for record in records:
        infractions = record.get("infractions")
        if not isinstance(infractions, Mapping):
            raise ValueError("closed_loop.infractions must be a mapping")
        if "min_speed_infractions" not in infractions:
            raise ValueError("closed_loop.infractions.min_speed_infractions is required")
        messages = infractions["min_speed_infractions"]
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            raise ValueError("min_speed_infractions must be a list")
        percentages = []
        for message in messages:
            match = _MIN_SPEED_PATTERN.search(str(message))
            if match is None:
                raise ValueError(f"cannot parse minimum-speed percentage from {message!r}")
            value = float(match.group().rstrip("%"))
            if value <= 1000.0:
                percentages.append(value)
        if percentages:
            route_values.append(sum(percentages) / len(percentages))
    observed = len(route_values)
    result = {
        "driving_efficiency_observed_route_count": float(observed),
        "driving_efficiency_missing_route_count": float(len(records) - observed),
        "driving_efficiency_route_coverage": observed / len(records) if records else 0.0,
    }
    if route_values:
        result["driving_efficiency_pct"] = sum(route_values) / observed
    return result


def bench2drive_driving_efficiency(records: Sequence[Mapping[str, Any]]) -> float:
    """Keep the scalar API strict when no measured efficiency is available."""
    metrics = bench2drive_driving_efficiency_metrics(records)
    if "driving_efficiency_pct" not in metrics:
        raise ValueError("Bench2Drive driving efficiency has no percentage messages")
    return metrics["driving_efficiency_pct"]


def _telemetry_arrays(telemetry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if not isinstance(telemetry, Mapping):
        raise ValueError("Bench2Drive telemetry must be a mapping")
    arrays = {}
    for field in _TELEMETRY_FIELDS:
        if field not in telemetry:
            raise ValueError(f"Bench2Drive telemetry is missing {field}")
        value = np.asarray(telemetry[field], dtype=np.float64)
        if value.ndim != 2 or value.shape[1] < 3 or not np.isfinite(value).all():
            raise ValueError(f"Bench2Drive telemetry {field} must have finite shape [T, D>=3]")
        arrays[field] = value
    if len({len(value) for value in arrays.values()}) != 1:
        raise ValueError("Bench2Drive telemetry arrays must have equal lengths")
    if len(arrays["acceleration"]) < 3:
        raise ValueError("Bench2Drive comfort requires at least 3 frames")
    return arrays


def _phase_unwrap(headings: np.ndarray) -> np.ndarray:
    adjustments = np.zeros_like(headings)
    adjustments[..., 1:] = np.cumsum(
        np.round(np.diff(headings, axis=-1) / (2.0 * np.pi)), axis=-1
    )
    return headings - 2.0 * np.pi * adjustments


def _within(values: np.ndarray, lower: float, upper: float) -> bool:
    return bool(np.all((values > lower) & (values < upper)))


def bench2drive_comfort(telemetry: Mapping[str, Any]) -> bool:
    try:
        from scipy.signal import savgol_filter
    except ImportError as exc:
        raise RuntimeError("Bench2Drive smoothness requires SciPy") from exc
    arrays = _telemetry_arrays(telemetry)
    window = min(7, len(arrays["acceleration"]))
    if window <= 2:
        raise ValueError("Bench2Drive comfort requires a Savitzky-Golay window > 2")
    acceleration = arrays["acceleration"][:, :2]
    forward = arrays["forward_vector"][:, :2]
    right = arrays["right_vector"][:, :2]
    yaw_rate = _phase_unwrap(arrays["angular_velocity"][:, 2])
    longitudinal = np.einsum("ij,ij->i", acceleration, forward)
    lateral = np.einsum("ij,ij->i", acceleration, right)
    magnitude = np.hypot(acceleration[:, 0], acceleration[:, 1])

    def smooth(values, derivative=0):
        return savgol_filter(
            values, polyorder=2, window_length=window, deriv=derivative, delta=0.1
        )

    # Preserve the pinned upstream's deriv=0 behavior for both yaw variables.
    yaw_acceleration = smooth(yaw_rate)
    yaw_rate = smooth(yaw_rate)
    longitudinal = smooth(longitudinal)
    lateral = smooth(lateral)
    magnitude = smooth(magnitude)
    return all(
        (
            _within(longitudinal, -4.05, 2.40),
            _within(lateral, -4.89, 4.89),
            _within(smooth(magnitude, 1), -8.37, 8.37),
            _within(smooth(longitudinal, 1), -4.13, 4.13),
            _within(yaw_acceleration, -1.93, 1.93),
            _within(yaw_rate, -0.95, 0.95),
        )
    )


def bench2drive_segmented_smoothness(telemetry: Mapping[str, Any]) -> float:
    arrays = _telemetry_arrays(telemetry)
    length = len(arrays["acceleration"])
    if length <= 20:
        return float(bench2drive_comfort(arrays))
    values = []
    for start in range(0, length, 20):
        if length - start >= 20:
            values.append(
                bench2drive_comfort(
                    {field: value[start : start + 20] for field, value in arrays.items()}
                )
            )
    return sum(values) / len(values)


def _load_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    path = Path(value) if isinstance(value, (str, Path)) else None
    if path is None or not path.is_file():
        raise ValueError(f"missing {name}: {value}")
    if path.suffix.lower() == ".json":
        result = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("rb") as handle:
            result = pickle.load(handle)  # noqa: S301 - trusted official local asset
    if not isinstance(result, Mapping):
        raise ValueError(f"{name} must contain a route mapping")
    return result


def _route_metadata(
    records: Sequence[Mapping[str, Any]],
    configured: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    """Resolve ability metadata from a compatibility asset or runtime records."""

    if configured is not None:
        return configured
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        route_id = record.get("route_id")
        metadata = record.get("route_metadata")
        if not isinstance(route_id, str) or not route_id:
            raise ValueError("closed_loop.route_id must be non-empty")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"route {route_id} is missing embedded route_metadata")
        result[route_id] = metadata
    return result


class Bench2DriveClosedLoopEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        expected = self.protocol_config.get(
            "EXPECTED_ROUTE_COUNT", self.protocol_config.get("expected_route_count", 220)
        )
        if not isinstance(expected, Integral) or isinstance(expected, bool) or expected <= 0:
            raise ValueError("EXPECTED_ROUTE_COUNT must be positive")
        self.expected = int(expected)
        metadata = self.protocol_config.get(
            "ROUTE_METADATA", self.protocol_config.get("route_metadata")
        )
        if metadata is None:
            assets = self.data_config.get("ASSETS", self.data_config.get("assets", {}))
            metadata = (
                assets.get("BENCH2DRIVE_ROUTE_METADATA", assets.get("bench2drive_route_metadata"))
                if isinstance(assets, Mapping)
                else None
            )
        self.metadata = (
            None
            if metadata is None or str(metadata).strip().lower() == "auto"
            else _load_mapping(metadata, "ROUTE_METADATA")
        )

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        routes = []
        route_ids = set()
        for record in records:
            route = record["predictions"]["closed_loop"]
            if not isinstance(route, Mapping):
                raise ValueError("closed_loop outcome must be a mapping")
            if route.get("status") == "Failed - Simulation crashed":
                continue
            route_id = route.get("route_id")
            if not isinstance(route_id, str) or not route_id:
                raise ValueError("closed_loop.route_id must be non-empty")
            if route_id in route_ids:
                raise ValueError(f"duplicate route_id in closed-loop records: {route_id}")
            route_ids.add(route_id)
            _score(route, "score_composed")
            _score(route, "score_route")
            routes.append(route)
        if len(routes) != self.expected:
            raise ValueError(
                f"Bench2Drive official evaluation expected {self.expected} routes, got {len(routes)}"
            )
        result = bench2drive_route_metrics(routes)
        result.update(
            bench2drive_ability_metrics(
                routes,
                _route_metadata(routes, self.metadata),
                allow_partial=self.expected < 220,
            )
        )
        result.update(bench2drive_driving_efficiency_metrics(routes))
        result["driving_smoothness_rate"] = sum(
            bench2drive_segmented_smoothness(route.get("telemetry")) for route in routes
        ) / len(routes)
        return result


__all__ = [
    "ABILITY_SCENARIOS",
    "Bench2DriveClosedLoopEvaluator",
    "bench2drive_ability_metrics",
    "bench2drive_comfort",
    "bench2drive_driving_efficiency",
    "bench2drive_driving_efficiency_metrics",
    "bench2drive_route_metrics",
    "bench2drive_segmented_smoothness",
]
