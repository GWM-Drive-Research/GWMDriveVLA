"""Bench2Drive route XML parsing without a CARLA import."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import xml.etree.ElementTree as ET


@dataclass(frozen=True, slots=True)
class Waypoint:
    x: float
    y: float
    z: float
    pitch: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True, slots=True)
class ScenarioDefinition:
    name: str
    scenario_type: str
    trigger_point: dict[str, float]
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class WeatherDefinition:
    route_percentage: float
    attributes: dict[str, float]


@dataclass(frozen=True, slots=True)
class RouteDefinition:
    route_id: str
    town: str
    waypoints: tuple[Waypoint, ...]
    scenarios: tuple[ScenarioDefinition, ...]
    weathers: tuple[WeatherDefinition, ...]


def official_route_result_id(route_id: str, *, repetition: int = 0) -> str:
    """Return the route identity emitted by the official leaderboard runtime."""

    value = str(route_id)
    if not value:
        raise ValueError("route_id must be non-empty")
    if int(repetition) < 0:
        raise ValueError("repetition must be non-negative")
    return f"RouteScenario_{value}_rep{int(repetition)}"


def _float_attributes(element: ET.Element) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, raw in element.attrib.items():
        try:
            values[name] = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"route XML attribute {name!r} must be numeric, got {raw!r}"
            ) from exc
    return values


def _payload(element: ET.Element) -> dict[str, Any]:
    result: dict[str, Any] = dict(element.attrib)
    for child in element:
        value = _payload(child)
        previous = result.get(child.tag)
        if previous is None:
            result[child.tag] = value
        elif isinstance(previous, list):
            previous.append(value)
        else:
            result[child.tag] = [previous, value]
    if element.text and element.text.strip():
        result["text"] = element.text.strip()
    return result


def _waypoint(element: ET.Element) -> Waypoint:
    values = _float_attributes(element)
    missing = [name for name in ("x", "y", "z") if name not in values]
    if missing:
        raise ValueError(f"route waypoint is missing attributes: {missing}")
    return Waypoint(
        x=values["x"],
        y=values["y"],
        z=values["z"],
        pitch=values.get("pitch", 0.0),
        roll=values.get("roll", 0.0),
        yaw=values.get("yaw", 0.0),
    )


def _scenario(element: ET.Element) -> ScenarioDefinition:
    name = element.attrib.get("name", "")
    scenario_type = element.attrib.get("type", "")
    if not name or not scenario_type:
        raise ValueError("route scenario requires name and type")
    trigger = element.find("trigger_point")
    if trigger is None:
        raise ValueError(f"route scenario {name!r} requires trigger_point")
    parameters: dict[str, Any] = {}
    for child in element:
        if child is trigger:
            continue
        value = _payload(child)
        previous = parameters.get(child.tag)
        if previous is None:
            parameters[child.tag] = value
        elif isinstance(previous, list):
            previous.append(value)
        else:
            parameters[child.tag] = [previous, value]
    return ScenarioDefinition(
        name=name,
        scenario_type=scenario_type,
        trigger_point=_float_attributes(trigger),
        parameters=parameters,
    )


def _weather(element: ET.Element) -> WeatherDefinition:
    values = _float_attributes(element)
    route_percentage = values.pop("route_percentage", 0.0)
    return WeatherDefinition(route_percentage, values)


def parse_routes(
    path: str | Path,
    *,
    route_ids: Iterable[str] | None = None,
) -> tuple[RouteDefinition, ...]:
    """Parse an official route XML in document order."""

    source = Path(path).expanduser()
    try:
        root = ET.parse(source).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"cannot parse Bench2Drive routes {source}: {exc}") from exc
    selected = None if route_ids is None else {str(value) for value in route_ids}
    seen: set[str] = set()
    result = []
    for element in root.findall("route"):
        route_id = str(element.attrib.get("id", ""))
        town = str(element.attrib.get("town", ""))
        if not route_id or not town:
            raise ValueError("every Bench2Drive route requires id and town")
        if route_id in seen:
            raise ValueError(f"duplicate route id {route_id!r} in {source}")
        seen.add(route_id)
        if selected is not None and route_id not in selected:
            continue
        result.append(
            RouteDefinition(
                route_id=route_id,
                town=town,
                waypoints=tuple(
                    _waypoint(item) for item in element.findall("./waypoints/position")
                ),
                scenarios=tuple(
                    _scenario(item) for item in element.findall("./scenarios/scenario")
                ),
                weathers=tuple(
                    _weather(item) for item in element.findall("./weathers/weather")
                ),
            )
        )
    if selected is not None:
        missing = selected - {route.route_id for route in result}
        if missing:
            raise ValueError(f"route subset contains unknown IDs: {sorted(missing)}")
    return tuple(result)


__all__ = [
    "official_route_result_id",
    "RouteDefinition",
    "ScenarioDefinition",
    "Waypoint",
    "WeatherDefinition",
    "parse_routes",
]
