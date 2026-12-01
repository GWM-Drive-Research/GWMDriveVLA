"""Small model-facing contract for simulator policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True, init=False)
class SensorSpec:
    sensor_type: str
    sensor_id: str
    attributes: Mapping[str, Any]

    def __init__(self, sensor_type: str, sensor_id: str, **attributes: Any) -> None:
        if not sensor_type or not sensor_id:
            raise ValueError("sensor type and id must be non-empty")
        object.__setattr__(self, "sensor_type", str(sensor_type))
        object.__setattr__(self, "sensor_id", str(sensor_id))
        object.__setattr__(self, "attributes", dict(attributes))

    def to_carla(self) -> dict[str, Any]:
        return {
            "type": self.sensor_type,
            "id": self.sensor_id,
            **{key: value for key, value in self.attributes.items() if value is not None},
        }


@dataclass(frozen=True, slots=True)
class VehicleControl:
    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0
    hand_brake: bool = False
    reverse: bool = False
    manual_gear_shift: bool = False

    def clamped(self) -> "VehicleControl":
        return VehicleControl(
            throttle=min(max(float(self.throttle), 0.0), 1.0),
            steer=min(max(float(self.steer), -1.0), 1.0),
            brake=min(max(float(self.brake), 0.0), 1.0),
            hand_brake=bool(self.hand_brake),
            reverse=bool(self.reverse),
            manual_gear_shift=bool(self.manual_gear_shift),
        )


@dataclass(frozen=True, slots=True)
class SimulationFrame:
    frame: int
    timestamp: float
    sensors: Mapping[str, Any]
    route_target: Any = None
    route_command: Any = None


@dataclass(frozen=True, slots=True)
class PolicyStep:
    control: VehicleControl
    telemetry: Mapping[str, Any]


class ClosedLoopPolicy(ABC):
    """Only model-specific interface required by the simulator runtime."""

    @abstractmethod
    def sensor_spec(self) -> Sequence[SensorSpec]:
        raise NotImplementedError

    @abstractmethod
    def reset(self, route: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(self, frame: SimulationFrame) -> PolicyStep:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


def validate_sensor_specs(specs: Sequence[SensorSpec]) -> tuple[SensorSpec, ...]:
    values = tuple(specs)
    if not all(isinstance(value, SensorSpec) for value in values):
        raise TypeError("policy sensor_spec must contain SensorSpec values")
    identifiers = [value.sensor_id for value in values]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate sensor id in policy specification")
    return values


__all__ = [
    "ClosedLoopPolicy",
    "PolicyStep",
    "SensorSpec",
    "SimulationFrame",
    "VehicleControl",
    "validate_sensor_specs",
]
