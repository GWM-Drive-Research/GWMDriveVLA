"""DriveMoE scenario-expert routing target."""

from __future__ import annotations

from .utils import first, require_field


SCENARIO_ROUTING_CLASSES = (
    "MERGING",
    "PARKING_EXIT",
    "OVERTAKING",
    "EMERGENCY_BRAKE",
    "GIVEWAY",
    "TRAFFIC_SIGN",
    "NORMAL",
)

_SCENARIO_IDS = {
    "MERGING": 0,
    "MERGING_HIGHWAY": 0,
    "MERGING_JUNCTION": 0,
    "PARKING_EXIT": 1,
    "OVERTAKING": 2,
    "EMERGENCY_BRAKE": 3,
    "GIVEWAY": 4,
    "GIVEWAY_HIGHWAY": 4,
    "TRAFFIC_LIGHT": 5,
    "TRAFFIC_SIGN": 5,
    "NORMAL": 6,
}


class ScenarioRoutingTask:
    required_fields = frozenset({"scenario_routing_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "scenario_routing_annotation")
        name = str(first(source, "name", "scenario", "scenario_id")).upper()
        class_id = first(source, "class_id", "label")
        if class_id is None:
            class_id = _SCENARIO_IDS.get(name)
        if class_id is None:
            raise ValueError(f"Unsupported DriveMoE scenario routing label: {name}")
        return {"name": name, "class_id": int(class_id), "classes": SCENARIO_ROUTING_CLASSES}

