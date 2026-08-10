"""DriveMoE camera-expert routing target."""

from __future__ import annotations

from .utils import first, require_field


CAMERA_ROUTING_CLASSES = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

_CAMERA_IDS = {
    "CAM_FRONT_LEFT": 0,
    "CAM_FRONT_RIGHT": 1,
    "NULL": 2,
    "CAM_BACK": 2,
    "CAM_BACK_LEFT": 3,
    "CAM_BACK_RIGHT": 4,
}


class CameraRoutingTask:
    required_fields = frozenset({"camera_routing_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "camera_routing_annotation")
        name = str(first(source, "name", "camera", "camera_id")).upper()
        class_id = first(source, "class_id", "label")
        if class_id is None:
            class_id = _CAMERA_IDS.get(name)
        if class_id is None:
            raise ValueError(f"Unsupported DriveMoE camera routing label: {name}")
        return {"name": name, "class_id": int(class_id), "classes": CAMERA_ROUTING_CLASSES}

