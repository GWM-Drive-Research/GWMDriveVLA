"""Explicit semantic task lookup and construction helpers."""

from collections.abc import Mapping

from ..config import normalized_config
from ..errors import DatasetConfigError
from .camera_routing import CameraRoutingTask
from .depth import DepthTask
from .detection import DetectionTask
from .ego_state import EgoStateTask
from .language import LanguageTask
from .map import MapTask
from .motion import MotionTask
from .occupancy import OccupancyTask
from .planning import PlanningTask
from .scenario_routing import ScenarioRoutingTask
from .tracking import TrackingTask

TASKS = {
    "camera_routing": CameraRoutingTask,
    "depth": DepthTask,
    "detection": DetectionTask,
    "ego_state": EgoStateTask,
    "language": LanguageTask,
    "map": MapTask,
    "motion": MotionTask,
    "occupancy": OccupancyTask,
    "planning": PlanningTask,
    "scenario_routing": ScenarioRoutingTask,
    "tracking": TrackingTask,
}


def resolve_tasks(config):
    if config is None:
        config = {}
    if isinstance(config, list):
        value = {str(name).upper(): {} for name in config}
    elif isinstance(config, Mapping) or callable(getattr(config, "items", None)):
        value = normalized_config(config)
    else:
        raise DatasetConfigError("TASKS configuration must be a mapping or list")
    selected = []
    for configured_name, options in value.items():
        name = str(configured_name).lower()
        task = TASKS.get(name)
        if task is None:
            raise DatasetConfigError(
                f"Unknown Dataset task {configured_name!r}; available tasks: {sorted(TASKS)}"
            )
        selected.append((name, task, options or {}))
    return tuple(selected)


def required_fields_for(tasks):
    fields = set()
    for _name, task, _config in tasks:
        fields.update(task.required_fields)
    return frozenset(fields)


def build_targets(fields, tasks):
    return {
        name: task.build(fields, config)
        for name, task, config in tasks
    }


def available_tasks():
    return tuple(TASKS)


__all__ = [
    "TASKS",
    "available_tasks",
    "build_targets",
    "required_fields_for",
    "resolve_tasks",
]
