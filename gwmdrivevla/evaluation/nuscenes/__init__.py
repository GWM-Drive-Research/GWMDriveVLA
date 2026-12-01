"""nuScenes protocol registrations."""

from ..contracts import EvaluationKey
from ..registry import EvaluatorRegistry
from .planning import NuScenesPlanningEvaluator
from .detection import NuScenesDetectionEvaluator
from .tracking import NuScenesTrackingEvaluator
from .map import NuScenesMapEvaluator
from .motion import NuScenesMotionEvaluator


def register_evaluators(registry: EvaluatorRegistry) -> None:
    registry.register(
        EvaluationKey("nuscenes", "planning", "uniad", "1"),
        NuScenesPlanningEvaluator,
    )
    registry.register(
        EvaluationKey("nuscenes", "map", "official", "1"),
        NuScenesMapEvaluator,
    )
    registry.register(
        EvaluationKey("nuscenes", "motion", "official", "1"),
        NuScenesMotionEvaluator,
    )
    registry.register(
        EvaluationKey("nuscenes", "detection", "official", "1"),
        NuScenesDetectionEvaluator,
    )
    registry.register(
        EvaluationKey("nuscenes", "tracking", "official", "1"),
        NuScenesTrackingEvaluator,
    )
    registry.register(
        EvaluationKey("nuscenes", "planning", "stp3", "1"),
        NuScenesPlanningEvaluator,
    )


__all__ = [
    "NuScenesDetectionEvaluator",
    "NuScenesPlanningEvaluator",
    "NuScenesTrackingEvaluator",
    "NuScenesMapEvaluator",
    "NuScenesMotionEvaluator",
    "register_evaluators",
]
