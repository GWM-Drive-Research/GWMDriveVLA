"""Bench2Drive protocol registrations."""

from ..contracts import EvaluationKey
from ..registry import EvaluatorRegistry
from .action_prediction import DriveMoEActionEvaluator
from .planning import Bench2DrivePlanningEvaluator
from .closed_loop import Bench2DriveClosedLoopEvaluator


def register_evaluators(registry: EvaluatorRegistry) -> None:
    registry.register(
        EvaluationKey("bench2drive", "action_prediction", "drivemoe", "1"),
        DriveMoEActionEvaluator,
    )
    registry.register(
        EvaluationKey("bench2drive", "closed_loop", "official", "1"),
        Bench2DriveClosedLoopEvaluator,
    )
    registry.register(
        EvaluationKey("bench2drive", "planning", "unidrivevla", "1"),
        Bench2DrivePlanningEvaluator,
    )


__all__ = [
    "Bench2DrivePlanningEvaluator",
    "Bench2DriveClosedLoopEvaluator",
    "DriveMoEActionEvaluator",
    "register_evaluators",
]
