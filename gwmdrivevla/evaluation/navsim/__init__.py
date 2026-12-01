"""NAVSIM protocol registrations."""

from ..contracts import EvaluationKey
from ..registry import EvaluatorRegistry
from .planning import NAVSIMPlanningEvaluator


def register_evaluators(registry: EvaluatorRegistry) -> None:
    registry.register(
        EvaluationKey("navsim", "planning", "pdms", "1"),
        NAVSIMPlanningEvaluator,
    )


__all__ = ["NAVSIMPlanningEvaluator", "register_evaluators"]
