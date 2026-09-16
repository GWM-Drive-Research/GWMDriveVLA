"""PD and schema-compatible Thoru RSVLA evaluator registration."""

from ..contracts import EvaluationKey
from ..registry import EvaluatorRegistry
from .planning import RSVLAPlanningEvaluator


def register_evaluators(registry: EvaluatorRegistry) -> None:
    for dataset in ("pd", "thoru"):
        registry.register(
            EvaluationKey(dataset, "planning", "rsvla", "1"),
            RSVLAPlanningEvaluator,
        )


__all__ = ["RSVLAPlanningEvaluator", "register_evaluators"]
