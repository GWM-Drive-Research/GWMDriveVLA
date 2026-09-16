"""Model-independent, task-explicit evaluation API."""

from .contracts import EvaluationKey, EvaluationSpec, ProtocolEvaluator
from .ground_truth import (
    AssetGroundTruthProvider,
    DatasetGroundTruthProvider,
    GroundTruthProvider,
)
from .records import build_prediction_records
from .registry import DEFAULT_REGISTRY, EvaluatorRegistry
from .runner import EvaluationSuite, build_evaluator, evaluate_records

# Built-in registration is explicit and centralized; protocol modules never mutate globals.
from .nuscenes import register_evaluators as _register_nuscenes_evaluators
from .navsim import register_evaluators as _register_navsim_evaluators
from .bench2drive import register_evaluators as _register_bench2drive_evaluators
from .pd import register_evaluators as _register_pd_evaluators

_register_nuscenes_evaluators(DEFAULT_REGISTRY)
_register_navsim_evaluators(DEFAULT_REGISTRY)
_register_bench2drive_evaluators(DEFAULT_REGISTRY)
_register_pd_evaluators(DEFAULT_REGISTRY)

__all__ = [
    "DEFAULT_REGISTRY",
    "AssetGroundTruthProvider",
    "DatasetGroundTruthProvider",
    "EvaluationKey",
    "EvaluationSpec",
    "EvaluationSuite",
    "EvaluatorRegistry",
    "GroundTruthProvider",
    "ProtocolEvaluator",
    "build_evaluator",
    "build_prediction_records",
    "evaluate_records",
]
