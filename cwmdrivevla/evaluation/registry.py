"""Explicit evaluator registry without import-time decorators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .contracts import EvaluationKey, ProtocolEvaluator

EvaluatorFactory = Callable[..., ProtocolEvaluator]


class EvaluatorRegistry:
    def __init__(self) -> None:
        self._factories: dict[EvaluationKey, EvaluatorFactory] = {}

    def register(self, key: EvaluationKey, factory: EvaluatorFactory) -> None:
        if key in self._factories:
            raise ValueError(f"evaluator is already registered: {key}")
        if not callable(factory):
            raise TypeError("evaluator factory must be callable")
        self._factories[key] = factory

    def build(
        self,
        key: EvaluationKey,
        *,
        data_config: Mapping[str, Any],
        protocol_config: Mapping[str, Any],
        ground_truth: Any = None,
    ) -> ProtocolEvaluator:
        factory = self._factories.get(key)
        if factory is None:
            available = ", ".join(
                sorted(
                    f"{item.dataset}/{item.task}/{item.protocol}@{item.version}"
                    for item in self._factories
                )
            )
            raise ValueError(
                f"unknown evaluation protocol "
                f"{key.dataset}/{key.task}/{key.protocol}@{key.version}; "
                f"available: [{available}]"
            )
        evaluator = factory(
            key,
            data_config=data_config,
            protocol_config=protocol_config,
            ground_truth=ground_truth,
        )
        if not isinstance(evaluator, ProtocolEvaluator):
            raise TypeError(f"evaluator factory for {key} returned {type(evaluator).__name__}")
        return evaluator

    @property
    def keys(self) -> tuple[EvaluationKey, ...]:
        return tuple(self._factories)


DEFAULT_REGISTRY = EvaluatorRegistry()


__all__ = ["DEFAULT_REGISTRY", "EvaluatorFactory", "EvaluatorRegistry"]
