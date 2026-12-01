"""Stable public contracts for model-independent evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


def canonical_name(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip().lower().replace("-", "_")


@dataclass(frozen=True, slots=True)
class EvaluationKey:
    """Identity of one exact benchmark protocol."""

    dataset: str
    task: str
    protocol: str
    version: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset", canonical_name(self.dataset, field_name="dataset"))
        object.__setattr__(self, "task", canonical_name(self.task, field_name="task"))
        object.__setattr__(self, "protocol", canonical_name(self.protocol, field_name="protocol"))
        if not isinstance(self.version, (str, int)) or not str(self.version).strip():
            raise ValueError("protocol VERSION must be a non-empty string or integer")
        object.__setattr__(self, "version", str(self.version).strip())

    @property
    def namespace(self) -> str:
        return f"{self.task}/{self.protocol}@{self.version}"


@dataclass(frozen=True, slots=True)
class EvaluationSpec:
    """A protocol identity plus protocol-specific configuration."""

    key: EvaluationKey
    options: Mapping[str, Any] = field(default_factory=dict)


class ProtocolEvaluator(ABC):
    """Base interface implemented by one exact dataset/task protocol."""

    def __init__(
        self,
        spec: EvaluationKey,
        *,
        data_config: Mapping[str, Any] | None = None,
        protocol_config: Mapping[str, Any] | None = None,
        ground_truth: Any = None,
    ) -> None:
        self.spec = spec
        self.data_config = dict(data_config or {})
        self.protocol_config = dict(protocol_config or {})
        self.ground_truth = ground_truth

    @abstractmethod
    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        """Return un-namespaced scalar metric names for this protocol."""


__all__ = ["EvaluationKey", "EvaluationSpec", "ProtocolEvaluator", "canonical_name"]
