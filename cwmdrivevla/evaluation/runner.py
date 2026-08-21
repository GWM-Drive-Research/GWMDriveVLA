"""Configuration parsing and deterministic evaluation orchestration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from .contracts import EvaluationKey
from .registry import DEFAULT_REGISTRY, EvaluatorRegistry


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _get(mapping: Mapping[str, Any], name: str, default: Any = None) -> Any:
    for key, value in mapping.items():
        if str(key).upper() == name.upper():
            return value
    return default


def _required(mapping: Mapping[str, Any], name: str, path: str) -> Any:
    value = _get(mapping, name)
    if value is None or value == "":
        raise ValueError(f"{path}.{name} is required")
    return value


def _parse_config(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[tuple[EvaluationKey, Mapping[str, Any]]]]:
    config = _mapping(config, "config")
    data = _mapping(_get(config, "DATA"), "DATA")
    dataset = _required(data, "NAME", "DATA")
    evaluation = _mapping(_get(config, "EVALUATION"), "EVALUATION")
    tasks = _get(evaluation, "TASKS")
    if not isinstance(tasks, Sequence) or isinstance(tasks, (str, bytes)) or not tasks:
        raise ValueError("EVALUATION.TASKS must be a non-empty list")

    specs: list[tuple[EvaluationKey, Mapping[str, Any]]] = []
    seen: set[EvaluationKey] = set()
    for task_index, raw_task in enumerate(tasks):
        task = _mapping(raw_task, f"EVALUATION.TASKS[{task_index}]")
        task_name = _required(task, "NAME", f"EVALUATION.TASKS[{task_index}]")
        protocols = _get(task, "PROTOCOLS")
        if not isinstance(protocols, Sequence) or isinstance(protocols, (str, bytes)) or not protocols:
            raise ValueError(f"EVALUATION.TASKS[{task_index}].PROTOCOLS must be a non-empty list")
        for protocol_index, raw_protocol in enumerate(protocols):
            path = f"EVALUATION.TASKS[{task_index}].PROTOCOLS[{protocol_index}]"
            protocol = _mapping(raw_protocol, path)
            protocol_name = _required(protocol, "NAME", path)
            version = _required(protocol, "VERSION", path)
            key = EvaluationKey(str(dataset), str(task_name), str(protocol_name), version)
            if key in seen:
                raise ValueError(f"duplicate evaluation protocol: {key.namespace}")
            seen.add(key)
            specs.append((key, protocol))
    return data, specs


def _validated_records(
    records: Sequence[Mapping[str, Any]], specs: Sequence[EvaluationKey]
) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("prediction records must be a non-empty sequence")
    result: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"prediction record at index {index} must be a mapping")
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"prediction record at index {index} requires non-empty sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id in prediction records: {sample_id}")
        seen.add(sample_id)
        predictions = record.get("predictions")
        if not isinstance(predictions, Mapping):
            raise ValueError(f"sample {sample_id!r} predictions must be a mapping")
        for spec in specs:
            if spec.task not in predictions:
                raise ValueError(
                    f"sample {sample_id!r} is missing prediction for task {spec.task!r}"
                )
        result.append(record)
    return tuple(result)


class EvaluationSuite:
    def __init__(
        self,
        data_config,
        configured,
        registry,
        ground_truth=None,
        allow_partial: bool = False,
    ) -> None:
        configured = tuple(configured)
        self.data_config = dict(data_config)
        self.specs = tuple(key for key, _protocol in configured)
        self.allow_partial = bool(allow_partial)
        evaluators = []
        providers = []
        for key, protocol in configured:
            provider = (
                ground_truth.get(key.task, ground_truth.get("*"))
                if isinstance(ground_truth, Mapping)
                else ground_truth
            )
            evaluators.append(
                registry.build(
                    key,
                    data_config=self.data_config,
                    protocol_config=protocol,
                    ground_truth=provider,
                )
            )
            sample_ids = getattr(provider, "sample_ids", None)
            if callable(sample_ids) and all(
                existing is not provider for existing in providers
            ):
                providers.append(provider)
        self._evaluators = tuple(evaluators)
        self._ground_truth_providers = tuple(providers)

    def _validate_coverage(self, records: Sequence[Mapping[str, Any]]) -> None:
        predicted = {str(record["sample_id"]) for record in records}
        for provider in self._ground_truth_providers:
            expected = provider.sample_ids()
            if expected is None:
                continue
            missing = expected - predicted
            extra = predicted - expected
            if extra or (missing and not self.allow_partial):
                missing_examples = sorted(missing)[:5]
                extra_examples = sorted(extra)[:5]
                raise ValueError(
                    "prediction/ground-truth coverage mismatch for "
                    f"{type(provider).__name__}: missing={len(missing)}, "
                    f"extra={len(extra)}, missing_examples={missing_examples}, "
                    f"extra_examples={extra_examples}"
                )

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        records = _validated_records(records, self.specs)
        self._validate_coverage(records)
        output: dict[str, float] = {}
        for evaluator in self._evaluators:
            metrics = evaluator.evaluate(records)
            if not isinstance(metrics, Mapping) or not metrics:
                raise ValueError(f"{evaluator.spec.namespace} returned no metrics")
            for metric_name, value in metrics.items():
                if not isinstance(metric_name, str) or not metric_name or "/" in metric_name:
                    raise ValueError(
                        f"metric name from {evaluator.spec.namespace} must be a non-empty scalar name"
                    )
                if not isinstance(value, Real) or not math.isfinite(float(value)):
                    raise ValueError(
                        f"metric {evaluator.spec.namespace}/{metric_name} must be finite"
                    )
                result_name = f"{evaluator.spec.namespace}/{metric_name}"
                if result_name in output:
                    raise ValueError(f"duplicate metric result: {result_name}")
                output[result_name] = float(value)
        return output


def build_evaluator(
    config: Mapping[str, Any],
    *,
    registry: EvaluatorRegistry | None = None,
    ground_truth: Any = None,
    allow_partial: bool | None = None,
) -> EvaluationSuite:
    data, specs = _parse_config(config)
    if allow_partial is None:
        evaluation = _mapping(_get(config, "EVALUATION"), "EVALUATION")
        allow_partial = bool(_get(evaluation, "ALLOW_PARTIAL", False))
    return EvaluationSuite(
        data,
        specs,
        registry or DEFAULT_REGISTRY,
        ground_truth,
        allow_partial=allow_partial,
    )


def evaluate_records(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    registry: EvaluatorRegistry | None = None,
    ground_truth: Any = None,
) -> dict[str, Any]:
    suite = build_evaluator(config, registry=registry, ground_truth=ground_truth)
    metrics = suite.evaluate(records)
    data = suite.data_config
    return {
        "schema_version": 1,
        "dataset": suite.specs[0].dataset,
        "dataset_version": _get(data, "VERSION"),
        "split": _get(data, "SPLIT"),
        "num_predictions": len(records),
        "evaluations": [
            {"task": spec.task, "protocol": spec.protocol, "version": spec.version}
            for spec in suite.specs
        ],
        "results": metrics,
    }


__all__ = ["EvaluationSuite", "build_evaluator", "evaluate_records"]
