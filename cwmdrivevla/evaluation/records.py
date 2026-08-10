"""Prediction-only JSON records built from canonical Dataset samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Any


_FORBIDDEN_EXACT = {"target", "targets", "ground_truth", "groundtruth"}


def _is_forbidden_ground_truth_key(key: Any) -> bool:
    name = str(key).lower()
    return (
        name in _FORBIDDEN_EXACT
        or name.startswith("gt_")
        or name.endswith("_target")
        or name.endswith("_ground_truth")
    )


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        return _json_value(item())
    if isinstance(value, Number):
        return float(value)
    raise TypeError(f"prediction value of type {type(value).__name__} is not JSON serializable")


def _validate_prediction_payload(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if _is_forbidden_ground_truth_key(key):
                raise ValueError(f"{path}.{key} is a forbidden ground-truth field")
            _validate_prediction_payload(item, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _validate_prediction_payload(item, path=f"{path}[{index}]")


def _validate_planning(payload: Mapping[str, Any], *, sample_id: str) -> None:
    if "trajectory" not in payload:
        raise ValueError(f"sample {sample_id!r} planning prediction requires trajectory")
    for field in ("interval_seconds", "coordinate_system", "representation"):
        if field not in payload or payload[field] is None or payload[field] == "":
            raise ValueError(
                f"sample {sample_id!r} planning prediction requires explicit {field}"
            )


def build_prediction_records(
    samples: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pair canonical sample IDs with canonical, prediction-only task payloads."""

    if len(samples) != len(predictions):
        raise ValueError(
            f"sample/prediction count mismatch: {len(samples)} != {len(predictions)}"
        )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, (sample, prediction) in enumerate(zip(samples, predictions, strict=True)):
        if not isinstance(sample, Mapping) or not isinstance(sample.get("meta"), Mapping):
            raise ValueError(f"sample at index {index} is not a canonical Dataset sample")
        sample_id = sample["meta"].get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"sample at index {index} requires meta.sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id while exporting predictions: {sample_id}")
        seen.add(sample_id)
        if not isinstance(prediction, Mapping) or not prediction:
            raise ValueError(f"prediction for sample {sample_id!r} must be a non-empty task mapping")
        _validate_prediction_payload(prediction, path=f"prediction[{sample_id}]")
        planning = prediction.get("planning")
        if planning is not None:
            if not isinstance(planning, Mapping):
                raise ValueError(f"sample {sample_id!r} planning prediction must be a mapping")
            _validate_planning(planning, sample_id=sample_id)
        records.append(
            {"sample_id": sample_id, "predictions": _json_value(prediction)}
        )
    return records


__all__ = ["build_prediction_records"]
