"""Canonical batch recursion used at trainer boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


_SECTIONS = {"meta", "sensors", "ego", "navigation", "features", "targets"}


def infer_batch_size(batch: Mapping[str, Any]) -> int:
    meta = batch.get("meta")
    if isinstance(meta, Mapping):
        sample_ids = meta.get("sample_id")
        if isinstance(sample_ids, (list, tuple)):
            return len(sample_ids)
        shape = getattr(sample_ids, "shape", ())
        if shape:
            return int(shape[0])
    raise ValueError("canonical batch requires collated meta.sample_id values")


def unbatch_canonical(batch: Mapping[str, Any]) -> list[dict[str, Any]]:
    if set(batch) != _SECTIONS:
        raise ValueError(
            f"canonical batch sections must be {sorted(_SECTIONS)}, got {sorted(batch)}"
        )
    batch_size = infer_batch_size(batch)
    return [_select(batch, index, batch_size) for index in range(batch_size)]


def _select(value: Any, index: int, batch_size: int) -> Any:
    if isinstance(value, Mapping):
        return {key: _select(item, index, batch_size) for key, item in value.items()}
    if isinstance(value, tuple) and len(value) == batch_size:
        return value[index]
    if isinstance(value, list) and len(value) == batch_size:
        return value[index]
    shape = getattr(value, "shape", ())
    if shape and int(shape[0]) == batch_size:
        return value[index]
    return value


def move_to_device(value: Any, device: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    to = getattr(value, "to", None)
    if callable(to):
        try:
            return to(device)
        except (TypeError, ValueError):
            return value
    return value


def detach_to_cpu(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: detach_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detach_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(item) for item in value)
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    return cpu() if callable(cpu) else value


__all__ = ["detach_to_cpu", "infer_batch_size", "move_to_device", "unbatch_canonical"]
