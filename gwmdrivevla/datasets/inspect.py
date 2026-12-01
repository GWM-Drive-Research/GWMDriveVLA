"""Dataset-only structural inspection used by local and server verification."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import build_dataset


def inspect_dataset_config(config, limit=3):
    dataset = build_dataset(config)
    count = min(max(int(limit), 0), len(dataset))
    samples = []
    for index in range(count):
        sample = dataset[index]
        samples.append({
            "index": index,
            "sample_id": sample["meta"]["sample_id"],
            "structure": describe_value(sample),
        })
    return {
        "dataset": dataset.dataset_name,
        "split": dataset.split,
        "source": dataset.reader.source_type,
        "length": len(dataset),
        "inspected": count,
        "samples": samples,
    }


def describe_value(value):
    if isinstance(value, Mapping):
        return {str(key): describe_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return {"type": "numpy", "shape": list(value.shape), "dtype": str(value.dtype)}
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        return {"type": "torch", "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, (list, tuple)):
        if len(value) <= 4:
            return [describe_value(item) for item in value]
        return {"type": type(value).__name__, "length": len(value), "head": [describe_value(item) for item in value[:2]]}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": type(value).__name__}
