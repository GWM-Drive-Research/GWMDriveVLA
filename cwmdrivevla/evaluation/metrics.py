"""Dataset-independent numerical kernels used by benchmark protocols."""

from __future__ import annotations

from typing import Any

import numpy as np


def as_numpy(value: Any, *, dtype=None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def masked_l2_steps(prediction: Any, target: Any, mask: Any) -> np.ndarray:
    prediction_array = as_numpy(prediction, dtype=np.float64)
    target_array = as_numpy(target, dtype=np.float64)
    mask_array = as_numpy(mask, dtype=np.float64)
    if prediction_array.shape != target_array.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {prediction_array.shape} != {target_array.shape}"
        )
    if mask_array.ndim == prediction_array.ndim - 1:
        mask_array = mask_array[..., None]
    try:
        masked = (prediction_array - target_array) ** 2 * mask_array
    except ValueError as exc:
        raise ValueError(
            f"mask shape {mask_array.shape} is incompatible with trajectory {prediction_array.shape}"
        ) from exc
    return np.sqrt(masked[..., :2].sum(axis=-1))


def mean_absolute_error(prediction: Any, target: Any) -> float:
    prediction_array = as_numpy(prediction, dtype=np.float64)
    target_array = as_numpy(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape:
        raise ValueError("prediction and target shapes must match")
    return float(np.abs(prediction_array - target_array).mean())


def mean_squared_error(prediction: Any, target: Any) -> float:
    prediction_array = as_numpy(prediction, dtype=np.float64)
    target_array = as_numpy(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape:
        raise ValueError("prediction and target shapes must match")
    return float(((prediction_array - target_array) ** 2).mean())


def classification_metrics(
    target: Any, prediction: Any, *, num_classes: int
) -> dict[str, float]:
    target_array = as_numpy(target).astype(np.int64, copy=False).reshape(-1)
    prediction_array = as_numpy(prediction).astype(np.int64, copy=False).reshape(-1)
    if target_array.shape != prediction_array.shape or not len(target_array):
        raise ValueError("classification target and prediction must have equal non-empty shapes")
    if (
        (target_array < 0).any()
        or (target_array >= num_classes).any()
        or (prediction_array < 0).any()
        or (prediction_array >= num_classes).any()
    ):
        raise ValueError(f"classification labels must be in [0, {num_classes - 1}]")
    result = {"accuracy": float((target_array == prediction_array).mean())}
    f1_values = []
    precision_values = []
    recall_values = []
    for label in range(num_classes):
        true_positive = int(((target_array == label) & (prediction_array == label)).sum())
        false_positive = int(((target_array != label) & (prediction_array == label)).sum())
        false_negative = int(((target_array == label) & (prediction_array != label)).sum())
        support = int((target_array == label).sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[f"class_{label}_precision"] = precision
        result[f"class_{label}_recall"] = recall
        result[f"class_{label}_f1"] = f1
        result[f"class_{label}_support"] = float(support)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    result["macro_precision"] = float(np.mean(precision_values))
    result["macro_recall"] = float(np.mean(recall_values))
    result["macro_f1"] = float(np.mean(f1_values))
    return result


__all__ = [
    "as_numpy",
    "classification_metrics",
    "masked_l2_steps",
    "mean_absolute_error",
    "mean_squared_error",
]
