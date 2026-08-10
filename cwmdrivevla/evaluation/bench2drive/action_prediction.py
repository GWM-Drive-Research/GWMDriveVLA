"""DriveMoE Bench2Drive open-loop action and router protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator
from ..metrics import (
    as_numpy,
    classification_metrics,
    mean_absolute_error,
    mean_squared_error,
)

CAMERA_CLASSES = 5
SCENARIO_CLASSES = 7
FIELDS = ("action", "trajectory", "camera_route", "scenario_route")


def _stack(payloads: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    try:
        return np.stack([as_numpy(payload[field]) for payload in payloads])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"action_prediction.{field} values must have matching shapes") from exc


def _threshold_accuracy(prediction: np.ndarray, target: np.ndarray, threshold: float) -> float:
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError("DriveMoE action prediction and target shapes must match")
    difference = np.abs(target - prediction).reshape(-1, target.shape[-1])
    return float(np.all(difference < threshold, axis=1).mean())


class DriveMoEActionEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None or not callable(getattr(self.ground_truth, "get", None)):
            raise ValueError("DriveMoE action evaluation requires a ground-truth provider")
        batch_size = self.protocol_config.get(
            "OFFICIAL_BATCH_SIZE", self.protocol_config.get("official_batch_size", 32)
        )
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("OFFICIAL_BATCH_SIZE must be a positive integer")
        self.batch_size = int(batch_size)
        thresholds = self.protocol_config.get(
            "ACTION_THRESHOLDS", self.protocol_config.get("action_thresholds", [0.05, 0.1, 0.2, 0.3, 0.5])
        )
        if (
            not isinstance(thresholds, Sequence)
            or isinstance(thresholds, (str, bytes))
            or not thresholds
            or not all(isinstance(value, Real) and value > 0 for value in thresholds)
        ):
            raise ValueError("ACTION_THRESHOLDS must be a non-empty positive numeric list")
        self.thresholds = tuple(float(value) for value in thresholds)

    @staticmethod
    def _validate(payload: Any, sample_id: str, owner: str) -> Mapping[str, Any]:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{owner} action_prediction for {sample_id!r} must be a mapping")
        missing = [field for field in FIELDS if field not in payload]
        if missing:
            raise ValueError(
                f"{owner} action_prediction for {sample_id!r} is missing {', '.join(missing)}"
            )
        return payload

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        predictions: list[Mapping[str, Any]] = []
        targets: list[Mapping[str, Any]] = []
        for record in records:
            sample_id = record["sample_id"]
            predictions.append(
                self._validate(
                    record["predictions"]["action_prediction"], sample_id, "prediction"
                )
            )
            targets.append(
                self._validate(
                    self.ground_truth.get(sample_id, "action_prediction"),
                    sample_id,
                    "target",
                )
            )

        batch_accuracy: dict[float, list[float]] = {value: [] for value in self.thresholds}
        batch_l1: list[float] = []
        batch_l2: list[float] = []
        for start in range(0, len(records), self.batch_size):
            prediction_batch = predictions[start : start + self.batch_size]
            target_batch = targets[start : start + self.batch_size]
            predicted_action = _stack(prediction_batch, "action")
            target_action = _stack(target_batch, "action")
            for threshold in self.thresholds:
                batch_accuracy[threshold].append(
                    _threshold_accuracy(predicted_action, target_action, threshold)
                )
            predicted_trajectory = _stack(prediction_batch, "trajectory")
            target_trajectory = _stack(target_batch, "trajectory")
            batch_l1.append(mean_absolute_error(predicted_trajectory, target_trajectory))
            # The pinned upstream calls torch.mse_loss and labels it "L2 loss".
            batch_l2.append(mean_squared_error(predicted_trajectory, target_trajectory))

        result = {
            f"action_accuracy_{threshold:g}": float(np.mean(values))
            for threshold, values in batch_accuracy.items()
        }
        result["trajectory_l1_loss"] = float(np.mean(batch_l1))
        result["trajectory_l2_loss"] = float(np.mean(batch_l2))
        for prefix, field, classes in (
            ("camera", "camera_route", CAMERA_CLASSES),
            ("scenario", "scenario_route", SCENARIO_CLASSES),
        ):
            report = classification_metrics(
                [target[field] for target in targets],
                [prediction[field] for prediction in predictions],
                num_classes=classes,
            )
            result.update({f"{prefix}_{name}": value for name, value in report.items()})
        return result


__all__ = ["DriveMoEActionEvaluator"]
