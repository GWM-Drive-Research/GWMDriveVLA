# Modified for GWMDriveVLA: package namespace and integration names.
"""GWMDriveVLA adapter for the official WAM-Flow NAVSIM agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from gwmdrivevla.engine.contracts import LossResult
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError

from .official_runtime import (
    UPSTREAM_COMMIT,
    WAMFlowNativeOutput,
    WAMFlowRuntime,
    build_native_agent,
)


@dataclass
class WAMFlowPrediction:
    sample_id: str
    trajectory: np.ndarray
    raw_text: str | None = None


@dataclass
class WAMFlowOutput:
    predictions: list[WAMFlowPrediction]


class WAMFlowModel(BaseModel):
    """Inference-only model with a standard planning prediction payload."""

    def __init__(self, config: Any, *, native_runtime: WAMFlowRuntime) -> None:
        super().__init__(config)
        self.native_runtime = native_runtime
        self.future_steps = int(self.model_config.get("FUTURE_STEPS", 8))
        self.interval_seconds = float(self.model_config.get("INTERVAL_SECONDS", 0.5))
        if self.future_steps != 8:
            raise ModelConfigError(
                "WAM-Flow natively predicts exactly 8 waypoints; set MODEL.FUTURE_STEPS=8"
            )

    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        runtime = build_native_agent(cls._model_config(config), device=device)
        return cls(config, native_runtime=runtime)

    @staticmethod
    def _model_config(config: Any) -> dict[str, Any]:
        from gwmdrivevla.utils.config import model_config

        return model_config(config)

    def forward(self, batch: dict[str, Any]) -> WAMFlowOutput:
        samples = batch.get("samples") if isinstance(batch, dict) else None
        if not isinstance(samples, list) or not samples:
            raise ValueError("WAM-Flow native batch must contain a non-empty 'samples' list")
        predictions = []
        for sample in samples:
            native = self.native_runtime.predict(sample)
            if not isinstance(native, WAMFlowNativeOutput):
                native = WAMFlowNativeOutput(np.asarray(native, dtype=np.float32))
            predictions.append(
                WAMFlowPrediction(
                    sample_id=str(sample["sample_id"]),
                    trajectory=native.trajectory,
                    raw_text=native.raw_text,
                )
            )
        return WAMFlowOutput(predictions)

    def get_loss(self, output, batch) -> LossResult:
        del output, batch
        raise NotImplementedError(
            "WAM-Flow integration is inference-only; upstream SFT training remains in the official repo"
        )

    def get_predictions(self, output, batch, canonical_batch=None):
        del batch, canonical_batch
        if not isinstance(output, WAMFlowOutput):
            raise TypeError("WAM-Flow get_predictions expects WAMFlowOutput")
        predictions = []
        for item in output.predictions:
            trajectory = torch.as_tensor(item.trajectory, dtype=torch.float32)
            if tuple(trajectory.shape) != (8, 3) or not torch.isfinite(trajectory).all():
                raise ValueError(
                    f"WAM-Flow prediction for {item.sample_id!r} must be finite [8,3] poses (x, y, heading)"
                )
            payload = {
                "planning": {
                    "trajectory": trajectory,
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": self.interval_seconds,
                },
                "aux": {"upstream_commit": UPSTREAM_COMMIT},
            }
            if item.raw_text is not None:
                payload["language"] = {"text": item.raw_text, "source": "wam-flow-native"}
            predictions.append(payload)
        return predictions

    def get_trainer_defaults(self):
        return {"MOVE_MODEL_TO_DEVICE": False, "BROADCAST_MODEL_ON_INIT": False}

    def get_checkpoint_metadata(self):
        return {
            "model": "wamflow",
            "upstream_commit": UPSTREAM_COMMIT,
            "future_steps": self.future_steps,
            "interval_seconds": self.interval_seconds,
        }

    def validate_checkpoint_metadata(self, metadata, *, context):
        if metadata != self.get_checkpoint_metadata():
            raise ModelConfigError(f"WAM-Flow {context}: incompatible checkpoint metadata")


Model = WAMFlowModel

__all__ = ["Model", "WAMFlowModel", "WAMFlowOutput", "WAMFlowPrediction"]
