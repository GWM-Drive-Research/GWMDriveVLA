# Modified for GWMDriveVLA: package namespace and integration names.
"""MindDrive native inference and explicit canonical prediction semantics."""

from collections.abc import Mapping

import torch

from gwmdrivevla.datasets.transforms.trajectory import convert_trajectory_xy
from gwmdrivevla.engine.contracts import LossResult
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError

from .official_runtime import construct_native, validate_config


class MindDriveModel(BaseModel):
    def __init__(self, config, *, native_model, pipeline=None, collate=None, box_type=None):
        super().__init__(config)
        validate_config(config)
        self.native_model = native_model
        self.native_pipeline = pipeline
        self.native_collate = collate
        self.native_box_type = box_type
        self._last_identity = None

    @classmethod
    def from_config(cls, config, *, device, distributed):
        native, pipeline, collate, box_type = construct_native(
            config, device=device, distributed=distributed
        )
        return cls(
            config, native_model=native, pipeline=pipeline, collate=collate, box_type=box_type
        )

    def forward(self, batch):
        if self.training:
            raise NotImplementedError("MindDrive canonical training/rollout is not integrated yet")
        identity = (str(batch["scene_id"]), float(batch["timestamp"]))
        if (
            self._last_identity is None
            or identity[0] != self._last_identity[0]
            or identity[1] <= self._last_identity[1]
        ):
            for name in ("pts_bbox_head", "map_head"):
                head = getattr(self.native_model, name, None)
                if head is not None and callable(getattr(head, "reset_memory", None)):
                    head.reset_memory()
        self._last_identity = None
        # A failed forward leaves identity unset, forcing a reset on the next call.
        output = self.native_model(dict(batch["data"]), return_loss=False)
        self._last_identity = identity
        return output

    def get_loss(self, output, batch):
        """Preserve native loss semantics for native-batch parity tests, not an IL claim."""
        del batch
        loss = output.get("loss") if isinstance(output, Mapping) else None
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("MindDrive native forward must supply its finite scalar loss")
        return LossResult(loss, {"native_loss": loss.detach()})

    def get_predictions(self, output, batch, canonical_batch=None):
        del batch, canonical_batch
        if not isinstance(output, list) or len(output) != 1:
            raise ValueError("MindDrive native inference must return exactly one sample")
        native = output[0].get("pts_bbox", {})
        trajectory = self._trajectory(native.get("ego_fut_preds"), "ego_fut_preds", 6)
        path = self._trajectory(native.get("pw_ego_fut_pred"), "pw_ego_fut_pred", 20)
        return [
            {
                "planning": {
                    "trajectory": trajectory,
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": 0.5,
                },
                "aux": {
                    "path_trajectory": path,
                    "path_parameterization": "spatial_not_temporal",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "native_text_out": output[0].get("text_out", []),
                },
            }
        ]

    @staticmethod
    def _trajectory(value, name, steps):
        if value is None:
            raise ValueError(f"MindDrive native output has no {name}; no zero-trajectory fallback")
        value = torch.as_tensor(value)
        if tuple(value.shape) != (steps, 2) or not torch.isfinite(value).all():
            raise ValueError(f"MindDrive {name} must be a finite [{steps},2] position sequence")
        return (
            convert_trajectory_xy(
                value,
                source_coordinate_system="x_right_y_forward",
                source_representation="absolute",
            )
            .detach()
            .float()
            .cpu()
        )

    def get_checkpoint_metadata(self):
        return {"model": "minddrive", "recipe": "qwen2_05b_inference_v1"}

    def validate_checkpoint_metadata(self, metadata, *, context):
        if metadata != self.get_checkpoint_metadata():
            raise ModelConfigError(f"MindDrive {context}: incompatible checkpoint recipe metadata")


Model = MindDriveModel
