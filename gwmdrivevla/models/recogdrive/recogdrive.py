# Modified for GWMDriveVLA: package namespace and integration names.
"""Native ReCogDrive diffusion planning under the shared model lifecycle."""

from collections.abc import Mapping
from pathlib import Path

import torch

from gwmdrivevla.engine.contracts import LossResult
from gwmdrivevla.models._tensor_checkpoint import load_tensor_checkpoint
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config


def validate_config(config):
    model = model_config(config)
    settings = model.get("CONFIG", {})
    if settings.get("GRPO", False):
        raise ModelConfigError("ReCogDrive GRPO training is not integrated; use IL or evaluation")
    if str(settings.get("VLM_SIZE", "2b")).lower() != "2b":
        raise ModelConfigError("This ReCogDrive recipe is pinned to the 2B VLM and small DiT")
    if settings.get("TRAIN_BACKBONE", False):
        raise ModelConfigError("ReCogDrive currently trains the planner with a frozen VLM")
    if float(model.get("INTERVAL_SECONDS", 0.5)) != 0.5:
        raise ModelConfigError("The released ReCogDrive recipe predicts 8 poses at 0.5 seconds")
    if str(settings.get("SAMPLING_METHOD", "ddim")) != "ddim":
        raise ModelConfigError("Released ReCogDrive recipe requires DDIM sampling")
    unknown = set(settings) - {
        "GRPO",
        "VLM_SIZE",
        "TRAIN_BACKBONE",
        "SAMPLING_METHOD",
        "USE_CACHED_VLM",
    }
    if unknown:
        raise ModelConfigError(f"Unknown ReCogDrive MODEL.CONFIG keys: {sorted(unknown)}")
    return model, settings


def build_planner():
    try:
        from .native.recogdrive_diffusion_planner import (
            ReCogDriveDiffusionPlanner,
            ReCogDriveDiffusionPlannerConfig,
        )
    except ImportError as exc:
        raise ModelConfigError(
            "ReCogDrive planner requires its timm/transformers/diffusers environment; "
            "see docs/recogdrive_integration.md"
        ) from exc
    config = ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg={
            "num_heads": 8,
            "head_dim": 48,
            "num_layers": 16,
            "output_dim": 512,
            "dropout": 0.0,
            "attention_bias": True,
            "norm_eps": 1e-5,
            "interleave_attention": True,
        },
        action_dim=3,
        action_horizon=8,
        input_embedding_dim=384,
        sampling_method="ddim",
        num_inference_steps=5,
        grpo=False,
        vlm_size="small",
    )
    return ReCogDriveDiffusionPlanner(config)


class ReCogDriveModel(BaseModel):
    def __init__(self, config, *, action_head, backbone=None):
        super().__init__(config)
        _, settings = validate_config(config)
        self.action_head = action_head
        self.backbone = backbone
        self.cached = bool(settings.get("USE_CACHED_VLM", False))
        if not self.cached and backbone is None:
            raise ModelConfigError("ReCogDrive online mode requires its VLM backbone")
        if backbone is not None:
            backbone.requires_grad_(False)
            backbone.eval()

    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        config = normalized_config(config)
        model, settings = validate_config(config)
        root = Path(str(model.get("ASSET_ROOT", "weights/recogdrive"))).expanduser()
        checkpoint = model.get("CHECKPOINT")
        checkpoint_path = root / str(checkpoint) if checkpoint else None
        if checkpoint_path is not None and not checkpoint_path.is_file():
            raise ModelConfigError(
                f"ReCogDrive planner checkpoint does not exist: {checkpoint_path}"
            )
        mode = str(config.get("RUN", {}).get("MODE", "train")).lower()
        if mode != "train" and checkpoint_path is None:
            raise ModelConfigError("ReCogDrive evaluation requires MODEL.CHECKPOINT")
        cached = bool(settings.get("USE_CACHED_VLM", False))
        vlm_path = root / str(model.get("VLM_PATH", "ReCogDrive-VLM-2B"))
        if not cached and not (vlm_path / "config.json").is_file():
            raise ModelConfigError(f"ReCogDrive VLM directory has no config.json: {vlm_path}")
        planner = build_planner()
        if checkpoint_path is not None:
            load_tensor_checkpoint(
                planner,
                checkpoint_path,
                prefixes=("module.", "agent.", "action_head."),
                ignore_prefixes=("old_policy.", "backbone."),
                trusted=bool(model.get("TRUST_CHECKPOINT", False)),
            )
        backbone = None
        if not cached:
            try:
                from .native.recogdrive_backbone import RecogDriveBackbone

                backbone = RecogDriveBackbone("internvl", str(vlm_path.resolve()), str(device))
            except ImportError as exc:
                raise ModelConfigError(
                    "ReCogDrive VLM requires the documented InternVL environment"
                ) from exc
        return cls(config, action_head=planner, backbone=backbone)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, batch):
        from transformers.feature_extraction_utils import BatchFeature

        if self.cached:
            hidden = batch["last_hidden_state"]
        else:
            with torch.no_grad():
                hidden = self.backbone(
                    batch["pixel_values"], batch["questions"], batch["num_patches_list"]
                ).hidden_states[-1]
        parameter = next(self.action_head.parameters())
        hidden = hidden.to(device=parameter.device, dtype=parameter.dtype)
        history = batch["history_trajectory"].to(parameter).flatten(1)
        status = batch["status_feature"].to(parameter)
        inputs = {
            "state": torch.cat([status, history], dim=1),
            "his_traj": history,
            "status_feature": status,
        }
        if self.training:
            if "trajectory" not in batch:
                raise ValueError("ReCogDrive IL requires a complete 8x3 target trajectory")
            inputs["action"] = batch["trajectory"].to(parameter)
            return self.action_head(hidden, BatchFeature(inputs))
        return self.action_head.get_action(hidden, BatchFeature(inputs))

    def get_loss(self, output, batch):
        del batch
        loss = output.get("loss") if isinstance(output, Mapping) else None
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("ReCogDrive native planner must return a finite scalar loss")
        return LossResult(loss, {"diffusion_loss": loss.detach()})

    def get_predictions(self, output, batch, canonical_batch=None):
        del canonical_batch
        trajectory = output["pred_traj"]
        expected = (len(batch["history_trajectory"]), 8, 3)
        if tuple(trajectory.shape) != expected or not torch.isfinite(trajectory).all():
            raise ValueError(f"ReCogDrive pred_traj must be finite with shape {expected}")
        return [
            {
                "planning": {
                    "trajectory": value.detach().float().cpu(),
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": 0.5,
                }
            }
            for value in trajectory
        ]

    def get_checkpoint_metadata(self):
        return {"model": "recogdrive", "recipe": "2b_ddim_v1"}

    def validate_checkpoint_metadata(self, metadata, *, context):
        if metadata != self.get_checkpoint_metadata():
            raise ModelConfigError(f"ReCogDrive {context}: incompatible checkpoint recipe metadata")


Model = ReCogDriveModel
