# Modified for GWMDriveVLA: package namespace and integration names.
"""Use the bundled Qwen-Drive planning implementation under the framework lifecycle."""

from pathlib import Path

import numpy as np
import torch

from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

GITHUB_COMMIT = "28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0"
HF_REPOSITORY = "Qwen/Qwen-Drive-1.0-4B"
HF_COMMIT = "28484089a7cc8c335cf5089fb0745cf7c49b6eaa"


def validate_config(config):
    config = normalized_config(config)
    model = model_config(config)
    settings = dict(model.get("CONFIG", {}))
    if str(config.get("RUN", {}).get("MODE", "eval")).lower() == "train":
        raise ModelConfigError(
            "QwenDrive is inference-only; official training is not integrated"
        )
    planner = settings.get("PLANNER", "rl")
    mode = settings.get("MODE", "reasoning_planning")
    if planner not in {"sft", "rl"}:
        raise ModelConfigError("QwenDrive PLANNER must be sft or rl")
    if mode not in {"direct_planning", "reasoning_planning"}:
        raise ModelConfigError(
            "QwenDrive MODE must be direct_planning or reasoning_planning"
        )
    if planner == "rl" and mode != "reasoning_planning":
        raise ModelConfigError("QwenDrive planner-rl requires reasoning_planning")
    if settings.get("NUM_SAMPLES", 1) != 1:
        raise ModelConfigError(
            "QwenDrive framework evaluation uses one sample; oracle best-of-N is separate"
        )
    if settings.get("DTYPE", "bfloat16") not in {"bfloat16", "float16", "float32"}:
        raise ModelConfigError("QwenDrive DTYPE must be bfloat16, float16 or float32")
    if settings.get("ATTN_IMPLEMENTATION", "flash_attention_2") not in {
        "sdpa",
        "flash_attention_2",
    }:
        raise ModelConfigError("QwenDrive attention must be sdpa or flash_attention_2")
    return model, settings


def planning_prediction(trajectory, reasoning):
    if torch.is_tensor(trajectory):
        trajectory = trajectory.detach().float().cpu().numpy()
    native = np.asarray(trajectory, dtype=np.float32)
    if native.shape != (50, 3) or not np.isfinite(native).all():
        raise ValueError("QwenDrive prediction must be finite [50,3] poses at 10Hz")
    # Official qwen_drive.trajectory.resample_10hz_to_2hz, 4s horizon.
    return {
        "planning": {
            "trajectory": native[4:40:5].tolist(),
            "representation": "absolute",
            "coordinate_system": "x_forward_y_left_z_up",
            "interval_seconds": 0.5,
        },
        "qwendrive": {
            "trajectory_10hz": native.tolist(),
            "interval_seconds": 0.1,
            "reasoning": reasoning,
            "num_samples": 1,
            "navsim_grid": "interp_2hz",
        },
    }


class QwenDriveModel(BaseModel):
    def __init__(self, config, *, native_model):
        super().__init__(config)
        _, self.settings = validate_config(config)
        self.native_model = native_model

    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        model, settings = validate_config(config)
        root = Path(model.get("ASSET_ROOT", "weights/Qwen-Drive-1.0-4B")).expanduser()
        if not (root / "config.json").is_file():
            raise ModelConfigError(f"QwenDrive weights missing config.json: {root}")
        planner = root / ("planner-" + settings.get("PLANNER", "rl"))
        try:
            from .native import QwenDriveForPlanning
        except ImportError as exc:
            raise ModelConfigError(
                "Install the QwenDrive dependency profile in environments/qwendrive.txt"
            ) from exc
        native = (
            QwenDriveForPlanning.from_pretrained(
                str(root),
                planner=str(planner),
                dtype=getattr(torch, settings.get("DTYPE", "bfloat16")),
                attn_implementation=settings.get(
                    "ATTN_IMPLEMENTATION", "flash_attention_2"
                ),
            )
            .to(device)
            .eval()
        )
        return cls(config, native_model=native).eval()

    @torch.inference_mode()
    def forward(self, batch):
        from .native import CAMERA_VIEWS, CameraFrame, DrivingScene, InferenceMode

        mode = InferenceMode(self.settings.get("MODE", "reasoning_planning"))
        output = []
        for entry in batch["scenes"]:
            scene = DrivingScene(
                views={
                    view: [CameraFrame(**frame) for frame in frames]
                    for view, frames in zip(CAMERA_VIEWS, entry["frames"], strict=True)
                },
                **{name: value for name, value in entry.items() if name != "frames"},
            )
            options = {"num_samples": 1}
            if self.settings.get("SEED") is not None:
                options["seed"] = int(self.settings["SEED"])
            if self.settings.get("NUM_STEPS") is not None:
                options["num_steps"] = int(self.settings["NUM_STEPS"])
            result = self.native_model.run(mode, scene=scene, **options)
            output.append(planning_prediction(result.trajectories[0], result.reasoning))
        return output

    def get_checkpoint_metadata(self):
        return {
            "official_github_commit": GITHUB_COMMIT,
            "hf_repository": HF_REPOSITORY,
            "hf_commit": HF_COMMIT,
            "planner": self.settings.get("PLANNER", "rl"),
        }


Model = QwenDriveModel
