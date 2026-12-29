"""Thin inference adapter around NVIDIA's unmodified checkpoint and sampler."""
import numpy as np
import torch

from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

GITHUB_COMMIT = "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
HF_REPOSITORY = "nvidia/Alpamayo2-Edge"
HF_COMMIT = "f8951d095de3589b3face1dec3f4394c8ecedb38"


def validate_config(config):
    full = normalized_config(config)
    model = model_config(full)
    settings = dict(model.get("CONFIG", {}))
    if str(full.get("RUN", {}).get("MODE", "eval")).lower() == "train":
        raise ModelConfigError("Alpamayo2Edge is inference-only; no training recipe is substituted")
    if settings.get("NUM_TRAJ_SAMPLES", 1) != 1:
        raise ModelConfigError("Unified evaluation uses one sample; official minADE_6 is a separate protocol")
    if settings.get("DTYPE", "bfloat16") not in {"bfloat16", "float32"}:
        raise ModelConfigError("Use the official bfloat16 or float32 inference path")
    if settings.get("ATTN_IMPLEMENTATION", "sdpa") not in {"sdpa", "flash_attention_2"}:
        raise ModelConfigError("Unsupported native attention implementation")
    if int(settings.get("DIFFUSION_STEPS", 10)) <= 0 or int(settings.get("MAX_GENERATION_LENGTH", 256)) <= 0:
        raise ModelConfigError("Diffusion steps and generation length must be positive")
    return model, settings


def planning_prediction(xyz, rotations, reasoning=None):
    xyz = np.asarray(xyz, dtype=np.float32)
    rotations = np.asarray(rotations, dtype=np.float32)
    if xyz.shape != (64, 3) or rotations.shape != (64, 3, 3) or not np.isfinite(xyz).all() or not np.isfinite(rotations).all():
        raise ValueError("Expected finite native 64x3 positions and 64x3x3 rotations")
    yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    trajectory = np.column_stack((xyz[:, :2], yaw))
    return {
        "planning": {
            "trajectory": trajectory.tolist(),
            "representation": "absolute",
            "coordinate_system": "x_forward_y_left_z_up",
            "interval_seconds": 0.1,
        },
        "alpamayo2edge": {
            "xyz": xyz.tolist(), "rotations": rotations.tolist(),
            "reasoning": reasoning, "horizon_seconds": 6.4,
            "first_future_time_seconds": 0.1, "num_samples": 1,
            "official_minADE6_not_computed": True,
        },
    }


class Model(BaseModel):
    def __init__(self, config, *, native_model, device, loading_info=None):
        super().__init__(config)
        _, self.settings = validate_config(config)
        self.native_model = native_model
        self.native_device = torch.device(device)
        self.loading_info = loading_info or {}

    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        model, settings = validate_config(config)
        try:
            from alpamayo2_edge.checkpoint import load_model
        except ImportError as exc:
            raise ModelConfigError("Install official Alpamayo 2 Edge in its isolated Python3.12 environment; see environments/alpamayo2edge.txt") from exc
        native, info = load_model(
            str(model.get("ASSET_ROOT", HF_REPOSITORY)),
            device=str(device), dtype=settings.get("DTYPE", "bfloat16"),
            attn_implementation=settings.get("ATTN_IMPLEMENTATION", "sdpa"),
            revision=settings.get("REVISION", HF_COMMIT),
            local_files_only=bool(settings.get("LOCAL_FILES_ONLY", True)),
        )
        return cls(config, native_model=native, device=device, loading_info=info).eval()

    @torch.inference_mode()
    def forward(self, batch):
        from alpamayo2_edge.helper import prepare_model_inputs, to_device
        from alpamayo2_edge.inference import predict, validate_predictions

        settings = {
            "seed": int(self.settings.get("SEED", 43)),
            "top_p": 0.98, "top_k": None, "temperature": 0.6,
            "num_traj_sets": 1, "num_traj_samples": 1,
            "max_generation_length": int(self.settings.get("MAX_GENERATION_LENGTH", 256)),
            "diffusion_kwargs": {"inference_step": int(self.settings.get("DIFFUSION_STEPS", 10))},
        }
        predictions = []
        for sample in batch["samples"]:
            inputs = to_device(prepare_model_inputs(sample.data, self.native_model.config, self.native_model.tokenizer), device=str(self.native_device))
            xyz, rotations, extra = predict(self.native_model, inputs, settings, str(self.native_device))
            validate_predictions(xyz, rotations, 1, 1)
            cot = extra.get("cot")
            if isinstance(cot, np.ndarray):
                cot = cot.tolist()
            predictions.append(planning_prediction(xyz[0, 0, 0].float().cpu().numpy(), rotations[0, 0, 0].float().cpu().numpy(), cot))
        return predictions

    def get_checkpoint_metadata(self):
        return {"official_github_commit": GITHUB_COMMIT, "hf_repository": HF_REPOSITORY,
                "hf_commit": self.settings.get("REVISION", HF_COMMIT),
                "num_samples": 1, "diffusion_steps": self.settings.get("DIFFUSION_STEPS", 10),
                "seed": self.settings.get("SEED", 43), "loading_info": self.loading_info}
