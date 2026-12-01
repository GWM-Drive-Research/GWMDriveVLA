# Modified for GWMDriveVLA: package namespace and integration names.
"""Lazy binding to the bundled official WAM-Flow agent.

The upstream repository is deliberately imported only when WAM-Flow is built with
complete assets. This keeps discovery, contract tests, and other model imports
independent from WAM-Flow's torch/xformers environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from gwmdrivevla.utils.config import ModelConfigError


UPSTREAM_COMMIT = "747dad929a419e11c7fb2fcbd57fec90e9e31a55"
DEFAULT_UPSTREAM_ROOT = "weights/wamflow"


@dataclass
class WAMFlowNativeOutput:
    trajectory: np.ndarray
    raw_text: str | None = None


def _path(config: dict[str, Any], key: str, default: str | None = None) -> Path:
    value = config.get(key, default)
    if not value:
        raise ModelConfigError(f"WAM-Flow MODEL.{key} is required")
    return Path(str(value)).expanduser()


def validate_asset_config(config: dict[str, Any]) -> dict[str, Path]:
    root = _path(config, "ASSET_ROOT", DEFAULT_UPSTREAM_ROOT)
    paths = {
        "root": root,
        "fudoki": _path(config, "FUDOKI_PATH", str(root / "pretrained_model/fudoki")),
        "wam_flow": _path(config, "WAM_FLOW_PATH", str(root / "pretrained_model/wam-flow")),
        "text_embedding": _path(
            config,
            "TEXT_EMBEDDING_PATH",
            str(root / "pretrained_model/fudoki/text_embedding.pt"),
        ),
        "image_embedding": _path(
            config,
            "IMAGE_EMBEDDING_PATH",
            str(root / "pretrained_model/fudoki/image_embedding.pt"),
        ),
        "heading_mlp": _path(
            config,
            "HEADING_MLP_PATH",
            str(root / "pretrained_model/wam-flow/best_model_epoch95.pt"),
        ),
    }
    required_files = {
        "fudoki_config": paths["fudoki"] / "config.json",
        "fudoki_index": paths["fudoki"] / "model.safetensors.index.json",
        "fudoki_shard_1": paths["fudoki"] / "model-00001-of-00002.safetensors",
        "fudoki_shard_2": paths["fudoki"] / "model-00002-of-00002.safetensors",
        "wam_flow_config": paths["wam_flow"] / "config.json",
        "wam_flow_weights": paths["wam_flow"] / "model.safetensors",
    }
    missing = [
        f"{name}={value}"
        for name, value in paths.items()
        if name != "root" and not value.exists()
    ]
    missing.extend(
        f"{name}={value}"
        for name, value in required_files.items()
        if not value.is_file()
    )
    if missing:
        raise ModelConfigError(
            "WAM-Flow assets are incomplete; missing "
            + "; ".join(missing)
            + ". Download the official Fudoki and WAM-Flow assets first."
        )
    return paths


def build_native_agent(config: dict[str, Any], *, device: Any) -> "WAMFlowRuntime":
    paths = validate_asset_config(config)
    try:
        from .native.agent import WamFlowAgent
        agent_class = WamFlowAgent
        agent = agent_class(
            fudoki_path=str(paths["fudoki"]),
            wam_flow_path=str(paths["wam_flow"]),
            text_embedding_path=str(paths["text_embedding"]),
            image_embedding_path=str(paths["image_embedding"]),
            heading_mlp_path=str(paths["heading_mlp"]),
            discrete_fm_steps=int(config.get("DISCRETE_FM_STEPS", 2)),
            seed=int(config.get("SEED", 99)),
            dtype=str(config.get("DTYPE", "default")),
        )
        # The official agent defaults to LOCAL_RANK. The framework owns the
        # selected device, so make the override explicit before initialization.
        agent.device = str(device)
        agent.initialize()
    except ModelConfigError:
        raise
    except Exception as exc:
        raise ModelConfigError(
            "Cannot initialize the official WAM-Flow agent. Check the dedicated "
            "WAM-Flow environment and its model assets."
        ) from exc
    return WAMFlowRuntime(agent)


class WAMFlowRuntime:
    """Adapt canonical records to the official WAM-Flow agent call shape."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def predict(self, sample: dict[str, Any]) -> WAMFlowNativeOutput:
        agent_input = SimpleNamespace(
            cameras=[SimpleNamespace(cam_f0=SimpleNamespace(image=sample["image_path"]))]
        )
        ego_status = SimpleNamespace(
            driving_command=np.asarray(sample["navigation_command"]),
            ego_velocity=np.asarray(sample["ego_velocity"]),
            ego_acceleration=np.asarray(sample["ego_acceleration"]),
        )
        scene = SimpleNamespace(
            scene_metadata=SimpleNamespace(num_history_frames=1),
            frames=[SimpleNamespace(ego_status=ego_status)],
        )
        output = self.agent.compute_trajectory(agent_input, scene)
        poses = getattr(output, "poses", output)
        trajectory = np.asarray(poses, dtype=np.float32)
        if trajectory.shape != (8, 3):
            raise ValueError(
                f"WAM-Flow native output must have shape [8,3] (x, y, heading), got {trajectory.shape}"
            )
        if not np.isfinite(trajectory).all():
            raise ValueError("WAM-Flow native output contains non-finite values")
        return WAMFlowNativeOutput(trajectory=trajectory.copy())


__all__ = [
    "DEFAULT_UPSTREAM_ROOT",
    "UPSTREAM_COMMIT",
    "WAMFlowNativeOutput",
    "WAMFlowRuntime",
    "build_native_agent",
    "validate_asset_config",
]
