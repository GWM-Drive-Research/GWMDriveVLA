"""Launch NVIDIA's joint trajectory SFT from the framework CLI."""

from __future__ import annotations

from collections.abc import Mapping
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from gwmdrivevla.utils.config import ConfigError, experiment_data_config, model_config

SFT_MODULE = "alpamayo2edge_sft.train_hf"


def _local_directory(value: Any, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"Set {field} to an existing local directory")
    directory = Path(value).expanduser().resolve()
    if not directory.is_dir():
        raise ConfigError(f"{field} directory does not exist: {directory}")
    return directory


def _path_override(name: str, path: Path) -> str:
    return f"{name}={json.dumps(path.as_posix(), ensure_ascii=False)}"


def build_command(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    resume: Path | None = None,
    max_steps: int | None = None,
    epochs: int | None = None,
    seed: int | None = None,
    print_config: bool = False,
) -> list[str]:
    model_root = _local_directory(model_config(config).get("ASSET_ROOT"), "MODEL.ASSET_ROOT")
    data = experiment_data_config(config)
    data_root = _local_directory(data.get("SOURCE", {}).get("ROOT"), "DATA.SOURCE.ROOT")
    processes = config.get("TRAINER", {}).get("NPROC_PER_NODE", 8)
    if type(processes) is not int or processes < 1:
        raise ConfigError("TRAINER.NPROC_PER_NODE must be a positive integer")

    output_dir = output_dir.expanduser().resolve()
    command = [sys.executable, "-u"]
    if not print_config:
        command.extend(["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(processes)])
    command.extend([
        "-m", SFT_MODULE, "--config-path", "pkg://alpamayo2edge_sft/configs",
        "--config-name", "sft_joint",
        _path_override("model.pretrained_model_name_or_path", model_root),
        _path_override("data.train_dataset.local_dir", data_root),
        _path_override("data.val_dataset.local_dir", data_root),
        _path_override("paths.output_dir", output_dir),
        _path_override("hydra.run.dir", output_dir / "hydra"),
    ])

    if resume is not None:
        checkpoint = _local_directory(resume, "--resume")
        command.append(_path_override("trainer.resume_from_checkpoint", checkpoint))
    if max_steps is not None:
        command.append(f"trainer.max_steps={max_steps}")
    if epochs is not None:
        command.append(f"trainer.num_train_epochs={epochs}")
    if seed is None:
        seed = config.get("RUN", {}).get("SEED")
    if seed is not None:
        if type(seed) is not int or seed < 0:
            raise ConfigError("Training seed must be a non-negative integer")
        command.append(f"seed={seed}")
    if print_config:
        command.extend(["--cfg", "job", "--resolve"])
    return command


def validate_environment(*, print_config: bool = False) -> None:
    if not print_config and ("LOCAL_RANK" in os.environ or "RANK" in os.environ):
        raise ConfigError("Launch Alpamayo 2 Edge with python tools/train.py; it starts torchrun")
    if importlib.util.find_spec("alpamayo2edge_sft") is None:
        raise ConfigError(
            "Install the official Alpamayo 2 Edge SFT recipe in its isolated environment. "
            "See docs/7.alpamayo2edge.md."
        )


def launch(command: list[str]) -> int:
    return subprocess.run(command, check=False).returncode
