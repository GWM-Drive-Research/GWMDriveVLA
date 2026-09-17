"""Opt-in process and DataLoader RNG policy; not a bitwise determinism claim."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping

from .config import ConfigError, normalized_config

_SEED_MODULUS = 2**32


def experiment_seed(config) -> int | None:
    run = normalized_config(config).get("RUN", {})
    if not isinstance(run, Mapping):
        raise ConfigError("RUN must be a mapping")
    seed = run.get("SEED")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _SEED_MODULUS
    ):
        raise ConfigError("RUN.SEED must be an integer in [0, 2**32), or null")
    return seed


def rank_seed(seed: int, rank: int) -> int:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ConfigError("random seed rank must be a non-negative integer")
    return (seed + rank) % _SEED_MODULUS


def training_sampler_seed(config) -> int:
    """Keep official sampler overrides common across ranks; otherwise use RUN.SEED."""
    value = normalized_config(config)
    loader = value.get("DATALOADER", {})
    if not isinstance(loader, Mapping):
        raise ConfigError("DATALOADER must be a mapping")
    base = experiment_seed(value)
    seed = loader.get("SAMPLER_SEED", 0 if base is None else base)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _SEED_MODULUS:
        raise ConfigError("DATALOADER.SAMPLER_SEED must be an integer in [0, 2**32)")
    return seed


def seed_worker(worker_id: int) -> None:
    """Extend PyTorch's worker seed to Python and NumPy; safe for spawn."""
    del worker_id
    import numpy as np
    import torch

    seed = torch.initial_seed() % _SEED_MODULUS
    random.seed(seed)
    np.random.seed(seed)


def seed_runtime(config, *, rank: int = 0, world_size: int = 1) -> dict:
    seed = experiment_seed(config)
    value = normalized_config(config)
    replay_requested = value.get("TRAINER", {}).get(
        "EXACT_REPLAY", str(value.get("MODEL", {}).get("NAME", "")).lower() == "rsvla"
    )
    replay = (
        {
            "exact_resume_requested": True,
            "exact_resume_supported": False,
            "replay_validation": "pending_trainer_validation",
        }
        if replay_requested
        else {}
    )
    if seed is None:
        return {"applied": False, "reason": "RUN.SEED is unset", **replay}
    effective = rank_seed(seed, rank)
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or not 0 <= rank < world_size
    ):
        raise ConfigError("random seed rank must be smaller than positive world_size")

    import numpy as np
    import torch

    random.seed(effective)
    np.random.seed(effective)
    torch.manual_seed(effective)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective)
    return {
        "applied": True,
        "base_seed": seed,
        "effective_seed": effective,
        "rank": rank,
        "world_size": world_size,
        "rank_policy": "(base_seed + rank) % 2**32",
        "distributed_sampler_seed": training_sampler_seed(config),
        "worker_policy": "torch.initial_seed() % 2**32 for Python and NumPy",
        "sample_id_invariant": False,
        "exact_resume_supported": False,
        **replay,
        "backend": {
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        },
    }
