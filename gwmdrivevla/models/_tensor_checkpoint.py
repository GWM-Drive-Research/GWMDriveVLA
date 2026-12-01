# Modified for GWMDriveVLA: package namespace and integration names.
"""Strict native tensor loading for the ReCogDrive and MindDrive integrations."""

from collections.abc import Mapping
from pathlib import Path
import pickle

import torch

from gwmdrivevla.utils.config import ModelConfigError


def load_tensor_checkpoint(module, path, *, prefixes=(), ignore_prefixes=(), trusted=False):
    source = Path(path).expanduser()
    if not source.is_file():
        raise ModelConfigError(f"Checkpoint does not exist: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=not trusted)
    except pickle.UnpicklingError as exc:
        raise ModelConfigError(
            f"Restricted checkpoint loading failed for {source}. Only for a verified official "
            "asset, set MODEL.TRUST_CHECKPOINT: true; never enable this for untrusted files."
        ) from exc
    if not isinstance(payload, Mapping):
        raise ModelConfigError("Official checkpoint must contain a tensor mapping")
    if {"model", "optimizers", "global_step"}.issubset(payload):
        raise ModelConfigError("Use --resume/--checkpoint for framework checkpoints")
    state = payload.get("state_dict", payload.get("module", payload))
    if not isinstance(state, Mapping) or not state:
        raise ModelConfigError("Official checkpoint has no state_dict")
    normalized = {}
    for original, tensor in state.items():
        if not isinstance(original, str) or not isinstance(tensor, torch.Tensor):
            raise ModelConfigError("Checkpoint state_dict must map string keys to tensors")
        name = original
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix) :]
        if name.startswith(ignore_prefixes):
            continue
        if name in normalized:
            raise ModelConfigError(f"Checkpoint key collision after prefix removal: {name}")
        normalized[name] = tensor
    expected = module.state_dict()
    missing = sorted(set(expected) - set(normalized))
    unexpected = sorted(set(normalized) - set(expected))
    mismatched = [
        name
        for name in expected.keys() & normalized.keys()
        if expected[name].shape != normalized[name].shape
    ]
    if missing or unexpected or mismatched or not normalized:
        raise ModelConfigError(
            f"Native checkpoint mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}, shape_mismatch={mismatched[:8]}"
        )
    module.load_state_dict(normalized, strict=True)
    return {"path": str(source.resolve()), "matched_keys": len(normalized)}
