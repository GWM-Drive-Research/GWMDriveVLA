"""Strict native checkpoint loading, including shared aliases and safe shards."""
from __future__ import annotations

import json
from pathlib import Path

import torch


def _mapped(key, targets):
    if key.startswith("module."):
        key = key[len("module."):]
    if key not in targets and "seqmv_model." + key in targets:
        key = "seqmv_model." + key
    for name in ("scene_encoder", "camera_embedding", "timestep_embedder"):
        if key.startswith(name + "."):
            key = "seqmv_model." + key
        old = f"seqmv_model.{name}."
        if key.startswith(old):
            key = f"seqmv_model.flex_pipeline.{name}." + key[len(old):]
            break
    return key


def _inventory(path):
    path = Path(path)
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            files = {}
            for key,name in mapping.items():
                file = (path/name).resolve()
                if not file.is_relative_to(path.resolve()) or file.suffix != ".safetensors" or not file.is_file():
                    raise ValueError(f"Invalid checkpoint shard {name!r}")
                files.setdefault(file,[]).append(key)
            return files
        for name in ("model.safetensors", "pytorch_model.bin"):
            if (path/name).is_file():
                path = path/name
                break
        else:
            raise ValueError("Checkpoint directory has no native weights")
    return {path:None}


def load_native_checkpoint(model, path):
    """Validate all names/shapes before copying; no broad strict=False fallback."""
    targets = dict(model.state_dict(keep_vars=True))
    tensors = {}
    for file,keys in _inventory(path).items():
        if file.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(file),framework="pt",device="cpu") as shard:
                if keys is not None and set(keys) != set(shard.keys()):
                    raise ValueError(f"Checkpoint shard inventory differs from index: {file.name}")
                for key in keys if keys is not None else shard.keys():
                    if key in tensors:
                        raise ValueError(f"Duplicate checkpoint key {key}")
                    tensors[key] = shard.get_tensor(key)
        else:
            state = torch.load(file,map_location="cpu",weights_only=True)
            if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):
                raise ValueError("Native checkpoint must be a tensor state_dict, not a framework resume file")
            tensors.update(state)
    assignments, missing, unexpected = {}, [], []
    covered = {}
    for original,value in tensors.items():
        key = _mapped(original,targets)
        if key not in targets:
            unexpected.append(original)
            continue
        target = targets[key]
        if target.shape != value.shape:
            raise ValueError(f"Checkpoint shape mismatch for {key}: {tuple(value.shape)} != {tuple(target.shape)}")
        identity = (target.data_ptr(),target.storage_offset(),tuple(target.shape),tuple(target.stride()))
        if identity in covered and not torch.equal(value,covered[identity]):
            raise ValueError(f"Conflicting checkpoint aliases for {key}")
        covered[identity] = value
        assignments[key] = value
    for key,target in targets.items():
        identity = (target.data_ptr(),target.storage_offset(),tuple(target.shape),tuple(target.stride()))
        if identity not in covered:
            missing.append(key)
    if missing or unexpected:
        raise ValueError(f"Strict checkpoint mismatch: missing={missing}; unexpected={unexpected}")
    with torch.no_grad():
        for key,value in assignments.items():
            targets[key].copy_(value.to(targets[key]))
    return {"loaded":len(assignments),"aliased":len(targets)-len(assignments)}
