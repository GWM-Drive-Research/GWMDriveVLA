"""Opt-in exact cursor/RNG replay for finite, zero-worker map-style loaders.

Dataset access must be free of mutable external side effects. Reconstructing an
iterator reads already-consumed items but restores RNG before the next item.
Callers name their immutable data revision with REPLAY_DATA_ID.
"""

from __future__ import annotations

import random
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, RandomSampler, SequentialSampler


def _qualified(obj):
    value = obj if callable(obj) and hasattr(obj, "__qualname__") else type(obj)
    return f"{value.__module__}.{value.__qualname__}"


def _identity_hash(value):
    def encode(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, range):
            return list(item)
        raise ValueError(f"exact replay identity cannot serialize {_qualified(item)}")
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",", ":"),
                                    allow_nan=False,default=encode).encode()).hexdigest()


def _dataset_identity(dataset):
    if dataset is None:
        return None
    result = {"class":_qualified(dataset),"length":len(dataset),
              "config":getattr(dataset,"config",None)}
    for name in ("sample_ids","bucket_ids","source_shard_ids","indices"):
        value = getattr(dataset,name,None)
        result[name] = value() if callable(value) else value
    if hasattr(dataset,"dataset"):
        result["wrapped"] = _dataset_identity(dataset.dataset)
    if hasattr(dataset,"datasets"):
        result["children"] = [_dataset_identity(child) for child in dataset.datasets]
    return result


def _precision_identity(trainer):
    # BF16 autocast has no enabled GradScaler, so scaler state alone cannot
    # distinguish it from FP32. Record effective runtime settings as well as
    # the request, including backend switches that change arithmetic.
    model = trainer.model
    result = {
        "device_type": trainer.device.type,
        "autocast_enabled": trainer._amp_enabled,
        "autocast_dtype": str(trainer.amp_dtype) if trainer._amp_enabled else None,
        "parameter_dtypes": sorted({str(value.dtype) for value in model.parameters()}),
        "buffer_dtypes": sorted({str(value.dtype) for value in model.buffers()}),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if trainer.device.type == "cuda":
        result["cuda_matmul"] = {name: getattr(torch.backends.cuda.matmul, name) for name in (
            "allow_tf32", "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction")}
        result["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
    return result


def capture_rng(loader):
    state = np.random.get_state()
    generators = {}
    for name, obj in (("loader", loader), ("sampler", getattr(loader, "sampler", None))):
        generator = getattr(obj, "generator", None)
        if generator is not None:
            generators[name] = generator.get_state()
    return {"python": random.getstate(),
            "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "generators": generators}


def restore_rng(state, loader):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("exact replay CUDA device count differs")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    for name, value in state["generators"].items():
        obj = loader if name == "loader" else loader.sampler
        obj.generator.set_state(value.cpu())


class ReplayState:
    def __init__(self, trainer):
        self.trainer = trainer
        self.epoch = 0
        self.batch = 0
        self.epoch_rng = None
        self.settings()  # Fail unsupported lifecycle settings before training.

    def settings(self):
        trainer, loader = self.trainer, self.trainer.train_loader
        cfg = trainer.config.get("TRAINER", {})
        identity = cfg.get("REPLAY_DATA_ID")
        if not isinstance(identity, str) or not identity:
            raise ValueError("exact replay requires immutable TRAINER.REPLAY_DATA_ID")
        if getattr(loader, "num_workers", 0) != 0:
            raise ValueError("exact replay requires num_workers=0; worker RNG replay is unsupported")
        if not isinstance(loader, (DataLoader, list, tuple)):
            raise ValueError("exact replay requires a finite DataLoader or sequence")
        sampler = getattr(loader, "sampler", None)
        from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
        if isinstance(loader, DataLoader):
            if type(sampler) not in {SequentialSampler, RandomSampler, DistributedSampler, NativeSourceSampler}:
                raise ValueError("exact replay does not support this source sampler")
            if type(loader.batch_sampler) is not BatchSampler:
                raise ValueError("exact replay does not support custom batch samplers")
        count = len(loader)
        if count <= 0:
            raise ValueError("exact replay requires nonempty finite data")
        dataset = getattr(loader, "dataset", None)
        source_sampling = None
        if type(sampler) is NativeSourceSampler:
            source_sampling = {name:getattr(sampler,name) for name in (
                "strategy","probabilities","groups","group_shards","shuffle_buffer_size",
                "max_samples","training","rank","world_size")}
        generators = {name:obj.generator.initial_seed() for name,obj in (
            ("loader",loader),("sampler",sampler)) if getattr(obj,"generator",None) is not None}
        # The revision label is necessary for external content changes, but it
        # cannot mask a changed physical source, mix, horizon, transform or loader.
        config_identity = {key:trainer.config.get(key) for key in (
            "DATA","DATA_CONFIG","DATASET","DATALOADER","SEED","RANDOMNESS","MODEL","OPTIMIZATION")}
        config_identity["run_seed"] = trainer.config.get("RUN",{}).get("SEED")
        config_identity["schedule"] = {key:cfg.get(key) for key in (
            "MAX_STEPS","EPOCHS","AMP","AMP_DTYPE","MODEL_DTYPE","MAX_GRAD_NORM")}
        return {"version": 2, "data_id": identity,
                "precision":_precision_identity(trainer),
                "config_sha256":_identity_hash(config_identity),
                "dataset_sha256":_identity_hash(_dataset_identity(dataset)),
                "source_sampling_sha256":_identity_hash(source_sampling),
                "loader_class":_qualified(loader),
                "collate":_qualified(loader.collate_fn) if isinstance(loader,DataLoader) else None,
                "batch_size": getattr(loader, "batch_size", None),
                "drop_last": getattr(loader, "drop_last", False),
                "sampler": _qualified(sampler),
                "sampler_seed": getattr(sampler, "seed", None),
                "sampler_shuffle": getattr(sampler, "shuffle", None),
                "sampler_rank": getattr(sampler,"rank",None),
                "sampler_replicas": getattr(sampler,"num_replicas",None),
                "sampler_drop_last": getattr(sampler,"drop_last",None),
                "replacement": getattr(sampler, "replacement", None),
                "num_samples": getattr(sampler, "num_samples", None),
                "generators": generators,
                "world_size": trainer.distributed.world_size,
                "accumulation": trainer.gradient_accumulation_steps,
                "flush_partial": cfg.get("FLUSH_PARTIAL_ACCUMULATION", True),
                "scheduler_interval": trainer.scheduler_interval}

    def iterator(self):
        loader = self.trainer.train_loader
        if self.epoch_rng is None:
            self.epoch_rng = capture_rng(loader)
            return iter(loader)
        current = capture_rng(loader)
        restore_rng(self.epoch_rng, loader)
        iterator = iter(loader)
        for _ in range(self.batch):
            next(iterator)
        restore_rng(current, loader)
        return iterator

    def advance(self):
        self.batch += 1

    def next_epoch(self):
        self.epoch += 1
        self.batch = 0
        self.epoch_rng = None

    def state_dict(self):
        return {"settings": self.settings(), "epoch": self.epoch, "batch": self.batch,
                "epoch_rng": self.epoch_rng, "rng": capture_rng(self.trainer.train_loader)}

    def metadata(self):
        settings = self.settings()  # A request flag alone never proves support.
        return {"exact_resume_requested":True,"exact_resume_supported":True,
                "replay_validation":"validated","replay_state_version":settings["version"],
                "replay_settings_sha256":_identity_hash(settings),
                "replay_limits":"finite known sampler; num_workers=0; immutable data revision; unchanged runtime/world size"}

    def validate(self, state):
        if not isinstance(state, Mapping) or state.get("settings") != self.settings():
            raise ValueError("exact replay settings or data identity mismatch")
        for name in ("epoch", "batch"):
            if type(state.get(name)) is not int or state[name] < 0:
                raise ValueError("invalid exact replay cursor")
        loader = self.trainer.train_loader
        sampler = getattr(loader,"sampler",None)
        previous_epoch = getattr(sampler,"epoch",None)
        try:
            if hasattr(sampler,"set_epoch"):
                sampler.set_epoch(state["epoch"])
            batch_count = len(loader)
        finally:
            if previous_epoch is not None:
                sampler.set_epoch(previous_epoch)
        if state["batch"] > batch_count:
            raise ValueError("invalid exact replay batch cursor")
        if state["batch"] and state.get("epoch_rng") is None:
            raise ValueError("exact replay epoch RNG missing")

    def load_state_dict(self, state):
        self.validate(state)
        self.epoch, self.batch, self.epoch_rng = state["epoch"], state["batch"], state["epoch_rng"]
        restore_rng(state["rng"], self.trainer.train_loader)
