"""Opt-in exact cursor/RNG replay for finite, zero-worker map-style loaders.

Dataset access must be free of mutable external side effects. Reconstructing an
iterator reads already-consumed items but restores RNG before the next item.
Callers name their immutable data revision with REPLAY_DATA_ID.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, RandomSampler, SequentialSampler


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
        if isinstance(loader, DataLoader):
            if type(sampler) not in {SequentialSampler, RandomSampler, DistributedSampler}:
                raise ValueError("exact replay does not support this source sampler")
            if type(loader.batch_sampler) is not BatchSampler:
                raise ValueError("exact replay does not support custom batch samplers")
        count = len(loader)
        if count <= 0:
            raise ValueError("exact replay requires nonempty finite data")
        dataset = getattr(loader, "dataset", None)
        sample_ids = getattr(dataset, "sample_ids", None)
        if callable(sample_ids):
            sample_ids = sample_ids()
        return {"version": 1, "data_id": identity, "batches": count,
                "sample_ids": list(sample_ids) if sample_ids is not None else None,
                "batch_size": getattr(loader, "batch_size", None),
                "drop_last": getattr(loader, "drop_last", False),
                "sampler": type(sampler).__name__,
                "sampler_seed": getattr(sampler, "seed", None),
                "sampler_shuffle": getattr(sampler, "shuffle", None),
                "replacement": getattr(sampler, "replacement", None),
                "num_samples": getattr(sampler, "num_samples", None),
                "generators": sorted(capture_rng(loader)["generators"]),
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

    def validate(self, state):
        if not isinstance(state, Mapping) or state.get("settings") != self.settings():
            raise ValueError("exact replay settings or data identity mismatch")
        for name in ("epoch", "batch"):
            if type(state.get(name)) is not int or state[name] < 0:
                raise ValueError("invalid exact replay cursor")
        if state["batch"] > len(self.trainer.train_loader):
            raise ValueError("invalid exact replay batch cursor")
        if state["batch"] and state.get("epoch_rng") is None:
            raise ValueError("exact replay epoch RNG missing")

    def load_state_dict(self, state):
        self.validate(state)
        self.epoch, self.batch, self.epoch_rng = state["epoch"], state["batch"], state["epoch_rng"]
        restore_rng(state["rng"], self.trainer.train_loader)
