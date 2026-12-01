"""Training policies for same-prompt GRPO and streaming temporal batches.

The temporal policy follows UniDriveVLA's GroupInBatchSampler: each global
batch slot strides through one shared infinite permutation stream and consumes
each assigned group in order. It requires an iteration-bounded training loop.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections import deque
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import Sampler, Subset

from .errors import DatasetConfigError
from .transformed import TransformedDataset
from .transforms.unidrivevla import sample_augmentation


class SamePromptSampler(Sampler):
    """Return the full epoch permutation on every rank, without padding."""

    def __init__(self, dataset, *, shuffle=True, seed=0):
        self.dataset, self.shuffle, self.seed = dataset, shuffle, int(seed)
        self.epoch = 0

    def __iter__(self):
        if not self.shuffle:
            return iter(range(len(self.dataset)))
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


def sequence_flags(dataset, split_num=1):
    """Read only metadata; split before projecting a Subset into local indices."""
    if isinstance(dataset, TransformedDataset):
        return sequence_flags(dataset.dataset, split_num)
    if isinstance(dataset, Subset):
        flags = sequence_flags(dataset.dataset, split_num)
        indices = list(dataset.indices)
        if any(b <= a for a, b in zip(indices, indices[1:])):
            raise DatasetConfigError("temporal Subset indices must be strictly increasing")
        return [flags[index] for index in indices]
    if split_num in ("all", -1):
        return list(range(len(dataset)))
    if not isinstance(split_num, int) or isinstance(split_num, bool) or split_num < 1:
        raise DatasetConfigError("SEQUENCES_SPLIT_NUM must be positive, -1, or 'all'")
    try:
        sequence_ids = dataset.sequence_ids
    except AttributeError as exc:
        raise DatasetConfigError("group_in_batch requires Dataset sequence_ids metadata") from exc
    if len(sequence_ids) != len(dataset):
        raise DatasetConfigError("sequence_ids metadata length must match Dataset length")
    flags = []
    group = 0
    for _, sequence in itertools.groupby(sequence_ids):
        size = sum(1 for _ in sequence)
        step = math.ceil(size / split_num)
        chunks = list(range(0, size, step))
        if len(chunks) != split_num:
            raise DatasetConfigError(
                f"sequence of {size} frames cannot produce {split_num} official split groups"
            )
        for start in chunks:
            flags.extend([group] * min(step, size - start))
            group += 1
    return flags


class SequenceAugmentedDataset:
    """Unpack sampler requests before Subset indexing; keep worker state stateless."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if not isinstance(index, Mapping):
            return self.dataset[index]
        sample = dict(self.dataset[index["idx"]])
        sample["meta"] = dict(sample["meta"])
        sample["meta"]["aug_config"] = copy.deepcopy(index["aug_config"])
        return sample

    def __getattr__(self, name):
        # During worker unpickling, dataset may not yet have been restored.
        if name.startswith("__") or name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


class GroupInBatchSampler(Sampler):
    """Infinite ordered groups with rank-strided batch slots and consistent aug.

    As upstream, len is the base dataset size, not a finite epoch length.
    set_epoch only records the epoch: restarting __iter__ continues the stream.
    Group permutations and geometry use the common seed (official launch does
    not offset the main-process seed by rank). A private geometry RNG prevents
    worker count and unrelated model-side NumPy draws from changing the stream.
    """

    is_infinite = True

    def __init__(self, dataset, *, batch_size, rank=0, world_size=1, seed=0,
                 sequences_split_num=1, data_aug_conf):
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise DatasetConfigError("invalid temporal batch size/rank/world size")
        if not isinstance(data_aug_conf, Mapping) or not data_aug_conf:
            raise DatasetConfigError("group_in_batch requires DATALOADER.DATA_AUG_CONF")
        self.data_aug_conf = {
            key.upper() if key.upper() in {"H", "W"} else key.lower(): value
            for key, value in data_aug_conf.items()
        }
        required = {"H", "W", "final_dim", "resize_lim", "bot_pct_lim", "rot_lim", "rot3d_range"}
        if required - self.data_aug_conf.keys():
            raise DatasetConfigError(f"DATA_AUG_CONF missing {sorted(required - self.data_aug_conf.keys())}")
        self.size, self.batch_size = len(dataset), batch_size
        self.rank, self.world_size, self.seed = rank, world_size, int(seed)
        self.global_batch_size = batch_size * world_size
        groups = {}
        for index, flag in enumerate(sequence_flags(dataset, sequences_split_num)):
            groups.setdefault(flag, []).append(index)
        self.groups = list(groups.values())
        if len(self.groups) < self.global_batch_size:
            raise DatasetConfigError(
                f"group_in_batch requires at least {self.global_batch_size} groups; got {len(self.groups)}"
            )
        self.streams = [itertools.islice(self._infinite_groups(), rank * batch_size + slot,
                                        None, self.global_batch_size) for slot in range(batch_size)]
        self.buffers = [deque() for _ in range(batch_size)]
        self.augmentations = [None] * batch_size
        self.rng = np.random.RandomState(self.seed % (2 ** 32))
        self.epoch = 0

    def _infinite_groups(self):
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.randperm(len(self.groups), generator=generator).tolist()

    def __iter__(self):
        while True:
            batch = []
            for slot in range(self.batch_size):
                self.rng.uniform()  # upstream skip-probability draw (recipe default: zero)
                if not self.buffers[slot]:
                    self.buffers[slot].extend(self.groups[next(self.streams[slot])])
                    self.rng.uniform()  # upstream sequence-flip draw (default: zero)
                    self.augmentations[slot] = sample_augmentation(self.data_aug_conf, True, self.rng)
                batch.append(dict(idx=self.buffers[slot].popleft(),
                                  aug_config=copy.deepcopy(self.augmentations[slot])))
            yield batch

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
