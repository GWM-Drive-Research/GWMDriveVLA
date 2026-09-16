"""Finite HF streaming-style source ordering with epoch and rank delivery.

Unlike HF map-style unweighted interleave, streaming under-sampling may end
partway through a round. Native public streaming recipes use this behavior.
"""
from copy import deepcopy
from itertools import islice

import numpy as np

from ..errors import DatasetConfigError


def _random_batches(rng, size, probabilities=None):
    while True:
        # HF uses batches of 1000, including for buffer replacement. Consuming
        # one draw at a time changes the final buffer permutation RNG state.
        values = (rng.integers(0, size, size=1000) if probabilities is None else
                  rng.choice(size, size=1000, p=probabilities))
        yield from values


class NativeSourceSampler:
    """Rank-strided global source sequence, reconstructed on every iteration.

    Training drops up to world_size-1 global tail occurrences to give every rank
    equal lengths (``dropped_tail``); evaluation never pads or drops. Intentional
    over-sampling repeats remain source occurrences, not padding duplicates.
    """
    def __init__(self, dataset, *, strategy="concat", probabilities=None, bucket_order=None,
                 seed=0, shuffle_buffer_size=0, rank=0, world_size=1,
                 training=False, max_samples=None):
        self.dataset, self.strategy = dataset, str(strategy)
        if self.strategy not in {"concat", "interleave_under", "interleave_over"}:
            raise DatasetConfigError(f"Unsupported native mixing strategy: {strategy}")
        if self.strategy == "concat" and probabilities is not None:
            raise DatasetConfigError("concat does not use INTERLEAVE_PROBS")
        self.seed, self.epoch = int(seed), 0
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.rank, self.world_size, self.training = int(rank), int(world_size), bool(training)
        self.max_samples = None if max_samples is None else int(max_samples)
        if self.shuffle_buffer_size < 0 or self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise DatasetConfigError("Invalid native sampler buffer/rank/world_size")
        if self.max_samples is not None and self.max_samples < 1:
            raise DatasetConfigError("Native sampler MAX_SAMPLES must be positive")
        buckets = getattr(dataset, "bucket_ids", None)
        if buckets is None or len(buckets) != len(dataset):
            raise DatasetConfigError("rsvla_source sampler requires dataset bucket_ids")
        present = list(dict.fromkeys(buckets))
        order = present if bucket_order is None else list(bucket_order)
        if len(order) != len(set(order)) or set(order) != set(present):
            raise DatasetConfigError("BUCKET_ORDER must name each present bucket exactly once")
        if bucket_order is None and self.strategy != "concat":
            raise DatasetConfigError("Interleaving requires explicit BUCKET_ORDER")
        self.groups = [[i for i, bucket in enumerate(buckets) if bucket == name] for name in order]
        shard_ids = getattr(dataset, "source_shard_ids", [0] * len(dataset))
        if len(shard_ids) != len(dataset):
            raise DatasetConfigError("source_shard_ids must align with dataset rows")
        self.group_shards = []
        for group in self.groups:
            shards = {}
            for index in group:
                shards.setdefault(shard_ids[index], []).append(index)
            self.group_shards.append(list(shards.values()))
        self.probabilities = None if probabilities is None else np.asarray(probabilities, dtype=np.float64)
        if self.probabilities is not None and (self.probabilities.shape != (len(order),) or
                not np.isfinite(self.probabilities).all() or (self.probabilities <= 0).any() or
                not np.isclose(self.probabilities.sum(), 1.)):
            raise DatasetConfigError("INTERLEAVE_PROBS must be positive and sum to one, one per bucket")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        if self.epoch < 0:
            raise DatasetConfigError("Sampler epoch must be nonnegative")

    def _rng(self):
        rng = np.random.default_rng(self.seed)
        # HF only installs an epoch-effective generator through .shuffle().
        # Without shuffle, set_epoch does not reseed the cycling source RNG.
        if self.epoch and self.shuffle_buffer_size:
            seed = int(deepcopy(rng).integers(0, 2**63)) - self.epoch
            rng = np.random.default_rng(seed % (2**63))
        return rng

    def _mixed(self):
        groups = self.groups
        if self.shuffle_buffer_size:
            # Each child iterable shuffles its physical shards with an
            # independent copy of the SAME effective generator (HF semantics).
            groups = [[index for shard in self._rng().permutation(len(shards))
                       for index in shards[shard]] for shards in self.group_shards]
        if self.strategy == "concat":
            # HF's shuffled concatenation permutes source groups with a copied
            # generator before the independent child-shard and buffer shuffles.
            order = (self._rng().permutation(len(groups)) if self.shuffle_buffer_size
                     else range(len(groups)))
            for group in order:
                yield from groups[group]
            return
        positions, exhausted = [0] * len(groups), [False] * len(groups)
        choices = (_random_batches(self._rng(), len(groups), self.probabilities)
                   if self.probabilities is not None else None)
        count = 0
        while True:
            group = int(next(choices)) if choices is not None else count % len(groups)
            count += 1
            yield groups[group][positions[group]]
            positions[group] += 1
            if positions[group] == len(groups[group]):
                exhausted[group] = True
                positions[group] = 0
                if self.strategy == "interleave_under" or all(exhausted):
                    return

    def _global(self):
        values = self._mixed()
        if self.shuffle_buffer_size:
            values = self._buffer_shuffle(values)
        yield from islice(values, self.max_samples) if self.max_samples is not None else values

    def _buffer_shuffle(self, values):
        rng = self._rng()
        indices = _random_batches(rng, self.shuffle_buffer_size)
        buffer = []
        for value in values:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(value)
            else:
                index = int(next(indices))
                yield buffer[index]
                buffer[index] = value
        rng.shuffle(buffer)
        yield from buffer

    @property
    def dropped_tail(self):
        return sum(1 for _ in self._global()) % self.world_size if self.training else 0

    def __iter__(self):
        # A block-sized staging queue bounds memory and trims only the last
        # incomplete rank block. DataLoader dispatches indices to workers once.
        block = []
        for value in self._global():
            block.append(value)
            if len(block) == self.world_size:
                yield block[self.rank]
                block = []
        if not self.training and self.rank < len(block):
            yield block[self.rank]

    def __len__(self):
        count = sum(1 for _ in self._global())
        return count // self.world_size if self.training else len(range(self.rank, count, self.world_size))
