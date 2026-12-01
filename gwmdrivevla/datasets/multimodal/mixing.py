"""Dependency-light deterministic Dataset interleaving for AR/VQA co-training."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from ..errors import DatasetConfigError


class DatasetMixer(Iterable):
    """Interleave datasets by an integer ratio, optionally cycling short ones."""

    def __init__(self, datasets: Sequence[Sequence], ratio=None, *, repeat_shorter=False):
        self.datasets = tuple(datasets)
        if not self.datasets:
            raise DatasetConfigError("DatasetMixer requires at least one Dataset")
        self.ratio = tuple(int(value) for value in (ratio or [1] * len(self.datasets)))
        if len(self.ratio) != len(self.datasets) or any(value <= 0 for value in self.ratio):
            raise DatasetConfigError("DatasetMixer ratio must contain one positive integer per Dataset")
        self.repeat_shorter = bool(repeat_shorter)

    def __iter__(self):
        if self.repeat_shorter:
            cycles = max(
                (math.ceil(len(dataset) / amount) if len(dataset) else 0)
                for dataset, amount in zip(self.datasets, self.ratio)
            )
            for cycle in range(cycles):
                for dataset, amount in zip(self.datasets, self.ratio):
                    if not dataset:
                        continue
                    for offset in range(amount):
                        yield dataset[(cycle * amount + offset) % len(dataset)]
            return

        positions = [0] * len(self.datasets)
        while True:
            produced = False
            for dataset_index, (dataset, amount) in enumerate(zip(self.datasets, self.ratio)):
                start = positions[dataset_index]
                stop = min(start + amount, len(dataset))
                for position in range(start, stop):
                    produced = True
                    yield dataset[position]
                positions[dataset_index] = stop
            if not produced:
                return

    def __len__(self):
        if not self.repeat_shorter:
            return sum(len(dataset) for dataset in self.datasets)
        cycles = max(
            (math.ceil(len(dataset) / amount) if len(dataset) else 0)
            for dataset, amount in zip(self.datasets, self.ratio)
        )
        return cycles * sum(
            amount for dataset, amount in zip(self.datasets, self.ratio) if len(dataset)
        )
