"""Ground-truth providers kept separate from model prediction records."""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class GroundTruthProvider(ABC):
    @abstractmethod
    def get(self, sample_id: str, task: str) -> Mapping[str, Any]:
        """Return one task target for one sample."""

    def sample_ids(self) -> frozenset[str] | None:
        """Return the exact indexed token set when the provider can expose it."""
        return None


class DatasetGroundTruthProvider(GroundTruthProvider):
    """Index targets already produced by canonical Dataset Tasks."""

    def __init__(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        expected_sample_ids: Sequence[str] | None = None,
    ) -> None:
        self._records: dict[str, Mapping[str, Any]] = {}
        for index, sample in enumerate(samples):
            meta = sample.get("meta") if isinstance(sample, Mapping) else None
            targets = sample.get("targets") if isinstance(sample, Mapping) else None
            if not isinstance(meta, Mapping) or not isinstance(targets, Mapping):
                raise ValueError(f"sample at index {index} is not a canonical Dataset sample")
            sample_id = meta.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"sample at index {index} requires meta.sample_id")
            if sample_id in self._records:
                raise ValueError(f"duplicate ground-truth sample_id: {sample_id}")
            self._records[sample_id] = targets
        if expected_sample_ids is None:
            self._expected_sample_ids = frozenset(self._records)
        else:
            values = [str(value) for value in expected_sample_ids]
            self._expected_sample_ids = frozenset(values)
            if len(self._expected_sample_ids) != len(values):
                raise ValueError("expected ground-truth sample IDs contain duplicates")
            extra = set(self._records) - self._expected_sample_ids
            if extra:
                raise ValueError(
                    "loaded ground-truth samples are outside the expected split: "
                    f"{sorted(extra)[:5]}"
                )

    def get(self, sample_id: str, task: str) -> Mapping[str, Any]:
        try:
            targets = self._records[sample_id]
        except KeyError as exc:
            raise KeyError(f"ground truth has no sample_id {sample_id!r}") from exc
        try:
            target = targets[task]
        except KeyError as exc:
            raise KeyError(
                f"ground truth sample {sample_id!r} has no task {task!r}"
            ) from exc
        if not isinstance(target, Mapping):
            raise ValueError(f"ground truth {sample_id!r}/{task} must be a mapping")
        evaluation = target.get("evaluation")
        if evaluation is not None:
            if not isinstance(evaluation, Mapping):
                raise ValueError(
                    f"ground truth {sample_id!r}/{task}.evaluation must be a mapping"
                )
            return evaluation
        return target

    def sample_ids(self) -> frozenset[str]:
        return self._expected_sample_ids


class AssetGroundTruthProvider(GroundTruthProvider):
    """Read trusted token-keyed JSON or pickle evaluation assets."""

    def __init__(self, path: str | Path, *, dataset: str, split: str) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError(f"ground-truth asset does not exist: {self.path}")
        payload = self._load(self.path)
        if not isinstance(payload, Mapping):
            raise ValueError("ground-truth asset root must be a mapping")
        manifest = payload.get("manifest")
        if manifest is not None:
            if not isinstance(manifest, Mapping):
                raise ValueError("ground-truth asset manifest must be a mapping")
            for field, expected in (("dataset", dataset), ("split", split)):
                actual = manifest.get(field)
                if actual != expected:
                    raise ValueError(
                        f"ground-truth asset {field} mismatch: expected {expected!r}, got {actual!r}"
                    )
            records = payload.get("records")
        else:
            records = payload
        if not isinstance(records, Mapping):
            raise ValueError("ground-truth asset records must be a mapping")
        self._records = {str(key): value for key, value in records.items()}

    @staticmethod
    def _load(path: Path) -> Any:
        if path.suffix.lower() == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix.lower() in {".pkl", ".pickle", ".pth"}:
            with path.open("rb") as handle:
                return pickle.load(handle)  # noqa: S301 - evaluation assets are trusted local files
        raise ValueError(f"unsupported ground-truth asset format: {path.suffix}")

    def get(self, sample_id: str, task: str) -> Mapping[str, Any]:
        try:
            record = self._records[sample_id]
        except KeyError as exc:
            raise KeyError(f"ground truth has no sample_id {sample_id!r}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"ground truth record {sample_id!r} must be a mapping")
        try:
            target = record[task]
        except KeyError as exc:
            raise KeyError(
                f"ground truth sample {sample_id!r} has no task {task!r}"
            ) from exc
        if not isinstance(target, Mapping):
            raise ValueError(f"ground truth {sample_id!r}/{task} must be a mapping")
        return target

    def sample_ids(self) -> frozenset[str]:
        return frozenset(self._records)


__all__ = [
    "AssetGroundTruthProvider",
    "DatasetGroundTruthProvider",
    "GroundTruthProvider",
]
