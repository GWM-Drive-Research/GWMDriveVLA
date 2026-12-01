"""Dependency-light structured record loading."""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .errors import DatasetFormatError, MissingDataError, MissingDependencyError


def load_object(path: str | Path) -> Any:
    """Load a JSON, JSONL, pickle, NPZ, or torch checkpoint object."""

    source = Path(path).expanduser()
    if not source.is_file():
        raise MissingDataError(f"Dataset source file does not exist: {source}")
    suffixes = [suffix.lower() for suffix in source.suffixes]
    suffix = suffixes[-1] if suffixes else ""
    if suffix == ".json":
        return json.loads(source.read_text(encoding="utf-8-sig"))
    if suffix == ".jsonl":
        rows = []
        with source.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DatasetFormatError(f"Invalid JSONL at {source}:{line_number}: {exc}") from exc
        return rows
    if suffix in {".pkl", ".pickle"}:
        with source.open("rb") as stream:
            return pickle.load(stream)
    if suffix == ".npz":
        try:
            import numpy as np
        except ImportError as exc:
            raise MissingDependencyError("NumPy is required to read NPZ Dataset files") from exc
        with np.load(source, allow_pickle=True) as archive:
            return {key: archive[key] for key in archive.files}
    if suffix in {".pt", ".pth"}:
        try:
            import torch
        except ImportError as exc:
            raise MissingDependencyError("PyTorch is required to read PT/PTH Dataset files") from exc
        return torch.load(source, map_location="cpu", weights_only=False)
    raise DatasetFormatError(f"Unsupported Dataset source extension {suffix!r}: {source}")


def load_records(
    path: str | Path,
    *,
    return_metadata: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a record collection and normalize common official cache containers."""

    payload = load_object(path)
    metadata: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        if "infos" in payload:
            records = payload["infos"]
            raw_metadata = payload.get("metadata", {})
            metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {"value": raw_metadata}
        elif "records" in payload:
            records = payload["records"]
            raw_metadata = payload.get("metadata", {})
            metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {"value": raw_metadata}
        else:
            records = [payload]
    elif isinstance(payload, (list, tuple)):
        records = list(payload)
    else:
        raise DatasetFormatError(
            f"Dataset record collection must be a mapping or sequence, got {type(payload).__name__}"
        )
    normalized = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DatasetFormatError(
                f"Dataset record {index} from {path} must be a mapping, got {type(record).__name__}"
            )
        normalized.append(dict(record))
    if return_metadata:
        return normalized, metadata
    return normalized


def discover_record_files(path: str | Path, extensions: tuple[str, ...]) -> list[Path]:
    """Return deterministic files from a file or directory input."""

    source = Path(path).expanduser()
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise MissingDataError(f"Dataset source path does not exist: {source}")
    allowed = {extension.lower() for extension in extensions}
    return sorted(
        candidate
        for candidate in source.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in allowed
    )
