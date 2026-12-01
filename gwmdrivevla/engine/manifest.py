# Modified for GWMDriveVLA: package integration and release scope.
"""Build reproducibility manifests for training, inference, and evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from gwmdrivevla.utils.config import normalized_config


_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_PATH_KEY_PARTS = (
    "PATH",
    "FILE",
    "ROOT",
    "CACHE",
    "CHECKPOINT",
    "ANN_",
    "ASSET",
    "VOCAB",
    "WEIGHT",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return sorted(value)
    if is_dataclass(value):
        return asdict(value)
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        default=_json_default,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    source = Path(path).expanduser()
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def path_metadata(
    path: str | Path,
    *,
    hash_file: bool = False,
    required: bool = False,
) -> dict[str, Any]:
    source = Path(path).expanduser()
    resolved = source.resolve(strict=False)
    result: dict[str, Any] = {"path": str(resolved)}
    try:
        stat = resolved.stat()
    except OSError as exc:
        if required:
            raise FileNotFoundError(f"required manifest input does not exist: {resolved}") from exc
        result.update({"exists": False, "error": f"{type(exc).__name__}: {exc}"})
        return result
    result.update(
        {
            "exists": True,
            "kind": (
                "file"
                if resolved.is_file()
                else "directory"
                if resolved.is_dir()
                else "other"
            ),
            "size_bytes": stat.st_size if resolved.is_file() else None,
            "modified_utc": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat().replace("+00:00", "Z"),
        }
    )
    if hash_file:
        if not resolved.is_file():
            if required:
                raise ValueError(f"manifest hash input is not a file: {resolved}")
            result["sha256_error"] = "not a regular file"
        else:
            result["sha256"] = sha256_file(resolved)
    return result


def _configured_paths(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    values: list[str] = []

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, str(child_key).upper())
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for child in value:
                visit(child, key)
            return
        if not isinstance(value, (str, Path)) or not str(value):
            return
        if not any(part in key for part in _PATH_KEY_PARTS):
            return
        text = str(value)
        if "://" not in text:
            values.append(text)

    visit(config)
    records = []
    seen = set()
    for value in values:
        resolved = str(Path(value).expanduser().resolve(strict=False))
        if resolved in seen:
            continue
        seen.add(resolved)
        records.append(path_metadata(value))
    return records


def _git_source() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    result: dict[str, Any] = {
        "repository_root": str(root),
        "commit": None,
        "dirty": None,
        "error": None,
    }
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        result.update({"commit": commit, "dirty": bool(status.strip())})
    except (OSError, subprocess.SubprocessError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _environment() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "host": platform.node(),
        "pid": os.getpid(),
        "pytorch": None,
        "cuda": None,
        "gpus": None,
        "packages": [],
        "errors": [],
    }
    try:
        import torch

        result["pytorch"] = torch.__version__
        result["cuda"] = {
            "compiled": torch.version.cuda,
            "available": bool(torch.cuda.is_available()),
        }
        if torch.cuda.is_available():
            result["gpus"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ]
        else:
            result["gpus"] = []
    except Exception as exc:
        result["errors"].append(f"torch: {type(exc).__name__}: {exc}")
    try:
        result["packages"] = sorted(
            (
                {
                    "name": (
                        distribution.metadata.get("Name")
                        or getattr(distribution, "name", None)
                        or "unknown"
                    ),
                    "version": distribution.version,
                }
                for distribution in importlib.metadata.distributions()
            ),
            key=lambda item: str(item["name"]).lower(),
        )
    except Exception as exc:
        result["errors"].append(f"packages: {type(exc).__name__}: {exc}")
    return result


def _distributed(value: Any) -> dict[str, Any]:
    fields = ("enabled", "rank", "world_size", "local_rank", "device", "backend")
    if value is None:
        return {
            "enabled": False,
            "rank": 0,
            "world_size": 1,
            "local_rank": 0,
            "device": None,
            "backend": None,
        }
    if is_dataclass(value):
        source = asdict(value)
    elif isinstance(value, Mapping):
        source = value
    else:
        source = {field: getattr(value, field, None) for field in fields}
    return {
        field: (
            str(source.get(field))
            if field == "device" and source.get(field) is not None
            else source.get(field)
        )
        for field in fields
    }


def build_run_manifest(
    config: Mapping[str, Any],
    *,
    config_paths: Sequence[str | Path] = (),
    checkpoint_path: str | Path | None = None,
    argv: Sequence[str] | None = None,
    distributed: Any = None,
    reproducibility: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = normalized_config(config)
    manifest = {
        "schema_version": 1,
        "status": "running",
        "started_utc": _utc_now(),
        "command": list(sys.argv if argv is None else argv),
        "source": _git_source(),
        "config": {
            "value": normalized,
            "sha256": hashlib.sha256(_json_bytes(normalized)).hexdigest(),
        },
        "config_sources": [
            path_metadata(path, hash_file=True, required=True) for path in config_paths
        ],
        "checkpoint": (
            path_metadata(checkpoint_path, hash_file=True, required=True)
            if checkpoint_path is not None
            else None
        ),
        "configured_paths": _configured_paths(normalized),
        "environment": _environment(),
        "distributed": _distributed(distributed),
        "reproducibility": (
            dict(reproducibility)
            if reproducibility is not None
            else {"applied": False, "reason": "not initialized by this entry point"}
        ),
    }
    return manifest


def complete_run_manifest(
    manifest: Mapping[str, Any],
    *,
    status: str = "completed",
    **details: Any,
) -> dict[str, Any]:
    result = dict(manifest)
    result.update(details)
    result["status"] = str(status)
    result["completed_utc"] = _utc_now()
    return result


def write_run_manifest(
    output_dir: str | Path, manifest: Mapping[str, Any]
) -> Path:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "run_manifest.json"
    path.write_text(
        json.dumps(
            manifest,
            default=_json_default,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


__all__ = [
    "build_run_manifest",
    "complete_run_manifest",
    "path_metadata",
    "sha256_file",
    "write_run_manifest",
]
