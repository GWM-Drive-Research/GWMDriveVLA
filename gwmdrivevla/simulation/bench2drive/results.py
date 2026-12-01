"""Atomic worker output and deterministic Bench2Drive result merging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .runtime.statistics import RouteStatistics


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(name): _jsonable(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical_route_record(
    statistics: RouteStatistics | Mapping[str, Any],
    *,
    telemetry: Mapping[str, Any] | None = None,
    route_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert framework route statistics to the evaluator's canonical record."""

    raw = statistics.to_dict() if isinstance(statistics, RouteStatistics) else dict(statistics)
    route_id = str(raw.get("route_id", ""))
    if not route_id:
        raise ValueError("route statistics require a non-empty route_id")
    scores = raw.get("scores")
    if not isinstance(scores, Mapping):
        scores = {
            name: float(raw[name])
            for name in ("score_route", "score_penalty", "score_composed")
            if name in raw
        }
    required_scores = {"score_route", "score_penalty", "score_composed"}
    if set(scores) < required_scores:
        raise ValueError(
            f"route {route_id} statistics are missing scores: {sorted(required_scores - set(scores))}"
        )
    route = {
        "route_id": route_id,
        "status": str(raw.get("status", "Failed")),
        "scores": {name: float(scores[name]) for name in sorted(required_scores)},
        "num_infractions": int(raw.get("num_infractions", 0)),
        "infractions": _jsonable(raw.get("infractions", {})),
        "meta": _jsonable(raw.get("meta", {})),
        "telemetry": _jsonable(telemetry if telemetry is not None else raw.get("telemetry", {})),
        "route_metadata": _jsonable(
            route_metadata if route_metadata is not None else raw.get("route_metadata", {})
        ),
    }
    return {"sample_id": route_id, "predictions": {"closed_loop": route}}


def _worker_directory(output_dir: str | Path) -> Path:
    path = Path(output_dir) / "workers"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _paths(output_dir: str | Path, worker_id: int) -> tuple[Path, Path]:
    directory = _worker_directory(output_dir)
    stem = f"worker-{int(worker_id):05d}"
    return directory / f"{stem}.json", directory / f"{stem}.done.json"


def _write_atomic(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_worker_results(
    output_dir: str | Path,
    worker_id: int,
    records: Sequence[Mapping[str, Any]],
    *,
    signature: str,
) -> tuple[Path, Path]:
    result_path, marker_path = _paths(output_dir, worker_id)
    values = [dict(record) for record in records]
    route_ids = [str(record.get("sample_id", "")) for record in values]
    if any(not route_id for route_id in route_ids):
        raise ValueError("worker result records require sample_id")
    if len(set(route_ids)) != len(route_ids):
        raise ValueError(f"worker {worker_id} contains duplicate routes")
    _write_atomic(
        result_path,
        {"schema_version": 1, "worker_id": int(worker_id), "records": values},
    )
    _write_atomic(
        marker_path,
        {
            "schema_version": 1,
            "worker_id": int(worker_id),
            "signature": str(signature),
            "route_ids": route_ids,
            "results": result_path.name,
        },
    )
    return result_path, marker_path


def load_worker_results(
    output_dir: str | Path,
    worker_id: int,
    *,
    signature: str,
) -> list[dict[str, Any]]:
    result_path, marker_path = _paths(output_dir, worker_id)
    if not marker_path.is_file() or not result_path.is_file():
        raise FileNotFoundError(f"worker {worker_id} has no completion marker")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("signature") != signature:
        raise ValueError(
            f"worker {worker_id} completion signature does not match the current run"
        )
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, Mapping) else None
    if not isinstance(records, list) or not all(isinstance(record, Mapping) for record in records):
        raise ValueError(f"worker {worker_id} result file is malformed")
    route_ids = [str(record.get("sample_id", "")) for record in records]
    if route_ids != list(marker.get("route_ids", [])):
        raise ValueError(f"worker {worker_id} marker does not match its result file")
    return [dict(record) for record in records]


def resumable_worker_results(
    output_dir: str | Path,
    worker_id: int,
    *,
    signature: str,
    expected_route_ids: Sequence[str],
) -> list[dict[str, Any]] | None:
    try:
        records = load_worker_results(output_dir, worker_id, signature=signature)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        return None
    if [record["sample_id"] for record in records] != list(expected_route_ids):
        return None
    return records


def collect_worker_results(
    output_dir: str | Path,
    *,
    worker_count: int,
    expected_route_ids: Sequence[str],
    signature: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for worker_id in range(int(worker_count)):
        records.extend(load_worker_results(output_dir, worker_id, signature=signature))
    by_route: dict[str, dict[str, Any]] = {}
    for record in records:
        route_id = str(record.get("sample_id", ""))
        if route_id in by_route:
            raise ValueError(f"duplicate route in worker results: {route_id}")
        by_route[route_id] = record
    expected = {str(route_id) for route_id in expected_route_ids}
    actual = set(by_route)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ValueError(f"worker results are missing routes: {missing}")
    if extra:
        raise ValueError(f"worker results contain unexpected routes: {extra}")
    return [by_route[route_id] for route_id in sorted(expected)]


def write_predictions(output_dir: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(output_dir) / "predictions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


__all__ = [
    "canonical_route_record",
    "collect_worker_results",
    "load_worker_results",
    "resumable_worker_results",
    "write_predictions",
    "write_worker_results",
]
