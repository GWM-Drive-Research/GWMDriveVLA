"""Installable command-line implementation for standardized offline evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

from cwmdrivevla.engine.manifest import (
    build_run_manifest,
    complete_run_manifest,
    path_metadata,
    write_run_manifest,
)
from cwmdrivevla.utils.config import load_config

from .ground_truth import AssetGroundTruthProvider
from .runner import evaluate_records


def _case_get(mapping: Mapping[str, Any], name: str, default=None):
    for key, value in mapping.items():
        if str(key).upper() == name.upper():
            return value
    return default


def _load_records(path: Path) -> list[Mapping[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        records = value.get("records") if isinstance(value, Mapping) else value
    if (
        not isinstance(records, Sequence)
        or isinstance(records, (str, bytes))
        or not all(isinstance(record, Mapping) for record in records)
    ):
        raise ValueError("prediction file must contain a JSON record list or JSONL records")
    return list(records)


def _resolve_path(value: Any, directory: Path) -> Any:
    if not isinstance(value, str) or not value:
        return value
    path = Path(value)
    return str(path if path.is_absolute() else directory / path)


def _resolve_data_paths(config: dict[str, Any], directory: Path) -> None:
    data = _case_get(config, "DATA")
    if not isinstance(data, dict):
        return
    for key in list(data):
        if str(key).upper() in {"DATA_ROOT", "GROUND_TRUTH"}:
            data[key] = _resolve_path(data[key], directory)
    assets = _case_get(data, "ASSETS")
    if isinstance(assets, dict):
        for key, value in list(assets.items()):
            assets[key] = _resolve_path(value, directory)
    evaluation = _case_get(config, "EVALUATION")
    tasks = _case_get(evaluation, "TASKS", []) if isinstance(evaluation, Mapping) else []
    if isinstance(tasks, Sequence):
        for task in tasks:
            protocols = _case_get(task, "PROTOCOLS", []) if isinstance(task, Mapping) else []
            if isinstance(protocols, Sequence):
                for protocol in protocols:
                    if not isinstance(protocol, dict):
                        continue
                    for key in list(protocol):
                        if str(key).upper() in {"ROUTE_METADATA", "TELEMETRY"}:
                            protocol[key] = _resolve_path(protocol[key], directory)


def _ground_truth(config: Mapping[str, Any]):
    data = _case_get(config, "DATA")
    if not isinstance(data, Mapping):
        return None
    source = _case_get(data, "GROUND_TRUTH")
    if not source:
        return None
    dataset = _case_get(data, "NAME")
    split = _case_get(data, "SPLIT")
    if not isinstance(dataset, str) or not isinstance(split, str):
        raise ValueError("DATA.NAME and DATA.SPLIT are required with DATA.GROUND_TRUTH")
    provider = AssetGroundTruthProvider(source, dataset=dataset.lower(), split=split)
    evaluation = _case_get(config, "EVALUATION", {})
    tasks = _case_get(evaluation, "TASKS", []) if isinstance(evaluation, Mapping) else []
    contexts = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            continue
        name = _case_get(task, "NAME")
        if isinstance(name, str) and name.lower() not in {
            "detection",
            "tracking",
            "closed_loop",
        }:
            contexts[name.lower()] = provider
    return contexts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    _resolve_data_paths(config, args.config.resolve().parent)
    command = list(sys.argv if argv is None else [sys.argv[0], *argv])
    manifest = build_run_manifest(
        config,
        config_paths=[args.config],
        argv=command,
    )
    write_run_manifest(args.output.parent, manifest)
    try:
        records = _load_records(args.predictions)
        result = evaluate_records(
            config,
            records,
            ground_truth=_ground_truth(config),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        write_run_manifest(
            args.output.parent,
            complete_run_manifest(
                manifest,
                status="failed",
                error={"type": type(exc).__name__, "message": str(exc)},
            ),
        )
        raise
    write_run_manifest(
        args.output.parent,
        complete_run_manifest(
            manifest,
            run={"mode": "evaluation", "sample_count": len(records)},
            inputs={
                "predictions": path_metadata(
                    args.predictions, hash_file=True, required=True
                )
            },
            outputs={
                "metrics": path_metadata(
                    args.output, hash_file=True, required=True
                )
            },
        ),
    )
    return 0


__all__ = ["build_parser", "main"]
