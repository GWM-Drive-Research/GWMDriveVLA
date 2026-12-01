# Modified for GWMDriveVLA: package integration and release scope.
"""Unified prediction and standardized evaluation command-line implementation."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

from gwmdrivevla.engine.distributed import (
    finalize_distributed,
    initialize_distributed,
)
from gwmdrivevla.engine.manifest import (
    build_run_manifest,
    complete_run_manifest,
    path_metadata,
    write_run_manifest,
)
from gwmdrivevla.utils.config import load_config, load_configs
from gwmdrivevla.utils.randomness import experiment_seed, seed_runtime

from .ground_truth import AssetGroundTruthProvider, DatasetGroundTruthProvider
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
                        if str(key).upper() in {
                            "ACTION_SPACE_CONFIG", "ROUTE_METADATA", "TELEMETRY",
                        }:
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


def _dataset_ground_truth_context(
    config: Mapping[str, Any], provider: Any
) -> Mapping[str, Any] | None:
    if provider is None:
        return None
    data = _case_get(config, "DATA")
    if not isinstance(data, Mapping):
        return None
    source = _case_get(data, "GROUND_TRUTH_SOURCE")
    if not isinstance(source, str) or source.lower() != "dataset":
        return None
    evaluation = _case_get(config, "EVALUATION", {})
    tasks = (
        _case_get(evaluation, "TASKS", [])
        if isinstance(evaluation, Mapping)
        else []
    )
    contexts = {
        str(name).lower(): provider
        for task in tasks
        if isinstance(task, Mapping)
        and isinstance((name := _case_get(task, "NAME")), str)
    }
    return contexts or None


def _requires_dataset_ground_truth(evaluation_paths: Sequence[Path]) -> bool:
    """Return whether online inference must retain canonical Dataset targets."""

    for config_path in evaluation_paths:
        config = load_config(config_path)
        data = _case_get(config, "DATA")
        if not isinstance(data, Mapping) or _case_get(data, "GROUND_TRUTH"):
            continue
        if _dataset_ground_truth_context(config, object()) is not None:
            return True
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        action="append",
        type=Path,
        help="model experiment YAML; repeat to merge a machine-local override",
    )
    parser.add_argument(
        "--eval-config",
        action="append",
        type=Path,
        help="evaluation protocol YAML; repeat to score multiple protocols",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="existing canonical JSON/JSONL; selects offline scoring mode",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/eval"))
    parser.add_argument("--checkpoint", type=Path, help="framework checkpoint")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print a simulation launch plan without starting it",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="export predictions without running a scoring protocol",
    )
    # Compatibility with the old offline-only entry. New commands should use
    # --eval-config and --output-dir.
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    return parser


def _metric_name(index: int, config_path: Path) -> str:
    safe = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in config_path.stem
    )
    return f"{index:02d}_{safe or 'evaluation'}.json"


def _score_prediction_file(
    predictions_path: Path,
    evaluation_paths: Sequence[Path],
    output_dir: Path,
    *,
    legacy_output: Path | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
    ground_truth: Any = None,
) -> tuple[Path, list[dict[str, Any]]]:
    records = list(records) if records is not None else _load_records(predictions_path)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    evaluations: list[dict[str, Any]] = []
    for index, config_path in enumerate(evaluation_paths):
        config = load_config(config_path)
        _resolve_data_paths(config, config_path.resolve().parent)
        configured_ground_truth = _ground_truth(config)
        dataset_ground_truth = _dataset_ground_truth_context(config, ground_truth)
        result = evaluate_records(
            config,
            records,
            ground_truth=(
                configured_ground_truth
                if configured_ground_truth is not None
                else dataset_ground_truth
            ),
        )
        metric_path = (
            legacy_output
            if legacy_output is not None and len(evaluation_paths) == 1
            else metrics_dir / _metric_name(index, config_path)
        )
        metric_path.parent.mkdir(parents=True, exist_ok=True)
        metric_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        evaluations.append(
            {
                **result,
                "config": str(config_path.resolve()),
                "metrics": str(metric_path.resolve()),
            }
        )
    index_path = metrics_dir / "index.json"
    index_value = {
        "schema_version": 1,
        "predictions": str(predictions_path.resolve()),
        "evaluations": evaluations,
    }
    index_path.write_text(
        json.dumps(index_value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(index_value, indent=2, sort_keys=True, ensure_ascii=False))
    return index_path, evaluations


def _validated_modes(args: argparse.Namespace, parser: argparse.ArgumentParser):
    experiment_paths = list(args.config or [])
    evaluation_paths = list(args.eval_config or [])
    if args.predictions is not None:
        if args.dry_run:
            parser.error("--dry-run is supported only by simulation evaluation")
        if args.predict_only:
            parser.error("--predict-only cannot be used with --predictions")
        if not evaluation_paths:
            # Old offline syntax: --config evaluation.yaml --predictions ... --output ...
            evaluation_paths = experiment_paths
            experiment_paths = []
        if not evaluation_paths:
            parser.error("offline mode requires at least one --eval-config")
    else:
        if not experiment_paths:
            parser.error("model evaluation requires at least one --config")
        experiment_config = load_configs(experiment_paths)
        from gwmdrivevla.simulation import is_simulation_config

        simulation = is_simulation_config(experiment_config)
        evaluation = _case_get(experiment_config, "EVALUATION", {})
        if (
            isinstance(evaluation, Mapping)
            and _case_get(evaluation, "PREDICT_ONLY", False)
            and not args.predict_only
        ):
            parser.error(
                "this recipe supports --predict-only; it has no validated adapter "
                "for the requested scoring protocol (see the model zoo)"
            )
        if simulation and args.predict_only:
            parser.error("--predict-only is not supported by simulation evaluation")
        if not simulation and args.dry_run:
            parser.error("--dry-run is supported only by simulation evaluation")
        if not simulation and not args.predict_only and not evaluation_paths:
            parser.error("model evaluation requires --eval-config or --predict-only")
    if args.output is not None and args.predictions is None:
        parser.error("--output is supported only by the legacy offline syntax")
    return experiment_paths, evaluation_paths


def _dataset_ground_truth(
    experiment_paths: Sequence[Path],
    records: Sequence[Mapping[str, Any]],
) -> DatasetGroundTruthProvider:
    from gwmdrivevla.datasets import build_ground_truth_dataset

    dataset = build_ground_truth_dataset(load_configs(experiment_paths))
    sample_ids = getattr(dataset, "sample_ids", None)
    if callable(sample_ids):
        sample_ids = sample_ids()
    if sample_ids is None:
        raise ValueError("offline Dataset ground truth requires dataset.sample_ids")
    lookup = {str(sample_id): index for index, sample_id in enumerate(sample_ids)}
    if len(lookup) != len(sample_ids):
        raise ValueError("offline Dataset ground truth has duplicate sample IDs")
    requested = [str(record["sample_id"]) for record in records]
    missing = [sample_id for sample_id in requested if sample_id not in lookup]
    if missing:
        raise ValueError(
            "offline Dataset ground truth is missing prediction samples: "
            f"{missing[:5]}"
        )
    return DatasetGroundTruthProvider(
        [dataset[lookup[sample_id]] for sample_id in requested],
        expected_sample_ids=[str(sample_id) for sample_id in sample_ids],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    experiment_paths, evaluation_paths = _validated_modes(args, parser)
    output_dir = args.output.parent if args.output is not None else args.output_dir
    command = list(sys.argv if argv is None else [sys.argv[0], *argv])

    if args.predictions is not None:
        experiment_config = load_configs(experiment_paths) if experiment_paths else None
        reproducibility = seed_runtime(experiment_config)
        records = _load_records(args.predictions)
        ground_truth = (
            _dataset_ground_truth(experiment_paths, records)
            if experiment_paths
            and _requires_dataset_ground_truth(evaluation_paths)
            else None
        )
        manifest_config = {
            "EXPERIMENT_CONFIG": experiment_config,
            "EVALUATION_CONFIGS": [load_config(path) for path in evaluation_paths]
        }
        manifest = build_run_manifest(
            manifest_config,
            config_paths=[*experiment_paths, *evaluation_paths],
            argv=command,
            reproducibility=reproducibility,
        )
        write_run_manifest(output_dir, manifest)
        try:
            index_path, evaluations = _score_prediction_file(
                args.predictions,
                evaluation_paths,
                output_dir,
                legacy_output=args.output,
                records=records,
                ground_truth=ground_truth,
            )
        except Exception as exc:
            write_run_manifest(
                output_dir,
                complete_run_manifest(
                    manifest,
                    status="failed",
                    error={"type": type(exc).__name__, "message": str(exc)},
                ),
            )
            raise
        write_run_manifest(
            output_dir,
            complete_run_manifest(
                manifest,
                run={
                    "mode": "offline_evaluation",
                    "evaluation_count": len(evaluations),
                },
                inputs={
                    "predictions": path_metadata(
                        args.predictions, hash_file=True, required=True
                    )
                },
                outputs={
                    "metrics_index": path_metadata(
                        index_path, hash_file=True, required=True
                    )
                },
            ),
        )
        return 0

    config = load_configs(experiment_paths)
    from gwmdrivevla.simulation import is_simulation_config, run_simulation

    if is_simulation_config(config):
        if experiment_seed(config) is not None:
            raise ValueError(
                "RUN.SEED is not yet supported by simulation workers; "
                "it does not replace the simulator's TRAFFIC_MANAGER_SEED"
            )
        return run_simulation(
            config,
            config_paths=experiment_paths,
            evaluation_paths=evaluation_paths,
            output_dir=output_dir,
            checkpoint=args.checkpoint,
            argv=command,
            dry_run=args.dry_run,
        )

    context = initialize_distributed()
    manifest = None
    try:
        reproducibility = seed_runtime(config, rank=context.rank, world_size=context.world_size)
        if context.is_main:
            manifest = build_run_manifest(
                config,
                config_paths=[*experiment_paths, *evaluation_paths],
                checkpoint_path=args.checkpoint,
                argv=command,
                distributed=context,
                reproducibility=reproducibility,
            )
            write_run_manifest(output_dir, manifest)
        from gwmdrivevla.datasets import build_dataloader
        from gwmdrivevla.models import build_trainer

        loader = build_dataloader(config, distributed=context, training=False)
        trainer = build_trainer(
            config,
            eval_loader=loader,
            distributed=context,
        )
        if args.checkpoint:
            trainer.load_checkpoint(args.checkpoint)
        collect_ground_truth = _requires_dataset_ground_truth(evaluation_paths)
        summary = trainer.predict(
            output_dir=output_dir,
            collect_ground_truth=collect_ground_truth,
        )
        if not context.is_main:
            return 0
        index_path = None
        evaluations: list[dict[str, Any]] = []
        if not args.predict_only:
            ground_truth = (
                DatasetGroundTruthProvider(summary.ground_truth_samples)
                if summary.ground_truth_samples is not None
                else None
            )
            index_path, evaluations = _score_prediction_file(
                summary.predictions_path,
                evaluation_paths,
                output_dir,
                ground_truth=ground_truth,
            )
        run = {
            "mode": "prediction" if args.predict_only else "evaluation",
            "sample_count": summary.sample_count,
            "evaluation_count": len(evaluations),
        }
        runtime_num_gpus = getattr(trainer.model, "runtime_num_gpus", None)
        if isinstance(runtime_num_gpus, int):
            run["runtime_num_gpus"] = runtime_num_gpus
            run["configured_num_gpus"] = getattr(
                trainer.model, "configured_num_gpus", None
            )
        outputs = {
            "predictions": path_metadata(
                summary.predictions_path, hash_file=True, required=True
            )
        }
        if index_path is not None:
            outputs["metrics_index"] = path_metadata(
                index_path, hash_file=True, required=True
            )
        write_run_manifest(
            output_dir,
            complete_run_manifest(manifest, run=run, outputs=outputs),
        )
        return 0
    except Exception as exc:
        if context.is_main and manifest is not None:
            write_run_manifest(
                output_dir,
                complete_run_manifest(
                    manifest,
                    status="failed",
                    error={"type": type(exc).__name__, "message": str(exc)},
                ),
            )
        raise
    finally:
        finalize_distributed(context)


__all__ = ["build_parser", "main"]
