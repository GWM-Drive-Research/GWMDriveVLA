"""Train one GWMDriveVLA experiment, optionally merged with local overrides."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gwmdrivevla.engine.distributed import (
    broadcast_error,
    finalize_distributed,
    gather_records,
    initialize_distributed,
)
from gwmdrivevla.engine.manifest import (
    build_run_manifest,
    complete_run_manifest,
    path_metadata,
    write_run_manifest,
)
from gwmdrivevla.utils.config import experiment_data_config, load_configs, normalized_config
from gwmdrivevla.utils.randomness import experiment_seed, seed_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        action="append",
        type=Path,
        help="experiment YAML; repeat only to merge machine-local overrides",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/train"))
    parser.add_argument("--resume", type=Path, help="Framework training checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, help="override RUN.SEED (training default: 42)")
    parser.add_argument("--checkpoint-every-steps", type=int, default=0)
    parser.add_argument(
        "--print-config", action="store_true",
        help="resolve and print the official Alpamayo 2 Edge training configuration",
    )
    return parser


def validate_training_run(config, output_dir: Path) -> None:
    split = str(experiment_data_config(config).get("SPLIT", "")).lower()
    if split not in {"train", "navtrain", "training"}:
        raise ValueError("Training requires an explicit training split; validation/test data are rejected")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Use a new training output directory: {output_dir}")


def claim_training_output(config, output_dir: Path) -> None:
    """Reserve a fresh destination atomically; never adopt existing run data."""
    validate_training_run(config, output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)


def _length_for_logging(value):
    """Progress diagnostics must also support unsized iterable datasets/loaders."""
    try:
        return len(value)
    except TypeError:
        return "unknown"


def validate_training_imports(context) -> None:
    """Every rank must pass before any rank can save a successful result."""
    forbidden = {
        name: str(getattr(module, "__file__", ""))
        for name, module in list(sys.modules.items())
        if "third_party" in Path(str(getattr(module, "__file__", ""))).parts
    }
    violations = gather_records(
        [{"rank": context.rank, "imports": forbidden}] if forbidden else [], context
    )
    error = f"Training imported third_party code: {violations}" if violations else None
    error = broadcast_error(error, context)
    if error is not None:
        raise RuntimeError(error)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.checkpoint_every_steps < 0:
        raise ValueError("checkpoint-every-steps must be non-negative")
    config = normalized_config(load_configs(args.config))
    model_name = str(config.get("MODEL", {}).get("NAME", "")).lower()
    if model_name == "alpamayo2edge":
        from gwmdrivevla.models.alpamayo2edge.training import build_command, launch, validate_environment

        if args.checkpoint_every_steps:
            raise ValueError("Alpamayo 2 Edge uses the official epoch checkpoint schedule")
        command = build_command(
            config, args.output_dir, resume=args.resume, max_steps=args.max_steps,
            epochs=args.epochs, seed=args.seed, print_config=args.print_config,
        )
        validate_environment(print_config=args.print_config)
        if not args.print_config:
            claim_training_output(config, args.output_dir.expanduser())
        return launch(command)
    if args.print_config:
        raise ValueError("--print-config is supported by the Alpamayo 2 Edge training route")
    if model_name in {"drivebase", "drivebaseplus"} and "REPRODUCTION" in config:
        from gwmdrivevla.models.drivebase.training import run
        if args.seed is not None: config.setdefault('RUN', {})['SEED'] = args.seed
        run(config, args.output_dir, resume=args.resume, max_steps=args.max_steps, epochs=args.epochs)
        return 0
    context = initialize_distributed()
    manifest = None
    try:
        config = normalized_config(load_configs(args.config))
        configured_seed = experiment_seed(config)
        config.setdefault("RUN", {})["SEED"] = (
            args.seed if args.seed is not None
            else configured_seed if configured_seed is not None else 42
        )
        reproducibility = seed_runtime(config, rank=context.rank, world_size=context.world_size)
        seed = reproducibility["effective_seed"]
        error = None
        if context.is_main:
            try:
                claim_training_output(config, args.output_dir)
            except (ValueError, OSError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = broadcast_error(error, context)
        if error is not None:
            raise ValueError(error)
        config.setdefault("TRAINER", {})["PROGRESS_PATH"] = str(args.output_dir / "progress.jsonl")
        config["TRAINER"]["CHECKPOINT_DIR"] = str(args.output_dir)
        config["TRAINER"]["CHECKPOINT_EVERY_STEPS"] = args.checkpoint_every_steps
        command = list(sys.argv if argv is None else [sys.argv[0], *argv])
        if context.is_main:
            manifest = build_run_manifest(
                config,
                config_paths=args.config,
                checkpoint_path=args.resume,
                argv=command,
                distributed=context,
                reproducibility=reproducibility,
            )
            write_run_manifest(args.output_dir, manifest)

        from gwmdrivevla.datasets import build_dataloader
        from gwmdrivevla.models import build_trainer

        loader = build_dataloader(
            config,
            distributed=context,
            training=True,
        )
        print(
            f"[train] rank={context.rank} "
            f"dataset={_length_for_logging(getattr(loader, 'dataset', None))} "
            f"batches={_length_for_logging(loader)} seed={seed}",
            flush=True,
        )
        trainer = build_trainer(
            config,
            train_loader=loader,
            distributed=context,
        )
        if context.is_main and manifest is not None:
            replay_hook = getattr(trainer,"replay_metadata",None)
            replay_metadata = replay_hook() if callable(replay_hook) else {}
            if replay_metadata:
                manifest["reproducibility"].update(replay_metadata)
                write_run_manifest(args.output_dir, manifest)
        if args.resume:
            trainer.load_checkpoint(args.resume)
            print(f"[train] reloaded global_step={trainer.global_step}", flush=True)
        summary = trainer.train(max_steps=args.max_steps, epochs=args.epochs)
        validate_training_imports(context)
        checkpoint_path = trainer.save_checkpoint(args.output_dir / "checkpoint.pt")
        if context.is_main:
            run = {
                "mode": "train",
                "steps": summary.steps,
                "mean_loss": summary.mean_loss,
                "third_party_imports": {},
                "third_party_imports_checked_ranks": context.world_size,
            }
            runtime_num_gpus = getattr(trainer.model, "runtime_num_gpus", None)
            if isinstance(runtime_num_gpus, int):
                run["runtime_num_gpus"] = runtime_num_gpus
                run["configured_num_gpus"] = getattr(
                    trainer.model, "configured_num_gpus", None
                )
            write_run_manifest(
                args.output_dir,
                complete_run_manifest(
                    manifest,
                    run=run,
                    outputs={
                        "checkpoint": path_metadata(
                            checkpoint_path, hash_file=True, required=True
                        )
                    },
                ),
            )
        return 0
    except Exception as exc:
        if context.is_main and manifest is not None:
            write_run_manifest(
                args.output_dir,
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


if __name__ == "__main__":
    raise SystemExit(main())
