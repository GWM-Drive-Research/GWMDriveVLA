"""Train one CWMDriveVLA experiment, optionally merged with local overrides."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwmdrivevla.engine.manifest import (
    build_run_manifest,
    complete_run_manifest,
    path_metadata,
    write_run_manifest,
)
from cwmdrivevla.utils.config import load_configs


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_configs(args.config)
    command = list(sys.argv if argv is None else [sys.argv[0], *argv])
    manifest = build_run_manifest(
        config,
        config_paths=args.config,
        checkpoint_path=args.resume,
        argv=command,
    )
    write_run_manifest(args.output_dir, manifest)
    try:
        from cwmdrivevla.datasets import build_dataloader
        from cwmdrivevla.models import build_trainer

        loader = build_dataloader(
            config,
            distributed=False,
            training=True,
        )
        trainer = build_trainer(config, train_loader=loader)
        if args.resume:
            trainer.load_checkpoint(args.resume)
        summary = trainer.train(max_steps=args.max_steps, epochs=args.epochs)
        checkpoint_path = trainer.save_checkpoint(args.output_dir / "checkpoint.pt")
    except Exception as exc:
        write_run_manifest(
            args.output_dir,
            complete_run_manifest(
                manifest,
                status="failed",
                error={"type": type(exc).__name__, "message": str(exc)},
            ),
        )
        raise
    write_run_manifest(
        args.output_dir,
        complete_run_manifest(
            manifest,
            run={
                "mode": "train",
                "steps": summary.steps,
                "mean_loss": summary.mean_loss,
            },
            outputs={
                "checkpoint": path_metadata(
                    checkpoint_path, hash_file=True, required=True
                )
            },
        ),
    )
    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
