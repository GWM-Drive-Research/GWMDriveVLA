"""Run one CWMDriveVLA model and export canonical prediction records."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwmdrivevla.engine.distributed import (
    finalize_distributed,
    initialize_distributed,
)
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
    parser.add_argument("--output-dir", type=Path, default=Path("output/inference"))
    parser.add_argument("--checkpoint", type=Path, help="Framework training checkpoint")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    context = initialize_distributed()
    manifest = None
    try:
        config = load_configs(args.config)
        command = list(sys.argv if argv is None else [sys.argv[0], *argv])
        if context.is_main:
            manifest = build_run_manifest(
                config,
                config_paths=args.config,
                checkpoint_path=args.checkpoint,
                argv=command,
                distributed=context,
            )
            write_run_manifest(args.output_dir, manifest)

        from cwmdrivevla.datasets import build_dataloader
        from cwmdrivevla.models import build_trainer

        loader = build_dataloader(
            config,
            distributed=context,
            training=False,
        )
        trainer = build_trainer(
            config,
            eval_loader=loader,
            distributed=context,
        )
        if args.checkpoint:
            trainer.load_checkpoint(args.checkpoint)
        summary = trainer.predict(output_dir=args.output_dir)
        if context.is_main:
            run = {"mode": "inference", "sample_count": summary.sample_count}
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
                        "predictions": path_metadata(
                            summary.predictions_path,
                            hash_file=True,
                            required=True,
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
