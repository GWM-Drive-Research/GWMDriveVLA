"""Run one CWMDriveVLA model and export canonical prediction records."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwmdrivevla.utils.config import load_configs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        action="append",
        type=Path,
        help="YAML file; repeat to merge dataset, model, and local overrides",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/inference"))
    parser.add_argument("--checkpoint", type=Path, help="Framework training checkpoint")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_configs(args.config)
    from cwmdrivevla.datasets import build_dataloader
    from cwmdrivevla.models import build_trainer

    loader = build_dataloader(
        config,
        distributed=False,
        training=False,
    )
    trainer = build_trainer(config, eval_loader=loader)
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
    trainer.predict(output_dir=args.output_dir)
    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
