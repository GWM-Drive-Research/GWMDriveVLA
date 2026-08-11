"""Train one CWMDriveVLA experiment, optionally merged with local overrides."""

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
    trainer.train(max_steps=args.max_steps, epochs=args.epochs)
    trainer.save_checkpoint(args.output_dir / "checkpoint.pt")
    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
