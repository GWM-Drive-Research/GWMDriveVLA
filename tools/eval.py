"""Thin source-tree wrapper for :mod:`cwmdrivevla.evaluation.cli`."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwmdrivevla.evaluation.cli import build_parser, main

__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
