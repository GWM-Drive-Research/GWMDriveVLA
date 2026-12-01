#!/usr/bin/env python3
"""Inspect canonical Dataset samples without importing a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gwmdrivevla.datasets.inspect import inspect_dataset_config
from gwmdrivevla.utils.config import deep_merge


def load_config(path):
    source = Path(path).expanduser()
    if source.suffix.lower() == ".json":
        return json.loads(source.read_text(encoding="utf-8-sig"))
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to inspect a YAML config; JSON configs do not require it") from exc
    return yaml.safe_load(source.read_text(encoding="utf-8-sig"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        action="append",
        help="experiment YAML/JSON; repeat only to merge machine-local overrides",
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    config = {}
    for path in args.config:
        config = deep_merge(config, load_config(path))
    report = inspect_dataset_config(config, args.limit)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
