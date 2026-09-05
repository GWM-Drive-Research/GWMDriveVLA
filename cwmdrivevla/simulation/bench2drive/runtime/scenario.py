"""Scenario annotation input validation."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


def load_scenario_annotations(path: str | Path) -> dict[str, tuple[dict[str, Any], ...]]:
    """Load the CARLA leaderboard scenario annotation JSON shape."""

    source = Path(path).expanduser()
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read scenario annotations {source}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ValueError("scenario annotation document must be a mapping")
    available = document.get("available_scenarios")
    if not isinstance(available, list) or not available:
        raise ValueError("scenario annotations require available_scenarios")
    result: dict[str, list[dict[str, Any]]] = {}
    for block in available:
        if not isinstance(block, Mapping):
            raise ValueError("available_scenarios entries must be mappings")
        for town, scenarios in block.items():
            if not isinstance(scenarios, list) or not all(
                isinstance(item, Mapping) for item in scenarios
            ):
                raise ValueError(f"scenario annotations for {town!r} must be a list")
            result.setdefault(str(town), []).extend(dict(item) for item in scenarios)
    return {town: tuple(items) for town, items in result.items()}


__all__ = ["load_scenario_annotations"]
