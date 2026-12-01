# Modified for GWMDriveVLA: package integration and release scope.
"""Resolve configs and model assets from editable or wheel installations."""

from __future__ import annotations

from importlib import resources
from pathlib import Path, PurePosixPath


def resource_path(relative: str | Path) -> Path:
    """Return a concrete installed path for a packaged runtime resource."""

    text = str(relative).replace("\\", "/")
    value = PurePosixPath(text)
    if not text or value.is_absolute() or ".." in value.parts:
        raise ValueError(f"resource path must be relative and contained: {relative!r}")

    parts = value.parts
    if parts[0] == "cfgs":
        package = "cfgs"
        parts = parts[1:]
    else:
        package = "gwmdrivevla"
        if parts[0] == "gwmdrivevla":
            parts = parts[1:]
    if not parts:
        raise FileNotFoundError(f"resource is not a file: {relative}")

    candidate = resources.files(package).joinpath(*parts)
    if not candidate.is_file():
        raise FileNotFoundError(f"packaged resource does not exist: {relative}")
    try:
        result = Path(candidate)
    except TypeError as exc:
        raise FileNotFoundError(
            f"resource is not installed on a concrete filesystem: {relative}"
        ) from exc
    if not result.is_file():
        raise FileNotFoundError(f"packaged resource does not exist: {relative}")
    return result


__all__ = ["resource_path"]
