"""Deterministic Bench2Drive route selection."""

from pathlib import Path

from ..errors import MissingDataError


def resolve_routes(root, config):
    split_file = config.get("SPLIT_FILE")
    if split_file:
        path = Path(str(split_file)).expanduser()
        if not path.is_file():
            raise MissingDataError(f"Bench2Drive split file does not exist: {path}")
        return tuple(
            line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    routes = config.get("ROUTES")
    if routes is not None:
        return tuple(str(value) for value in routes)
    return tuple(sorted(path.name for path in root.iterdir() if path.is_dir() and (path / "anno").is_dir()))

