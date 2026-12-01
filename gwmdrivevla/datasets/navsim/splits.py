"""NAVSIM split/token helpers."""

from __future__ import annotations

from pathlib import Path

from ..errors import MissingDataError


def load_tokens(path: str | Path) -> list[str]:
    token_file = Path(path).expanduser()
    if not token_file.is_file():
        raise MissingDataError(f"NAVSIM token file does not exist: {token_file}")
    return [line.strip() for line in token_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def unique_tokens(values) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(value) for value in values))
