"""Helpers for accepting plain mappings and OmegaConf-like objects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .errors import DatasetConfigError


def to_plain_mapping(config: Any) -> dict[str, Any]:
    """Recursively convert a mapping or OmegaConf-like config to plain Python."""

    if config is None:
        return {}
    if isinstance(config, Mapping):
        return {str(key): _plain(value) for key, value in config.items()}
    items = getattr(config, "items", None)
    if callable(items):
        return {str(key): _plain(value) for key, value in items()}
    raise DatasetConfigError(f"Dataset configuration must be a mapping, got {type(config).__name__}")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping) or callable(getattr(value, "items", None)):
        return to_plain_mapping(value)
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def normalized_config(config: Any) -> dict[str, Any]:
    """Upper-case mapping keys recursively while preserving values."""

    def normalize(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(key).upper(): normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, tuple):
            return tuple(normalize(item) for item in value)
        return value

    return normalize(to_plain_mapping(config))


def get_required(config: Mapping[str, Any], key: str) -> Any:
    normalized_key = key.upper()
    if normalized_key not in config:
        raise DatasetConfigError(f"Missing required Dataset configuration key: {normalized_key}")
    return config[normalized_key]
