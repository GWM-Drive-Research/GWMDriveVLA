"""Generic YAML loading and deterministic mapping composition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration document is malformed."""


class ModelConfigError(ConfigError):
    """Raised when a model integration configuration is invalid."""


def to_plain_mapping(config: Any) -> dict[str, Any]:
    """Recursively convert a mapping or OmegaConf-like object to plain Python."""

    if config is None:
        return {}
    if isinstance(config, Mapping):
        return {str(key): _plain(value) for key, value in config.items()}
    items = getattr(config, "items", None)
    if callable(items):
        return {str(key): _plain(value) for key, value in items()}
    raise ConfigError(f"Configuration must be a mapping, got {type(config).__name__}")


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


def model_config(config: Any) -> dict[str, Any]:
    value = normalized_config(config)
    nested = value.get("MODEL")
    return dict(nested) if isinstance(nested, Mapping) else value


def experiment_data_config(config: Any) -> dict[str, Any]:
    """Return the physical experiment-data section as an independent mapping.

    Maintained experiments use ``DATA``. ``DATA_CONFIG`` and the historical
    flat ``DATASET`` layout remain accepted so external configs can migrate
    without changing their Dataset semantics.
    """

    value = normalized_config(config)
    nested = value.get("DATA")
    if isinstance(nested, Mapping):
        return deepcopy(dict(nested))
    nested = value.get("DATA_CONFIG")
    if isinstance(nested, Mapping):
        return deepcopy(dict(nested))
    if "DATASET" in value:
        return deepcopy(value)
    raise ConfigError("Experiment configuration requires DATA.NAME or DATASET")


_MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def canonical_model_name(value: Any) -> str:
    """Validate and normalize a model package name without rewriting it."""

    if not isinstance(value, str) or not _MODEL_NAME_PATTERN.fullmatch(value):
        raise ModelConfigError("MODEL.NAME must match ^[A-Za-z][A-Za-z0-9_]*$")
    return value.lower()


def require_model_name(config: Any) -> str:
    value = model_config(config).get("NAME")
    if value is None or value == "":
        raise ModelConfigError("MODEL.NAME is required")
    return canonical_model_name(value)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; later non-mapping values replace earlier values."""

    result = deepcopy(dict(base))
    for key, value in override.items():
        previous = result.get(key)
        if isinstance(previous, Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(previous, value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    try:
        value = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read YAML configuration {source}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ConfigError(f"Configuration root must be a mapping: {source}")
    return dict(value)


def load_configs(paths: Sequence[str | Path]) -> dict[str, Any]:
    if isinstance(paths, (str, bytes, Path)):
        raise ConfigError("load_configs expects a sequence of YAML paths")
    result: dict[str, Any] = {}
    for path in paths:
        result = deep_merge(result, load_config(path))
    if not paths:
        raise ConfigError("At least one configuration path is required")
    return result


__all__ = [
    "ConfigError",
    "ModelConfigError",
    "canonical_model_name",
    "deep_merge",
    "experiment_data_config",
    "load_config",
    "load_configs",
    "model_config",
    "normalized_config",
    "require_model_name",
    "to_plain_mapping",
]
