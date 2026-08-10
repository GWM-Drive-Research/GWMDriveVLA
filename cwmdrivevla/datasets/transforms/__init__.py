"""Explicit registry for reusable canonical Dataset transforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .camera import RandomCameraDropout
from .compose import Compose, Identity
from .image import RandomImageBrightness
from .temporal import RandomTemporalDropout
from .trajectory import RandomTrajectoryJitter
from .trajectory import convert_trajectory_xy


class TransformConfigError(ValueError):
    """Raised when a Dataset transform configuration is invalid."""


TRANSFORMS = {
    "identity": Identity,
    "randomcameradropout": RandomCameraDropout,
    "randomimagebrightness": RandomImageBrightness,
    "randomtemporaldropout": RandomTemporalDropout,
    "randomtrajectoryjitter": RandomTrajectoryJitter,
}


def _canonical_name(value: Any) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def build_transform(config: Mapping[str, Any] | str):
    if isinstance(config, str):
        name, kwargs = config, {}
    elif isinstance(config, Mapping):
        values = dict(config)
        name = values.pop("NAME", values.pop("name", ""))
        kwargs = {str(key).lower(): value for key, value in values.items()}
    else:
        raise TransformConfigError("Each transform must be a name or mapping")
    constructor = TRANSFORMS.get(_canonical_name(name))
    if constructor is None:
        raise TransformConfigError(
            f"Unknown transform {name!r}; available transforms: {list(TRANSFORMS)}"
        )
    try:
        return constructor(**kwargs)
    except (TypeError, ValueError) as exc:
        raise TransformConfigError(f"Invalid {name} transform configuration: {exc}") from exc


def build_transforms(configs: Sequence[Mapping[str, Any] | str] | None) -> Compose:
    if configs is None:
        return Compose()
    if isinstance(configs, (str, bytes)) or not isinstance(configs, Sequence):
        raise TransformConfigError("Transform pipeline must be a sequence")
    return Compose(build_transform(config) for config in configs)


def build_dataset_transforms(config: Mapping[str, Any], *, training: bool) -> Compose:
    value = config.get("TRANSFORMS", config.get("transforms", {}))
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise TransformConfigError("Dataset TRANSFORMS must be a mapping with TRAIN and EVAL")
    key = "TRAIN" if training else "EVAL"
    configs = value.get(key, value.get(key.lower(), ()))
    return build_transforms(configs)


__all__ = [
    "Compose",
    "Identity",
    "RandomCameraDropout",
    "RandomImageBrightness",
    "RandomTemporalDropout",
    "RandomTrajectoryJitter",
    "TRANSFORMS",
    "TransformConfigError",
    "build_dataset_transforms",
    "build_transform",
    "build_transforms",
    "convert_trajectory_xy",
]
