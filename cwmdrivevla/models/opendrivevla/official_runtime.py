"""Stable activation boundary for the bundled official OpenDriveVLA stack."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import torch

from cwmdrivevla.utils.config import ModelConfigError
from cwmdrivevla.vendor.mmdetection3d_1_0_0rc6.activate import activate_mmdetection3d


_ENV_TRUE_VALUES = frozenset({"1", "ON", "YES", "TRUE"})


def _env_flag(value: str | None) -> bool:
    return value is not None and value.upper() in _ENV_TRUE_VALUES


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def local_huggingface_environment(model_path: str | Path):
    """Prevent unused upstream templates downloading for a local checkpoint."""

    path = Path(model_path).expanduser()
    if not path.exists():
        yield
        return
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {name: os.environ.get(name) for name in names}
    cache_specs = (
        ("huggingface_hub.constants", "HF_HUB_OFFLINE"),
        ("transformers.utils.hub", "_is_offline_mode"),
    )
    cached_flags = {}
    hub_constants = sys.modules.get("huggingface_hub.constants")
    if hub_constants is not None and hasattr(hub_constants, "HF_HUB_OFFLINE"):
        prior_offline_semantics = bool(hub_constants.HF_HUB_OFFLINE)
    else:
        prior_offline_semantics = _env_flag(
            previous["HF_HUB_OFFLINE"] or previous["TRANSFORMERS_OFFLINE"]
        )
    try:
        for name in names:
            os.environ[name] = "1"
        for module_name, attribute in cache_specs:
            module = sys.modules.get(module_name)
            if module is not None and hasattr(module, attribute):
                cached_flags[(module_name, attribute)] = getattr(module, attribute)
                setattr(module, attribute, True)
        yield
    finally:
        for module_name, attribute in cache_specs:
            module = sys.modules.get(module_name)
            if module is None or not hasattr(module, attribute):
                continue
            value = cached_flags.get(
                (module_name, attribute),
                prior_offline_semantics,
            )
            setattr(module, attribute, value)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def install_matplotlib_style_alias() -> None:
    """Keep the pinned upstream map module working with modern Matplotlib."""

    try:
        import matplotlib.style as style
    except ImportError:
        return
    if "seaborn-whitegrid" not in style.library and "seaborn-v0_8-whitegrid" in style.library:
        style.library["seaborn-whitegrid"] = style.library["seaborn-v0_8-whitegrid"]


def legacy_stat_scores_multiple_classes(prediction, target, num_classes):
    if prediction.ndim == target.ndim + 1:
        prediction = prediction.argmax(dim=1)
    prediction = prediction.reshape(-1)
    target = target.reshape(-1)
    values = []
    for class_index in range(int(num_classes)):
        predicted = prediction == class_index
        actual = target == class_index
        values.append(
            (
                (predicted & actual).sum(),
                (predicted & ~actual).sum(),
                (~predicted & ~actual).sum(),
                (~predicted & actual).sum(),
                actual.sum(),
            )
        )
    return tuple(torch.stack([row[index] for row in values]) for index in range(5))


def legacy_reduce(value, reduction="elementwise_mean"):
    if reduction in (None, "none"):
        return value
    if reduction in ("elementwise_mean", "mean"):
        return value.mean()
    if reduction == "sum":
        return value.sum()
    raise ValueError(f"Unsupported legacy metric reduction: {reduction}")


def install_lightning_metric_alias() -> None:
    """Expose the pre-1.5 Lightning Metric paths used by pinned UniAD."""

    try:
        import_module("pytorch_lightning.metrics.metric")
    except ImportError:
        try:
            from torchmetrics import Metric
        except ImportError:
            return
    else:
        Metric = None
    package_name = "pytorch_lightning.metrics"
    package = sys.modules.get(package_name)
    if package is None:
        package = ModuleType(package_name)
        package.__path__ = []
        sys.modules[package_name] = package
    if Metric is not None:
        class LegacyMetric(Metric):
            def __init__(self, *args, compute_on_step=None, **kwargs):
                del compute_on_step
                super().__init__(*args, **kwargs)

        module_name = f"{package_name}.metric"
        module = ModuleType(module_name)
        module.Metric = LegacyMetric
        package.metric = module
        sys.modules[module_name] = module
    functional_name = f"{package_name}.functional"
    functional = sys.modules.get(functional_name)
    if functional is None:
        functional = ModuleType(functional_name)
        functional.__path__ = []
        sys.modules[functional_name] = functional
        package.functional = functional
    for suffix, attribute, value in (
        ("classification", "stat_scores_multiple_classes", legacy_stat_scores_multiple_classes),
        ("reduction", "reduce", legacy_reduce),
    ):
        module_name = f"{functional_name}.{suffix}"
        try:
            import_module(module_name)
        except ImportError:
            module = ModuleType(module_name)
            setattr(module, attribute, value)
            setattr(functional, suffix, module)
            sys.modules[module_name] = module


def _enable_inference_backend_flags() -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def activate_official_packages(*, enable_inference_backend: bool = False) -> None:
    """Preflight and then persistently bind the package-owned official stack."""

    package = __package__
    bundled = {
        public_name: import_module(f"{package}.{public_name}")
        for public_name in ("llava", "projects")
    }
    for public_name, module in bundled.items():
        existing = sys.modules.get(public_name)
        if existing is not None and existing is not module:
            origin = getattr(existing, "__file__", None)
            raise ModelConfigError(
                f"OpenDriveVLA requires bundled {public_name}, but another package is "
                f"already loaded from {origin or '<unknown>'}"
            )

    install_matplotlib_style_alias()
    install_lightning_metric_alias()
    activate_mmdetection3d()
    if enable_inference_backend:
        _enable_inference_backend_flags()
    for public_name, module in bundled.items():
        sys.modules[public_name] = module


def vision_tower_test_mode(config: Mapping[str, Any]) -> bool:
    run = config.get("RUN", {})
    mode = str(run.get("MODE", "train") if isinstance(run, Mapping) else "train")
    return mode.lower() in {"eval", "evaluation", "inference", "predict", "test"}


def load_official_model(
    path: str | Path,
    native_config: Mapping[str, Any],
    load_kwargs: Mapping[str, Any],
):
    """Load upstream modules under only temporary cwd and local-HF scopes."""

    package_root = Path(__file__).parent
    overwrite = load_kwargs.get("overwrite_config", {})
    inference = bool(
        isinstance(overwrite, Mapping)
        and overwrite.get("vision_tower_test_mode", False)
    )
    with local_huggingface_environment(path), working_directory(package_root):
        activate_official_packages(enable_inference_backend=inference)
        builder = import_module("llava.model.builder")
        mm_utils = import_module("llava.mm_utils")
        conversation = import_module("llava.conversation")
        tokenizer, model, _image_processor, _context = builder.load_pretrained_model(
            str(path),
            model_base=None,
            model_name=str(native_config.get("MODEL_NAME", "llava_qwen")),
            device_map=native_config.get("DEVICE_MAP", "auto"),
            **dict(load_kwargs),
        )
        template = conversation.conv_templates["qwen_planning_oriented_vlm"]
    return tokenizer, model, mm_utils, template


__all__ = [
    "activate_official_packages",
    "install_lightning_metric_alias",
    "install_matplotlib_style_alias",
    "legacy_reduce",
    "legacy_stat_scores_multiple_classes",
    "load_official_model",
    "local_huggingface_environment",
    "vision_tower_test_mode",
    "working_directory",
]
