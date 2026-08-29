"""CWMDriveVLA lifecycle for the copied official OpenDriveVLA model."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from importlib import import_module
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import torch

from cwmdrivevla.engine import LossResult, Trainer
from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config
from cwmdrivevla.vendor.mmdetection3d_1_0_0rc6.activate import (
    activate_mmdetection3d,
)

from .processor import (
    OpenDriveVLAProcessor,
    official_qwen_preprocess,
    parse_trajectory,
)


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def _local_huggingface_environment(model_path: str | Path):
    """Prevent unused upstream templates downloading for a local checkpoint."""

    path = Path(model_path).expanduser()
    if not path.exists():
        yield
        return
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {name: os.environ.get(name) for name in names}
    cached_flags = []
    try:
        for name in names:
            os.environ[name] = "1"
        for module_name, attribute in (
            ("huggingface_hub.constants", "HF_HUB_OFFLINE"),
            ("transformers.utils.hub", "_is_offline_mode"),
        ):
            module = sys.modules.get(module_name)
            if module is not None and hasattr(module, attribute):
                cached_flags.append((module, attribute, getattr(module, attribute)))
                setattr(module, attribute, True)
        yield
    finally:
        for module, attribute, value in reversed(cached_flags):
            setattr(module, attribute, value)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _install_matplotlib_style_alias() -> None:
    """Keep the pinned upstream map module working with modern Matplotlib."""

    try:
        import matplotlib.style as style
    except ImportError:
        return
    if "seaborn-whitegrid" not in style.library and "seaborn-v0_8-whitegrid" in style.library:
        style.library["seaborn-whitegrid"] = style.library["seaborn-v0_8-whitegrid"]


def _legacy_stat_scores_multiple_classes(prediction, target, num_classes):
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


def _legacy_reduce(value, reduction="elementwise_mean"):
    if reduction in (None, "none"):
        return value
    if reduction in ("elementwise_mean", "mean"):
        return value.mean()
    if reduction == "sum":
        return value.sum()
    raise ValueError(f"Unsupported legacy metric reduction: {reduction}")


def _install_lightning_metric_alias() -> None:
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
        ("classification", "stat_scores_multiple_classes", _legacy_stat_scores_multiple_classes),
        ("reduction", "reduce", _legacy_reduce),
    ):
        module_name = f"{functional_name}.{suffix}"
        try:
            import_module(module_name)
        except ImportError:
            module = ModuleType(module_name)
            setattr(module, attribute, value)
            setattr(functional, suffix, module)
            sys.modules[module_name] = module


def _activate_official_packages() -> None:
    """Bind upstream absolute imports to this package-owned source exactly once."""

    activate_mmdetection3d()
    package = __package__
    for public_name in ("llava", "projects"):
        qualified = f"{package}.{public_name}"
        bundled = import_module(qualified)
        existing = sys.modules.get(public_name)
        if existing is not None and existing is not bundled:
            origin = getattr(existing, "__file__", None)
            raise ModelConfigError(
                f"OpenDriveVLA requires bundled {public_name}, but another package is "
                f"already loaded from {origin or '<unknown>'}"
            )
        sys.modules[public_name] = bundled


def _vision_tower_test_mode(config: Mapping[str, Any]) -> bool:
    run = config.get("RUN", {})
    mode = str(run.get("MODE", "train") if isinstance(run, Mapping) else "train")
    return mode.lower() in {"eval", "evaluation", "inference", "predict", "test"}


def _load_official_model(
    path: str | Path,
    native_config: Mapping[str, Any],
    load_kwargs: Mapping[str, Any],
):
    """Load all upstream modules while local-only Hugging Face mode is active."""

    package_root = Path(__file__).parent
    with _local_huggingface_environment(path), _working_directory(package_root):
        _activate_official_packages()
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


class OpenDriveVLATrainer(Trainer):
    """Adapt canonical batches around the native OpenDriveVLA LLaVA model."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        tokenizer: Any | None = None,
        processor: OpenDriveVLAProcessor | None = None,
        **kwargs: Any,
    ) -> None:
        config = normalized_config(config)
        if _vision_tower_test_mode(config):
            # Match drivevla/inference_drivevla.py before the first batch.
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        native_config = model_config(config)
        runtime = kwargs.get("distributed")
        if bool(getattr(runtime, "enabled", False)):
            # Each torchrun worker must own one device; Hugging Face "auto"
            # would otherwise spread every worker across all visible GPUs.
            native_config["DEVICE_MAP"] = int(runtime.local_rank)
        self.future_steps = int(native_config.get("FUTURE_STEPS", 6))
        self.interval_seconds = float(native_config.get("INTERVAL_SECONDS", 0.5))
        precision = str(native_config.get("AUTOCAST_DTYPE", "float16")).lower()
        if precision not in {"float16", "fp16", "bfloat16", "bf16"}:
            raise ModelConfigError(
                "OpenDriveVLA MODEL.AUTOCAST_DTYPE must be float16/fp16 or bfloat16/bf16"
            )
        self.autocast_dtype = (
            torch.bfloat16 if precision in {"bfloat16", "bf16"} else torch.float16
        )
        if model is None:
            path = native_config.get("MODEL_PATH")
            if not path:
                raise ModelConfigError("OpenDriveVLA requires MODEL.MODEL_PATH")
            _install_matplotlib_style_alias()
            _install_lightning_metric_alias()
            load_kwargs: dict[str, Any] = {
                "multimodal": True,
                "overwrite_config": {
                    "image_aspect_ratio": "pad",
                    "vision_tower_test_mode": _vision_tower_test_mode(config),
                },
            }
            attention = native_config.get("ATTN_IMPLEMENTATION")
            if attention:
                load_kwargs["attn_implementation"] = attention
            tokenizer, model, mm_utils, template = _load_official_model(
                path, native_config, load_kwargs
            )

            def train_formatter(conversations, selected_tokenizer):
                return official_qwen_preprocess(
                    conversations,
                    selected_tokenizer,
                    system_message=template.system,
                )

            def eval_formatter(question, selected_tokenizer):
                conv = template.copy()
                conv.clear_conversation()
                conv.append_message(conv.roles[0], question)
                conv.append_message(conv.roles[1], None)
                return mm_utils.tokenizer_uniad_token(
                    conv.get_prompt(), selected_tokenizer, return_tensors="pt"
                )

            processor = OpenDriveVLAProcessor(
                native_config,
                tokenizer=tokenizer,
                train_formatter=train_formatter,
                eval_formatter=eval_formatter,
            )
        if tokenizer is None or processor is None:
            raise ModelConfigError(
                "Injected OpenDriveVLA model also requires tokenizer and processor"
            )
        self.tokenizer = tokenizer
        trainer_config = dict(config.get("TRAINER", {}))
        trainer_config.setdefault("MOVE_MODEL_TO_DEVICE", False)
        config["TRAINER"] = trainer_config
        super().__init__(config, model=model, processor=processor, **kwargs)

    @staticmethod
    def _model_inputs(native_batch: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in native_batch.items()
            if key not in {"sample_id", "question"}
        }

    def forward_native(self, native_batch, *, training: bool):
        inputs = self._model_inputs(native_batch)
        if training:
            with self._autocast():
                return self.model(**inputs)
        input_ids = inputs.pop("input_ids")
        with self._autocast():
            generated = self.model.generate(
                input_ids,
                **inputs,
                do_sample=False,
                temperature=0,
                max_new_tokens=int(self.model_config.get("MAX_NEW_TOKENS", 512)),
                num_beams=1,
            )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def _autocast(self):
        if self.native_device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def compute_loss(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        loss = (
            native_output.get("loss")
            if isinstance(native_output, Mapping)
            else getattr(native_output, "loss", None)
        )
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("OpenDriveVLA forward must return a scalar .loss")
        return LossResult(loss, {"lm_loss": loss.detach()})

    def decode_predictions(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        return [
            {
                "planning": {
                    "trajectory": parse_trajectory(text, steps=self.future_steps),
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": self.interval_seconds,
                },
                "language": {"answer": str(text)},
            }
            for text in native_output
        ]


__all__ = [
    "OpenDriveVLATrainer",
    "_install_lightning_metric_alias",
    "_install_matplotlib_style_alias",
    "_legacy_reduce",
    "_legacy_stat_scores_multiple_classes",
    "_local_huggingface_environment",
]
