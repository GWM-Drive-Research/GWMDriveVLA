"""CWMDriveVLA lifecycle for the copied official UniDriveVLA detectors."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import importlib.util
import math
import os
from pathlib import Path
import sys
from typing import Any

import torch

from cwmdrivevla.engine import LossResult, Trainer, unbatch_canonical
from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config
from cwmdrivevla.vendor.mmdetection3d_1_0_0rc6.activate import activate_mmdetection3d

from .processor import UniDriveVLAProcessor
from .output_adapter import UniDriveVLAOutputAdapter


def _install_mmcv_deepspeed_compatibility() -> None:
    """Provide the symbol required by UniDriveVLA's patched MMCV API."""

    try:
        import mmcv.parallel as parallel
    except ImportError as exc:
        raise ModelConfigError("UniDriveVLA requires mmcv with CUDA support") from exc
    if hasattr(parallel, "MMDeepSpeedEngine"):
        return
    try:
        from deepspeed import DeepSpeedEngine
    except ImportError as exc:
        raise ModelConfigError(
            "UniDriveVLA requires DeepSpeed when MMCV does not expose "
            "MMDeepSpeedEngine"
        ) from exc
    parallel.MMDeepSpeedEngine = DeepSpeedEngine


@contextmanager
def _official_environment(project_root: Path, config: Mapping[str, Any]):
    """Apply and then restore the process context expected by official configs."""

    working_directory = Path(config.get("WORKING_DIRECTORY") or project_root)
    if not working_directory.is_absolute():
        working_directory = project_root / working_directory
    working_directory = working_directory.resolve()
    if not working_directory.is_dir():
        raise ModelConfigError(
            f"UniDriveVLA working directory does not exist: {working_directory}"
        )
    config_env = config.get("CONFIG_ENV", {})
    if not isinstance(config_env, Mapping):
        raise ModelConfigError("UniDriveVLA MODEL.CONFIG_ENV must be a mapping")
    previous_cwd = Path.cwd()
    previous_env = {str(name): os.environ.get(str(name)) for name in config_env}
    try:
        os.chdir(working_directory)
        for name, value in config_env.items():
            if value is None:
                os.environ.pop(str(name), None)
            else:
                os.environ[str(name)] = str(value)
        yield working_directory
    finally:
        os.chdir(previous_cwd)
        for name, value in previous_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _activate_project_flavor(flavor: str) -> Path:
    """Bind the selected official ``projects`` package without merging flavors."""

    activate_mmdetection3d()
    project_root = Path(__file__).parent / flavor
    if not project_root.is_dir():
        raise ModelConfigError(f"UniDriveVLA bundled flavor is missing: {project_root}")
    qualified = f"{__package__}.{flavor}.projects"
    bundled = __import__(qualified, fromlist=["projects"])
    existing = sys.modules.get("projects")
    if existing is not None and existing is not bundled:
        origin = getattr(existing, "__file__", None)
        raise ModelConfigError(
            "A different projects package or UniDriveVLA flavor is already loaded "
            f"from {origin or '<unknown>'}; run flavors in separate processes"
        )
    sys.modules["projects"] = bundled
    return project_root


def _resolve_official_config_path(project_root: Path, value: str | Path) -> Path:
    """Resolve a native config from the selected bundled project flavor."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    bundled = project_root / path
    return bundled if bundled.is_file() else path.resolve()


def _install_qwen_overlay(package_root: Path) -> None:
    try:
        import transformers
        import transformers.models.qwen3_vl as package
    except ImportError as exc:
        raise ModelConfigError("UniDriveVLA requires transformers==4.57.1") from exc
    if str(transformers.__version__) != "4.57.1":
        raise ModelConfigError(
            f"UniDriveVLA requires transformers==4.57.1, got {transformers.__version__}"
        )
    path = (
        package_root
        / "qwenvl3"
        / "transformers_replace"
        / "models"
        / "qwen3_vl"
        / "modeling_qwen3_vl.py"
    )
    module_name = "transformers.models.qwen3_vl.modeling_qwen3_vl"
    existing = sys.modules.get(module_name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == path.resolve():
        return
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ModelConfigError(f"Cannot load UniDriveVLA Qwen3-VL overlay: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    setattr(package, "modeling_qwen3_vl", module)


class UniDriveVLATrainer(Trainer):
    """Preserve native detector structure while owning train/eval lifecycle."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        processor: UniDriveVLAProcessor | None = None,
        official_config: Any = None,
        **kwargs: Any,
    ) -> None:
        config = normalized_config(config)
        runtime = kwargs.get("distributed")
        world_size = int(getattr(runtime, "world_size", 1))
        distributed_enabled = bool(getattr(runtime, "enabled", False))
        model_section = config.get("MODEL")
        if not isinstance(model_section, dict):
            model_section = config
        config_env = model_section.get("CONFIG_ENV", {})
        if not isinstance(config_env, Mapping):
            raise ModelConfigError("UniDriveVLA MODEL.CONFIG_ENV must be a mapping")
        config_env = dict(config_env)
        configured_num_gpus = config_env.get("NUM_GPUS")
        if configured_num_gpus is not None:
            try:
                configured_num_gpus = int(configured_num_gpus)
            except (TypeError, ValueError) as exc:
                raise ModelConfigError(
                    "UniDriveVLA MODEL.CONFIG_ENV.NUM_GPUS must be an integer"
                ) from exc
        if (
            distributed_enabled
            and configured_num_gpus is not None
            and configured_num_gpus != world_size
        ):
            raise ModelConfigError(
                "UniDriveVLA CONFIG_ENV.NUM_GPUS "
                f"{configured_num_gpus} conflicts with runtime world size {world_size}"
            )
        self.configured_num_gpus = configured_num_gpus
        self.runtime_num_gpus = world_size
        config_env["NUM_GPUS"] = world_size
        model_section["CONFIG_ENV"] = config_env
        native_config = model_config(config)
        self.flavor = str(native_config.get("FLAVOR", "nuscenes")).lower()
        if self.flavor not in {"nuscenes", "bench2drive"}:
            raise ModelConfigError("UniDriveVLA MODEL.FLAVOR must be nuscenes or bench2drive")
        self.official_config = official_config
        if model is None:
            model, native_transform, processor_config = self._load_official(native_config)
            processor = UniDriveVLAProcessor(
                processor_config, native_transform=native_transform
            )
        if processor is None:
            processor = UniDriveVLAProcessor(native_config)
        self.interval_seconds = float(native_config.get("INTERVAL_SECONDS", 0.5))
        task_names = tuple(str(name).lower() for name in config.get("TASKS", {}))
        if self.flavor == "bench2drive":
            # The unified Bench2Drive protocol currently consumes planning only.
            task_names = tuple(name for name in task_names if name == "planning")
        classes = native_config.get("CLASSES") or _value(
            self.official_config, "class_names"
        ) or _value(self.official_config, "det_class_names")
        map_classes = native_config.get("MAP_CLASSES") or _value(
            self.official_config, "map_class_names"
        )
        eval_mode = _value(self.official_config, "eval_mode")
        if eval_mode is None:
            evaluation = _value(self.official_config, "evaluation", {})
            eval_mode = _value(evaluation, "eval_mode", {})
        self.output_adapter = UniDriveVLAOutputAdapter(
            tasks=task_names,
            classes=classes,
            map_classes=map_classes,
            interval_seconds=self.interval_seconds,
            tracking_threshold=float(
                native_config.get(
                    "TRACKING_THRESHOLD",
                    _value(eval_mode, "tracking_threshold", 0.2),
                )
            ),
            motion_threshold=float(
                native_config.get(
                    "MOTION_THRESHOLD",
                    _value(eval_mode, "motion_threshhold", 0.2),
                )
            ),
        )
        trainer_config = dict(config.get("TRAINER", {}))
        optimizer_hook = _value(self.official_config, "optimizer_config")
        grad_clip = _value(optimizer_hook, "grad_clip")
        if grad_clip:
            trainer_config.setdefault(
                "MAX_GRAD_NORM", float(_value(grad_clip, "max_norm"))
            )
            trainer_config.setdefault(
                "GRAD_NORM_TYPE", float(_value(grad_clip, "norm_type", 2.0))
            )
        config["TRAINER"] = trainer_config
        super().__init__(config, model=model, processor=processor, **kwargs)

    def _load_official(self, config: Mapping[str, Any]):
        config_path = config.get("OFFICIAL_CONFIG_FILE")
        if not config_path:
            raise ModelConfigError("UniDriveVLA requires MODEL.OFFICIAL_CONFIG_FILE")
        package_root = Path(__file__).parent
        project_root = _activate_project_flavor(self.flavor)
        with _official_environment(project_root, config):
            _install_qwen_overlay(package_root)
            _install_mmcv_deepspeed_compatibility()
            __import__("projects.mmdet3d_plugin")
            try:
                from mmcv import Config
                from mmcv.runner import load_checkpoint
                from mmdet.models import build_detector
                from mmdet3d.datasets.pipelines import LoadMultiViewImageFromFiles
                if self.flavor == "bench2drive":
                    from cwmdrivevla.datasets.transforms.unidrivevla.bench2drive import (
                        PhotoMetricDistortionMultiViewImage,
                        ResizeCropFlipImage,
                    )
                else:
                    from cwmdrivevla.datasets.transforms.unidrivevla.nuscenes import (
                        PhotoMetricDistortionMultiViewImage,
                        ResizeCropFlipImage,
                    )
                from cwmdrivevla.datasets.transforms.unidrivevla import (
                    OfficialUniDriveImageTransform,
                )
            except ImportError as exc:
                raise ModelConfigError(
                    "UniDriveVLA requires its pinned Transformers 4.57.1, mmcv, and mmdet"
                ) from exc
            config_path = _resolve_official_config_path(project_root, config_path)
            if not config_path.is_file():
                raise ModelConfigError(
                    f"UniDriveVLA official config does not exist: {config_path}"
                )
            official = Config.fromfile(str(config_path))
            self.official_config = official
            model = build_detector(
                official.model,
                train_cfg=official.get("train_cfg"),
                test_cfg=official.get("test_cfg"),
            )
            checkpoint = config.get("CHECKPOINT")
            if checkpoint:
                load_checkpoint(model, str(checkpoint), map_location="cpu", strict=False)
            else:
                model.init_weights()
            data_aug_conf = dict(official.data.train.data_aug_conf)
            processor_config = dict(config)
            vectorizer = next(
                (
                    item
                    for item in official.data.train.pipeline
                    if str(_value(item, "type", "")).lower()
                    in {"vectorizemap", "vectorizeployline"}
                ),
                None,
            )
            if vectorizer is not None:
                processor_config.setdefault(
                    "MAP_SAMPLE_NUM", int(_value(vectorizer, "sample_num", 20))
                )
            image_transform = OfficialUniDriveImageTransform(
                loader=LoadMultiViewImageFromFiles(to_float32=True),
                resize=ResizeCropFlipImage(),
                photometric=PhotoMetricDistortionMultiViewImage(),
                data_aug_conf=data_aug_conf,
            )
        return model, image_transform, processor_config

    def forward_native(self, native_batch, *, training: bool):
        return self.model(return_loss=training, **native_batch)

    def compute_loss(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        if not isinstance(native_output, Mapping):
            raise TypeError("UniDriveVLA training forward must return a loss mapping")
        losses = {
            str(name): value
            for name, value in native_output.items()
            if "loss" in str(name).lower() and isinstance(value, torch.Tensor)
        }
        if not losses:
            raise ValueError("UniDriveVLA returned no differentiable loss tensors")
        scalar_losses = {
            name: value.mean() if value.ndim else value for name, value in losses.items()
        }
        total = sum(scalar_losses.values())
        return LossResult(
            total, {name: value.detach() for name, value in scalar_losses.items()}
        )

    def decode_predictions(self, native_output, native_batch, canonical_batch):
        if isinstance(native_output, Mapping):
            native_output = [native_output]
        if not isinstance(native_output, (list, tuple)):
            raise TypeError("UniDriveVLA evaluation forward must return per-sample results")
        if not isinstance(native_batch, Mapping):
            raise TypeError("UniDriveVLA native batch must be a mapping")
        native_metas = native_batch.get("img_metas")
        if isinstance(native_metas, Mapping):
            native_metas = [native_metas]
        if not isinstance(native_metas, (list, tuple)):
            raise ValueError("UniDriveVLA native batch requires per-sample img_metas")
        samples = unbatch_canonical(canonical_batch)
        if not (len(native_output) == len(native_metas) == len(samples)):
            raise ValueError(
                "UniDriveVLA decode batch lengths differ: "
                f"outputs={len(native_output)}, metas={len(native_metas)}, "
                f"samples={len(samples)}"
            )
        return [
            self.output_adapter.decode(item, sample, native_meta)
            for item, sample, native_meta in zip(
                native_output, samples, native_metas, strict=True
            )
        ]

    def configure_optimizer(self) -> torch.optim.Optimizer:
        config = self.model_config
        optimizer_config = _value(self.official_config, "optimizer", {})
        base_lr = float(config.get("LEARNING_RATE", _value(optimizer_config, "lr", 1e-4)))
        weight_decay = float(
            config.get("WEIGHT_DECAY", _value(optimizer_config, "weight_decay", 0.0))
        )
        paramwise = _value(optimizer_config, "paramwise_cfg", {})
        custom_keys = _value(paramwise, "custom_keys", {})
        multipliers = dict(config.get("LR_MULTIPLIERS", {}))
        for name, value in dict(custom_keys).items():
            multipliers.setdefault(str(name), _value(value, "lr_mult", 1.0))
        groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            matching = next(
                ((prefix, value) for prefix, value in multipliers.items() if str(prefix) in name),
                None,
            )
            multiplier = float(matching[1]) if matching else 1.0
            decay_multiplier = 1.0
            if matching and str(matching[0]) in custom_keys:
                decay_multiplier = float(
                    _value(custom_keys[str(matching[0])], "decay_mult", 1.0)
                )
            groups.setdefault(
                (base_lr * multiplier, weight_decay * decay_multiplier), []
            ).append(parameter)
        if not groups:
            raise RuntimeError("UniDriveVLA has no trainable parameters")
        return torch.optim.AdamW(
            [
                {"params": parameters, "lr": lr, "weight_decay": decay}
                for (lr, decay), parameters in groups.items()
            ],
            lr=base_lr,
            betas=tuple(_value(optimizer_config, "betas", (0.9, 0.999))),
            eps=float(_value(optimizer_config, "eps", 1e-8)),
        )

    def configure_schedulers(self):
        value = _value(self.official_config, "lr_config")
        runner = _value(self.official_config, "runner")
        if not value or not runner:
            return ()
        if str(_value(value, "policy", "")).lower() != "cosineannealing":
            raise ValueError("UniDriveVLA requires the official CosineAnnealing policy")
        maximum = int(_value(runner, "max_iters"))
        warmup_iters = int(_value(value, "warmup_iters", 0))
        warmup_ratio = float(_value(value, "warmup_ratio", 1.0))
        minimum_ratio = float(_value(value, "min_lr_ratio", 0.0))

        def multiplier(step: int) -> float:
            progress = min(max(step / max(maximum, 1), 0.0), 1.0)
            regular = minimum_ratio + (1.0 - minimum_ratio) * (
                1.0 + math.cos(math.pi * progress)
            ) / 2.0
            if warmup_iters and step < warmup_iters:
                warmup = warmup_ratio + (1.0 - warmup_ratio) * step / warmup_iters
                return regular * warmup
            return regular

        return [torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)]


def _value(mapping: Any, name: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(name, default)
    getter = getattr(mapping, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(mapping, name, default)


__all__ = [
    "UniDriveVLATrainer",
    "_install_mmcv_deepspeed_compatibility",
    "_official_environment",
    "_resolve_official_config_path",
]
