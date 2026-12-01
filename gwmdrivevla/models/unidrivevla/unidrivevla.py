# Modified for GWMDriveVLA: package namespace and integration names.
"""Conventional framework entry for the preserved native UniDriveVLA detector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch

from gwmdrivevla.engine.batch import unbatch_canonical
from gwmdrivevla.engine.contracts import LossResult
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError, experiment_data_config

from . import official_runtime
from .output_adapter import UniDriveVLAOutputAdapter
from .processor import UniDriveVLAProcessor


def _value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


class UniDriveVLAModel(BaseModel):
    """Own construction and computation while preserving native key domains."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_model: torch.nn.Module,
        official_config: Any,
        native_transform: Any,
        configured_num_gpus: int | None,
        runtime_num_gpus: int,
        flavor: str | None = None,
        checkpoint_role: str | None = None,
        recipe: str | None = None,
    ) -> None:
        super().__init__(config)
        self.native_model = native_model
        self.official_config = official_config
        self.native_transform = native_transform
        self.flavor = str(
            flavor or self.model_config.get("FLAVOR", "nuscenes")
        ).lower()
        if self.flavor not in {"nuscenes", "bench2drive"}:
            raise ModelConfigError(
                "UniDriveVLA MODEL.FLAVOR must be nuscenes or bench2drive"
            )
        self.checkpoint_role = str(
            checkpoint_role or self.model_config.get("CHECKPOINT_ROLE", "none")
        ).lower()
        self.recipe = recipe or self.model_config.get("RECIPE")
        self.interval_seconds = float(
            self.model_config.get("INTERVAL_SECONDS", 0.5)
        )
        self._configured_num_gpus = configured_num_gpus
        self._runtime_num_gpus = int(runtime_num_gpus)
        self._previous_temporal_layout: (
            tuple[tuple[str, str, float, str, str], ...] | None
        ) = None
        self._native_temporal_state_dirty = False

        task_config = experiment_data_config(self.config).get("TASKS", {})
        if isinstance(task_config, Mapping):
            tasks = tuple(str(name).lower() for name in task_config)
        elif isinstance(task_config, Sequence) and not isinstance(
            task_config, (str, bytes)
        ):
            tasks = tuple(str(name).lower() for name in task_config)
        else:
            raise ModelConfigError("UniDriveVLA TASKS must be a mapping or sequence")
        mode = str(_value(self.config.get("RUN", {}), "MODE", "train")).lower()
        inference = mode not in {"train", "training"}
        if inference and self.flavor == "nuscenes" and "occupancy" in tasks:
            raise ModelConfigError(
                "UniDriveVLA occupancy is training-only and cannot be requested at inference"
            )
        if inference and self.flavor == "bench2drive":
            unsupported = sorted(set(tasks) - {"planning"})
            if unsupported:
                raise ModelConfigError(
                    "UniDriveVLA Bench2Drive framework output is planning-only; "
                    f"unsupported tasks: {unsupported}"
                )
        adapter_tasks = ("planning",) if self.flavor == "bench2drive" else tasks
        classes = self.model_config.get("CLASSES") or _value(
            official_config, "class_names"
        ) or _value(official_config, "det_class_names")
        map_classes = self.model_config.get("MAP_CLASSES") or _value(
            official_config, "map_class_names"
        )
        evaluation = _value(official_config, "evaluation", {})
        eval_mode = _value(official_config, "eval_mode") or _value(
            evaluation, "eval_mode", {}
        )
        self.output_adapter = UniDriveVLAOutputAdapter(
            tasks=adapter_tasks,
            classes=classes,
            map_classes=map_classes,
            interval_seconds=self.interval_seconds,
            planning_coordinate_system=self.model_config.get(
                "PLANNING_COORDINATE_SYSTEM",
                "x_right_y_forward" if self.flavor == "nuscenes"
                else "x_forward_y_left_z_up",
            ),
            tracking_threshold=float(
                self.model_config.get(
                    "TRACKING_THRESHOLD",
                    _value(eval_mode, "tracking_threshold", 0.2),
                )
            ),
            motion_threshold=float(
                self.model_config.get(
                    "MOTION_THRESHOLD",
                    _value(eval_mode, "motion_threshhold", 0.2),
                )
            ),
        )

    @property
    def configured_num_gpus(self) -> int | None:
        return self._configured_num_gpus

    @property
    def runtime_num_gpus(self) -> int:
        return self._runtime_num_gpus

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        device: torch.device,
        distributed: Any,
    ) -> "UniDriveVLAModel":
        components = official_runtime.construct_official_components(
            config, device=device, distributed=distributed
        )
        return cls(
            config,
            native_model=components.native_model,
            official_config=components.official_config,
            native_transform=components.native_transform,
            configured_num_gpus=components.configured_num_gpus,
            runtime_num_gpus=components.runtime_num_gpus,
            flavor=components.flavor,
            checkpoint_role=components.checkpoint_role,
            recipe=components.recipe,
        )

    @staticmethod
    def _layout(
        native_batch: Mapping[str, Any],
    ) -> tuple[tuple[str, str, float, str, str], ...]:
        metas = native_batch.get("img_metas")
        if isinstance(metas, Mapping):
            metas = [metas]
        if not isinstance(metas, (list, tuple)) or not metas:
            raise ValueError(
                "UniDriveVLA inference requires per-sample img_metas for temporal safety"
            )
        layout = []
        for index, meta in enumerate(metas):
            if not isinstance(meta, Mapping):
                raise TypeError(
                    f"UniDriveVLA img_metas[{index}] must be a mapping"
                )
            temporal = meta.get("_gwmdrivevla_temporal")
            identity = temporal if isinstance(temporal, Mapping) else meta
            scene = identity.get("scene_token", identity.get("scene_id"))
            token = identity.get("token", identity.get("sample_idx", ""))
            timestamp = identity.get("timestamp", meta.get("timestamp"))
            if scene in (None, "") or timestamp is None:
                raise ValueError(
                    f"UniDriveVLA img_metas[{index}] requires scene and timestamp"
                )
            try:
                timestamp = float(timestamp)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"UniDriveVLA img_metas[{index}] timestamp must be numeric"
                ) from exc
            layout.append(
                (
                    str(scene),
                    str(token or ""),
                    timestamp,
                    str(
                        identity.get(
                            "prev_token", meta.get("prev", meta.get("prev_idx", ""))
                        )
                        or ""
                    ),
                    str(
                        identity.get(
                            "next_token", meta.get("next", meta.get("next_idx", ""))
                        )
                        or ""
                    ),
                )
            )
        return tuple(layout)

    def _is_discontinuous(
        self, layout: tuple[tuple[str, str, float, str, str], ...]
    ) -> bool:
        previous = self._previous_temporal_layout
        if previous is None:
            return False
        if len(previous) != len(layout):
            return True
        for old, current in zip(previous, layout, strict=True):
            old_scene, old_token, old_time, _old_prev, old_next = old
            scene, token, timestamp, prev_token, _next_token = current
            delta = timestamp - old_time
            if (
                scene != old_scene
                or not math.isfinite(timestamp)
                or not math.isfinite(old_time)
                or delta <= 0
            ):
                return True
            link_evidence = bool(old_next or prev_token)
            if link_evidence:
                complete = bool(old_token and old_next and token and prev_token)
                if (
                    not complete
                    or old_next != token
                    or prev_token != old_token
                ):
                    return True
            elif not 0.4 <= delta <= 0.6:
                return True
        return False

    def _reset_temporal_state(self) -> None:
        planning_head = getattr(self.native_model, "planning_head", None)
        decoder = getattr(planning_head, "unified_decoder", None)
        if decoder is None:
            return
        banks: list[Any] = []
        for name in (
            "det_instance_bank",
            "map_instance_bank",
            "ego_instance_bank",
        ):
            bank = getattr(decoder, name, None)
            if bank is not None:
                banks.append(bank)
        if self.flavor == "bench2drive":
            for name in (
                "det_instance_bank_list",
                "map_instance_bank_list",
                "ego_instance_bank_list",
            ):
                values = getattr(decoder, name, ())
                if isinstance(values, (list, tuple)):
                    banks.extend(values)
        seen: set[int] = set()
        for bank in banks:
            identity = id(bank)
            if identity in seen:
                continue
            seen.add(identity)
            reset = getattr(bank, "reset", None)
            if callable(reset):
                reset()
        if self.flavor == "bench2drive":
            if hasattr(decoder, "run_step"):
                decoder.run_step = 0
            if hasattr(decoder, "_stage1_cache"):
                decoder._stage1_cache = {}

    def reset_closed_loop(self) -> None:
        """Reset native temporal banks at an explicit simulator route boundary."""

        self._reset_temporal_state()
        self._previous_temporal_layout = None
        self._native_temporal_state_dirty = False

    def forward(self, native_batch: Mapping[str, Any]) -> Any:
        if not isinstance(native_batch, Mapping):
            raise TypeError("UniDriveVLA forward expects a native batch mapping")
        layout = None
        if self.training:
            # Native training may populate temporal banks even when forward raises.
            self._native_temporal_state_dirty = True
        else:
            layout = self._layout(native_batch)
            if (
                self._native_temporal_state_dirty
                or self._is_discontinuous(layout)
            ):
                self._native_temporal_state_dirty = True
                self._reset_temporal_state()
                self._previous_temporal_layout = None
        official_batch = dict(native_batch)
        metas = official_batch.get("img_metas")
        if isinstance(metas, Mapping):
            official_batch["img_metas"] = {
                key: value
                for key, value in metas.items()
                if key != "_gwmdrivevla_temporal"
            }
        elif isinstance(metas, (list, tuple)):
            official_batch["img_metas"] = [
                {
                    key: value
                    for key, value in meta.items()
                    if key != "_gwmdrivevla_temporal"
                }
                if isinstance(meta, Mapping)
                else meta
                for meta in metas
            ]
        if layout is not None:
            # Treat an interrupted native forward as dirty until a reset succeeds.
            self._native_temporal_state_dirty = True
        invocation = {"return_loss": self.training}
        if not self.training:
            invocation["rescale"] = True
        output = self.native_model(**invocation, **official_batch)
        if layout is not None:
            self._previous_temporal_layout = layout
            self._native_temporal_state_dirty = False
        return output

    def get_loss(self, output: Any, batch: Any) -> LossResult:
        del batch
        if not isinstance(output, Mapping):
            raise TypeError("UniDriveVLA training forward must return a loss mapping")
        losses = {
            str(name): value.mean() if value.ndim else value
            for name, value in output.items()
            if "loss" in str(name).lower() and isinstance(value, torch.Tensor)
        }
        if not losses:
            raise ValueError("UniDriveVLA returned no differentiable loss tensors")
        total = sum(losses.values())
        return LossResult(
            total, {name: value.detach() for name, value in losses.items()}
        )

    def get_predictions(
        self,
        output: Any,
        batch: Any,
        canonical_batch: Any = None,
    ) -> list[dict[str, dict[str, Any]]]:
        if isinstance(output, Mapping):
            outputs = [output]
        elif isinstance(output, (list, tuple)):
            outputs = list(output)
        else:
            raise TypeError(
                "UniDriveVLA evaluation forward must return per-sample mappings"
            )
        if not all(isinstance(item, Mapping) for item in outputs):
            raise TypeError("UniDriveVLA sample outputs must all be mappings")
        wrapped = [isinstance(item.get("img_bbox"), Mapping) for item in outputs]
        if wrapped and any(wrapped) and not all(wrapped):
            raise TypeError("UniDriveVLA output has mixed native nesting")
        if not isinstance(batch, Mapping):
            raise TypeError("UniDriveVLA native batch must be a mapping")
        metas = batch.get("img_metas")
        if isinstance(metas, Mapping):
            metas = [metas]
        if not isinstance(metas, (list, tuple)):
            raise ValueError("UniDriveVLA native batch requires per-sample img_metas")
        if not isinstance(canonical_batch, Mapping):
            raise TypeError("UniDriveVLA prediction requires the canonical batch")
        samples = unbatch_canonical(canonical_batch)
        if not (len(outputs) == len(metas) == len(samples)):
            raise ValueError(
                "UniDriveVLA decode batch lengths differ: "
                f"outputs={len(outputs)}, metas={len(metas)}, samples={len(samples)}"
            )
        return [
            self.output_adapter.decode(item, sample, meta)
            for item, sample, meta in zip(outputs, samples, metas, strict=True)
        ]

    @torch.no_grad()
    def infer_closed_loop(
        self,
        native_batch: Mapping[str, Any],
        canonical_batch: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Run and decode exactly one simulator frame through the model boundary."""

        predictions = self.get_predictions(
            self(native_batch), native_batch, canonical_batch
        )
        if len(predictions) != 1:
            raise ValueError(
                "UniDriveVLA closed-loop inference requires exactly one sample"
            )
        return predictions[0]

    def get_trainer_defaults(self) -> Mapping[str, Any]:
        from .training_policy import trainer_defaults

        if str(_value(self.config.get("RUN", {}), "MODE", "train")).lower() not in {"train", "training"}:
            return {}
        return trainer_defaults(self.official_config)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        return self.native_model.state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        mode = str(_value(self.config.get("RUN", {}), "MODE", "train")).lower()
        if mode not in {"train", "training"}:
            # EMAHook saves shadow buffers, not swapped inference weights.
            # Do not allocate a second full model just to consume those buffers.
            shadows = {
                "ema_" + name.replace(".", "_"): parameter
                for name, parameter in self.native_model.named_parameters()
            }
            removable = set(state_dict) & set(shadows)
            for name in removable:
                tensor = state_dict[name]
                if not isinstance(tensor, torch.Tensor) or tensor.shape != shadows[name].shape:
                    raise RuntimeError(f"Invalid UniDriveVLA checkpoint EMA buffer {name!r}")
            if removable:
                state_dict = state_dict.copy()
                for name in removable:
                    del state_dict[name]
        return self.native_model.load_state_dict(
            state_dict, strict=strict, assign=assign
        )


Model = UniDriveVLAModel
Processor = UniDriveVLAProcessor


__all__ = ["Model", "Processor", "UniDriveVLAModel"]
