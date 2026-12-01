# Modified for GWMDriveVLA: package namespace and integration names.
"""Thin framework model entry for the official OpenDriveVLA implementation."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from gwmdrivevla.engine import LossResult
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

from . import official_runtime
from .processor import official_qwen_preprocess, parse_trajectory


@dataclass(frozen=True)
class OpenDriveVLAGeneration:
    generated_ids: torch.Tensor
    texts: list[str]


class OpenDriveVLAModel(BaseModel):
    """Adapt canonical native batches without replacing the official model."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_model: torch.nn.Module,
        tokenizer: Any,
        train_formatter: Any,
        eval_formatter: Any,
    ) -> None:
        super().__init__(config)
        self.native_model = native_model
        self.tokenizer = tokenizer
        self.train_formatter = train_formatter
        self.eval_formatter = eval_formatter
        self.future_steps = int(self.model_config.get("FUTURE_STEPS", 6))
        self.interval_seconds = float(self.model_config.get("INTERVAL_SECONDS", 0.5))
        self.max_new_tokens = int(self.model_config.get("MAX_NEW_TOKENS", 512))
        precision = str(self.model_config.get("AUTOCAST_DTYPE", "float16")).lower()
        if precision not in {"float16", "fp16", "bfloat16", "bf16"}:
            raise ModelConfigError(
                "OpenDriveVLA MODEL.AUTOCAST_DTYPE must be float16/fp16 or bfloat16/bf16"
            )
        self.autocast_dtype = (
            torch.bfloat16 if precision in {"bfloat16", "bf16"} else torch.float16
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        device: torch.device,
        distributed: Any,
    ) -> "OpenDriveVLAModel":
        del device
        config = normalized_config(config)
        native_config = model_config(config)
        path_value = native_config.get("MODEL_PATH")
        if not path_value:
            raise ModelConfigError("OpenDriveVLA requires MODEL.MODEL_PATH")
        candidate = Path(str(path_value)).expanduser()
        path: str | Path = candidate.resolve() if candidate.exists() else str(path_value)
        if (
            bool(getattr(distributed, "enabled", False))
            and str(native_config.get("DEVICE_MAP", "auto")).lower() == "auto"
        ):
            native_config["DEVICE_MAP"] = int(distributed.local_rank)
        load_kwargs: dict[str, Any] = {
            "multimodal": True,
            "overwrite_config": {
                "image_aspect_ratio": "pad",
                "vision_tower_test_mode": official_runtime.vision_tower_test_mode(config),
            },
        }
        attention = native_config.get("ATTN_IMPLEMENTATION")
        if attention:
            load_kwargs["attn_implementation"] = attention
        tokenizer, native_model, mm_utils, template = official_runtime.load_official_model(
            path, native_config, load_kwargs
        )

        def train_formatter(conversations, selected_tokenizer):
            return official_qwen_preprocess(
                conversations,
                selected_tokenizer,
                system_message=template.system,
            )

        def eval_formatter(question, selected_tokenizer):
            conversation = template.copy()
            conversation.clear_conversation()
            conversation.append_message(conversation.roles[0], question)
            conversation.append_message(conversation.roles[1], None)
            return mm_utils.tokenizer_uniad_token(
                conversation.get_prompt(), selected_tokenizer, return_tensors="pt"
            )

        return cls(
            config,
            native_model=native_model,
            tokenizer=tokenizer,
            train_formatter=train_formatter,
            eval_formatter=eval_formatter,
        )

    @staticmethod
    def _model_inputs(native_batch: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in native_batch.items()
            if key not in {"sample_id", "question"}
        }

    def _native_parameter_device(self) -> torch.device:
        parameter = next(self.native_model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(self.native_model.buffers(), None)
        return buffer.device if buffer is not None else torch.device("cpu")

    def _autocast(self):
        if self._native_parameter_device().type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def forward(self, native_batch: Mapping[str, Any]) -> Any:
        inputs = self._model_inputs(native_batch)
        if "input_ids" in inputs:
            inputs["input_ids"] = inputs["input_ids"].to(
                self._native_parameter_device()
            )
        if self.training:
            with self._autocast():
                return self.native_model(**inputs)
        input_ids = inputs.pop("input_ids")
        with self._autocast():
            generated = self.native_model.generate(
                input_ids,
                **inputs,
                do_sample=False,
                temperature=0,
                max_new_tokens=self.max_new_tokens,
                num_beams=1,
            )
        texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return OpenDriveVLAGeneration(generated, list(texts))

    def get_loss(self, output: Any, batch: Any) -> LossResult:
        del batch
        loss = (
            output.get("loss")
            if isinstance(output, Mapping)
            else getattr(output, "loss", None)
        )
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("OpenDriveVLA forward must return a scalar .loss")
        return LossResult(loss, {"lm_loss": loss.detach()})

    def get_predictions(
        self,
        output: OpenDriveVLAGeneration,
        batch: Any,
        canonical_batch: Any = None,
    ) -> list[dict[str, dict[str, Any]]]:
        del batch, canonical_batch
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
            for text in output.texts
        ]

    def get_trainer_defaults(self) -> Mapping[str, Any]:
        return {"MOVE_MODEL_TO_DEVICE": False}

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        return self.native_model.state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self.native_model.load_state_dict(
            state_dict,
            strict=strict,
            assign=assign,
        )


Model = OpenDriveVLAModel


__all__ = ["Model", "OpenDriveVLAGeneration", "OpenDriveVLAModel"]
