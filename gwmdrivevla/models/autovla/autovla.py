# Modified for GWMDriveVLA: package namespace and integration names.
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from gwmdrivevla.engine.contracts import LossResult
from gwmdrivevla.engine.distributed import DistributedContext
from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.utils.config import (
    ModelConfigError,
    model_config,
    normalized_config,
)

from .configuration import compile_autovla_config

_NATIVE_LIGHTNING_CLASS_NAMES = frozenset({"GRPOAutoVLA", "SFTAutoVLA"})


def _native_lightning_class(name: str):
    injected = globals().get(name)
    if injected is not None:
        return injected
    from . import lightning_modules

    return getattr(lightning_modules, name)


def __getattr__(name: str):
    if name in _NATIVE_LIGHTNING_CLASS_NAMES:
        return _native_lightning_class(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")




class AutoVLA(torch.nn.Module):
    def __init__(self, config, inference=False, device='cpu'):
        super().__init__()
        self.device = device

        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "AutoVLA construction requires transformers with Qwen2.5-VL support"
            ) from exc
        from .action_tokenizer import ActionTokenizer

        model_path = config['model']['pretrained_model_path']
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.action_tokenizer = ActionTokenizer(self.processor.tokenizer,
                                                model_config=config['model'])
        self.vlm.resize_token_embeddings(len(self.processor.tokenizer))

        self.video_conf = config['model']['video']
        self.action_start_id = config['model']['tokens']['action_start_id']
        self.num_poses = int(config['model']['trajectory']['num_poses'])

        self.use_cot = config['model']['use_cot']
        self.gen_conf = config['inference']['sample']

    def predict(self, input_features):
        inputs = self.get_prompt(input_features)
        model_inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        outputs = self.vlm.generate(
            **model_inputs,
            max_length=self.gen_conf['max_length'],
            do_sample=True,
            temperature=self.gen_conf['temperature'],
            top_k=self.gen_conf['top_k'],
            top_p=self.gen_conf['top_p'],
        )

        outputs_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, outputs)
        ]

        outputs_trimmed = outputs_trimmed[0][:-1].cpu() # remove end token
        cot_results = self.processor.decode(outputs_trimmed)
        # if 'Chain-of-Thought is not needed' not in self.processor.decode(outputs_trimmed):
        #     print(self.processor.decode(outputs_trimmed))
        #     print("has cot")
        # else:
        #     print(self.processor.decode(outputs_trimmed))
        #     print("no cot")
        actions_tokens = outputs_trimmed[outputs_trimmed >= self.action_start_id]

        if len(actions_tokens) > self.num_poses:
            actions_tokens = actions_tokens[:self.num_poses]

        trajectory = self.action_tokenizer.decode_token_ids_to_trajectory(actions_tokens)[0, 1:]

        return trajectory, cot_results

    def get_prompt(self, input_features, image_mode="video"):
        # image sensor
        images = input_features['images']

        min_pixels = self.video_conf.get("min_pixels", 28 * 28 * 128)
        max_pixels = self.video_conf.get("max_pixels", 28 * 28 * 128)

        camera_images = {}

        # List of camera types to load
        camera_types = ['front_camera', 'front_left_camera', 'front_right_camera']

        # When sensor_data_path is set, image paths are relative and need the prefix.
        # When it is null/empty (e.g. nuScenes stores full paths), use them as-is.
        for camera_type in camera_types:
            camera_images[camera_type] = []
            for i in range(4):
                img = images[camera_type][i]
                if input_features['sensor_data_path']:
                    camera_images[camera_type].append(
                        os.path.join(input_features['sensor_data_path'], img))
                else:
                    camera_images[camera_type].append(img)

        # Assign to individual variables for message formatting
        front_camera_1, front_camera_2, front_camera_3, front_camera_4 = camera_images['front_camera']
        front_left_camera_1, front_left_camera_2, front_left_camera_3, front_left_camera_4 = camera_images['front_left_camera']
        front_right_camera_1, front_right_camera_2, front_right_camera_3, front_right_camera_4 = camera_images['front_right_camera']


        # vehicle state
        velocity = input_features["vehicle_velocity"]

        if isinstance(velocity, list) or isinstance(velocity, np.ndarray):
            velocity_x = velocity[0]
            velocity_y = velocity[1]
            velocity = np.sqrt(velocity_x**2 + velocity_y**2)

        acceleration = input_features["vehicle_acceleration"]
        if isinstance(acceleration, list) or isinstance(acceleration, np.ndarray):
            acceleration_x = acceleration[0]
            acceleration_y = acceleration[1]
            acceleration = np.sqrt(acceleration_x**2 + acceleration_y**2)

        instruction = input_features["driving_command"].lower()

        user_content = [
            {
                "type": "text",
                "text": (
                    "The autonomous vehicle is equipped with three cameras mounted at the front, left, and right, enabling a comprehensive perception of the surrounding environment."
                )
            },
            {
                "type": "text",
                "text": "The first video presents the front view of the vehicle, comprising four sequential frames sampled at 2 Hz."
            },
            {
                "type": "video",
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
                "video": [
                    f"file://{front_camera_1}",
                    f"file://{front_camera_2}",
                    f"file://{front_camera_3}",
                    f"file://{front_camera_4}",
                ]
            },
            {
                "type": "text",
                "text": "The second video presents the front-left view of the vehicle, comprising four sequential frames sampled at 2 Hz."
            },
            {
                "type": "video",
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
                "video": [
                    f"file://{front_left_camera_1}",
                    f"file://{front_left_camera_2}",
                    f"file://{front_left_camera_3}",
                    f"file://{front_left_camera_4}",
                ]
            },
            {
                "type": "text",
                "text": "The third video presents the front-right view of the vehicle, comprising four sequential frames sampled at 2 Hz."
            },
            {
                "type": "video",
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
                "video": [
                    f"file://{front_right_camera_1}",
                    f"file://{front_right_camera_2}",
                    f"file://{front_right_camera_3}",
                    f"file://{front_right_camera_4}",
                ]
            },
            {
                "type": "text",
                "text": (
                    f"The current velocity of the vehicle is {velocity:.3f} m/s, and the current acceleration is {acceleration:.3f} m/s². "
                    f"The driving instruction is: {instruction}. Based on this information, plan the action trajectory for the autonomous vehicle over the next five seconds."
                )
            },
        ]

        if self.use_cot:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text":
                            "You are an Advanced Driver Assistance and Full Self-Driving System. "
                            "You will receive visual observations from the ego vehicle’s cameras and dynamic information about the vehicle’s current state. "
                            "Your task is to predict the optimal driving action for the next five seconds.\n\n"
                            "First, carefully analyze the surrounding environment by considering traffic lights, the movements of other vehicles and pedestrians, lane markings, and any other relevant factors.\n\n"
                            "If necessary, use step-by-step reasoning (Chain-of-Thought) to arrive at the best driving action. Otherwise, you may directly predict the final driving action.\n\n"
                            "Structure your reasoning as follows:\n"
                            "1. **Scene Analysis**: Describe the traffic situation, including relevant environmental cues such as traffic lights, lane markings, and the behaviors of surrounding vehicles or pedestrians.\n"
                            "2. **Identification of Critical Objects**: Identify two to three critical road users or obstacles, specifying their relative positions to the ego vehicle.\n"
                            "3. **Prediction of Critical Object Behavior**: Predict the potential movements of the identified critical objects.\n"
                            "4. **Ego Vehicle Intent Reasoning**: Based on the observed environment and current vehicle state, reason about the desired intent of the ego vehicle.\n"
                            "5. **Final Action Decision**: Select one lateral action and one longitudinal action:\n"
                            "- **Lateral actions** (choose exactly one): [move forward, turn left, change lane to left, turn right, change lane to right]\n"
                            "- **Longitudinal actions** (choose exactly one): [stop, deceleration to zero, maintain constant speed, quick deceleration, deceleration, quick acceleration, acceleration]\n\n"
                            "Present the final action clearly after your reasoning steps."
                        }
                    ]
                },

                {
                    "role": "user",
                    "content": user_content
                },


            ]
        else:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text":
                            "You are an Advanced Driver Assistance and Full Self-Driving System. "
                            "You will be provided with video observations from the ego vehicle’s surrounding cameras, along with the vehicle’s current dynamic states. "
                            "Your task is to predict the most appropriate driving action for the next five seconds."
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": user_content
                },
            ]

        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise RuntimeError(
                "AutoVLA prompt construction requires qwen-vl-utils"
            ) from exc

        image_inputs, video_inputs = process_vision_info(messages)

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        return inputs

    def forward(self, inputs):
        inputs.pop('gt_trajectory')
        inputs.pop('gt_action')
        inputs.pop('has_cot')
        outputs = self.vlm(**inputs)

        return outputs


@contextmanager
def _official_environment(runtime_root: Path, config: Mapping[str, Any]):
    """Run official relative paths from an explicit, reversible directory."""

    working_directory = Path(config.get("ASSET_ROOT") or runtime_root)
    if not working_directory.is_absolute():
        working_directory = runtime_root / working_directory
    working_directory = working_directory.resolve()
    if not working_directory.is_dir():
        raise ModelConfigError(
            f"AutoVLA working directory does not exist: {working_directory}"
        )
    previous = Path.cwd()
    try:
        os.chdir(working_directory)
        yield working_directory
    finally:
        os.chdir(previous)


def _strip_checkpoint_prefixes(
    state_dict: Mapping[str, Any], prefixes: tuple[str, ...]
) -> dict[str, Any]:
    stripped: dict[str, Any] = {}
    for raw_name, value in state_dict.items():
        name = str(raw_name)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    changed = True
                    break
        stripped[name] = value
    return stripped


def _matching_state_keys(module: torch.nn.Module, state_dict: Mapping[str, Any]) -> int:
    expected = module.state_dict()
    return sum(
        1
        for name, value in state_dict.items()
        if (target := expected.get(str(name))) is not None
        and (not hasattr(value, "shape") or tuple(value.shape) == tuple(target.shape))
    )


class AutoVLAModel(BaseModel):
    """Framework contract around the preserved native AutoVLA modules."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_module: torch.nn.Module,
        inference_core: torch.nn.Module | None = None,
        official_config: Mapping[str, Any],
        distributed: DistributedContext | None = None,
        runtime_root: str | Path | None = None,
    ) -> None:
        super().__init__(config)
        self.stage = str(self.model_config.get("STAGE", "sft")).lower()
        if self.stage not in {"sft", "rft", "grpo"}:
            raise ModelConfigError("AutoVLA MODEL.STAGE must be sft or rft/grpo")
        if not isinstance(native_module, torch.nn.Module):
            raise TypeError("AutoVLAModel native_module must be torch.nn.Module")
        self.official_config = dict(official_config)
        self.runtime_root = Path(runtime_root or Path.cwd()).resolve()
        parameter = next(native_module.parameters(), None)
        default_device = parameter.device if parameter is not None else torch.device("cpu")
        self.distributed = distributed or DistributedContext(
            False, 0, 1, 0, default_device, None
        )
        self._native_module = native_module
        core = inference_core or getattr(native_module, "autovla", native_module)
        object.__setattr__(self, "_inference_core_reference", core)
        self.interval_seconds = float(self.model_config.get("INTERVAL_SECONDS", 0.5))
        self.coordinate_system = str(
            self.model_config.get(
                "COORDINATE_SYSTEM", "x_forward_y_left_z_up"
            )
        )
        self.checkpoint_report: dict[str, Any] | None = None
        self.sft_checkpoint_report: dict[str, Any] | None = None
        self._logged_metrics: dict[str, torch.Tensor] = {}
        self._sync_inference_device()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        device: torch.device,
        distributed: DistributedContext,
    ) -> "AutoVLAModel":
        del device
        normalized = normalized_config(config)
        native_config = model_config(normalized)
        stage = str(native_config.get("STAGE", "sft")).lower()
        if stage not in {"sft", "rft", "grpo"}:
            raise ModelConfigError("AutoVLA MODEL.STAGE must be sft or rft/grpo")
        runtime_root = Path.cwd().resolve()
        with _official_environment(runtime_root, native_config):
            official = compile_autovla_config(normalized)
            constructor = _native_lightning_class(
                "SFTAutoVLA" if stage == "sft" else "GRPOAutoVLA"
            )
            native = constructor(official)
        model = cls(
            normalized,
            native_module=native,
            inference_core=getattr(native, "autovla", native),
            official_config=official,
            distributed=distributed,
            runtime_root=runtime_root,
        )
        if stage in {"rft", "grpo"}:
            sft_checkpoint = official.get("model", {}).get("sft_model_path")
            if not sft_checkpoint:
                raise ModelConfigError(
                    "AutoVLA GRPO requires MODEL.CONFIG.MODEL.SFT_MODEL_PATH"
                )
            model.sft_checkpoint_report = model.load_official_checkpoint(
                sft_checkpoint,
                strict=False,
            )
            model.checkpoint_report = None
        checkpoint = native_config.get("CHECKPOINT")
        if checkpoint:
            checkpoint_path = Path(str(checkpoint)).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = (
                    Path(str(native_config["ASSET_ROOT"])).expanduser()
                    / checkpoint_path
                )
            model.checkpoint_report = model.load_official_checkpoint(
                checkpoint_path,
                strict=bool(native_config.get("CHECKPOINT_STRICT", False)),
            )
        if stage in {"rft", "grpo"}:
            model._apply_policy_lora()
            model._freeze_reference_model()
        return model

    @property
    def native_module(self) -> torch.nn.Module:
        return self._native_module

    @property
    def inference_core(self) -> torch.nn.Module:
        return object.__getattribute__(self, "_inference_core_reference")

    def _apply_policy_lora(self) -> None:
        lora = self.official_config.get("model", {}).get("lora", {})
        if not isinstance(lora, Mapping):
            raise ModelConfigError("AutoVLA model.lora must be a mapping")
        if not bool(lora.get("use", False)):
            return
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("AutoVLA GRPO LoRA requires peft") from exc
        task_type_name = str(lora.get("task_type", "CAUSAL_LM")).upper()
        task_type = getattr(TaskType, task_type_name, None)
        if task_type is None:
            try:
                task_type = TaskType[task_type_name]
            except (KeyError, TypeError) as exc:
                raise ModelConfigError(
                    f"Unsupported AutoVLA LoRA task type: {task_type_name}"
                ) from exc
        lora_config = LoraConfig(
            task_type=task_type,
            target_modules=lora.get(
                "target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]
            ),
            r=int(lora.get("r", 8)),
            lora_alpha=int(lora.get("alpha", 8)),
            lora_dropout=float(lora.get("dropout", 0.1)),
            bias=str(lora.get("bias", "none")),
        )
        self.native_module.autovla.vlm = get_peft_model(
            self.native_module.autovla.vlm,
            lora_config,
        )

    def _freeze_reference_model(self) -> None:
        reference = getattr(self.native_module, "reference_model", None)
        if reference is None:
            raise ModelConfigError("AutoVLA GRPO native module has no reference_model")
        reference.requires_grad_(False)
        reference.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stage in {"rft", "grpo"}:
            reference = getattr(self.native_module, "reference_model", None)
            if reference is not None:
                reference.eval()
        return self

    def official_environment(self):
        return _official_environment(self.runtime_root, self.model_config)

    def get_trainer_defaults(self) -> Mapping[str, Any]:
        training = self.official_config.get("training", {})
        return {
            "AMP": True,
            "AMP_DTYPE": "bfloat16",
            "MODEL_DTYPE": "bfloat16",
            "GRADIENT_ACCUMULATION_STEPS": int(
                training.get("accumulate_grad_batches", 1)
            ),
            "MAX_GRAD_NORM": 1.0,
            "GRADIENT_CLIP_ALGORITHM": "value",
        }

    def _sync_inference_device(self) -> None:
        core = self.inference_core
        value = next(core.parameters(), None)
        if value is None:
            value = next(core.buffers(), None)
        if value is not None and hasattr(core, "device"):
            core.device = value.device

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_inference_core_reference"):
            self._sync_inference_device()
        return result

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        return self.native_module.state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        loader = self.native_module.load_state_dict
        try:
            supports_assign = "assign" in inspect.signature(loader).parameters
        except (TypeError, ValueError):
            supports_assign = False
        if supports_assign:
            return loader(state_dict, strict=strict, assign=assign)
        if assign:
            raise TypeError(
                "This installed PyTorch/native module does not support load_state_dict(assign=True)"
            )
        return loader(state_dict, strict=strict)

    def _validate_process_group(self, group=None) -> None:
        context = self.distributed
        if context.world_size <= 0 or not 0 <= context.rank < context.world_size:
            raise RuntimeError(
                "AutoVLA distributed context has an invalid rank/world size"
            )
        initialized = dist.is_available() and dist.is_initialized()
        if not context.enabled:
            if context.world_size != 1:
                raise RuntimeError(
                    "AutoVLA distributed context rank/world size requires an enabled process group"
                )
            if initialized:
                actual_rank = dist.get_rank(group)
                actual_world_size = dist.get_world_size(group)
                if (actual_rank, actual_world_size) != (context.rank, context.world_size):
                    raise RuntimeError(
                        "AutoVLA process-group rank/world size disagrees with DistributedContext: "
                        f"group=({actual_rank},{actual_world_size}), "
                        f"context=({context.rank},{context.world_size})"
                    )
                if context.backend is not None:
                    actual_backend = str(dist.get_backend(group)).lower()
                    if actual_backend != str(context.backend).lower():
                        raise RuntimeError(
                            "AutoVLA process-group backend disagrees with DistributedContext: "
                            f"group={actual_backend}, context={context.backend}"
                        )
            return
        if not initialized:
            raise RuntimeError(
                "AutoVLA distributed context requires an initialized process group"
            )
        actual_rank = dist.get_rank(group)
        actual_world_size = dist.get_world_size(group)
        if (actual_rank, actual_world_size) != (context.rank, context.world_size):
            raise RuntimeError(
                "AutoVLA process-group rank/world size disagrees with DistributedContext: "
                f"group=({actual_rank},{actual_world_size}), "
                f"context=({context.rank},{context.world_size})"
            )
        if context.backend is not None:
            actual_backend = str(dist.get_backend(group)).lower()
            if actual_backend != str(context.backend).lower():
                raise RuntimeError(
                    "AutoVLA process-group backend disagrees with DistributedContext: "
                    f"group={actual_backend}, context={context.backend}"
                )

    def lightning_all_gather(self, value, group=None, sync_grads=False):
        del sync_grads
        if not isinstance(value, torch.Tensor):
            raise TypeError("AutoVLA Lightning all_gather bridge requires a tensor")
        self._validate_process_group(group)
        if self.distributed.world_size == 1:
            return value
        gathered = [torch.empty_like(value) for _ in range(self.distributed.world_size)]
        dist.all_gather(gathered, value, group=group)
        return torch.stack(gathered, dim=0)

    def lightning_log(
        self,
        name,
        value,
        *args,
        sync_dist=False,
        sync_dist_group=None,
        **kwargs,
    ) -> None:
        del args, kwargs
        if isinstance(value, torch.Tensor):
            metric = value.detach().clone()
        else:
            device = next(self.native_module.parameters(), torch.empty(0)).device
            metric = torch.as_tensor(value, device=device)
        if metric.numel() != 1:
            raise ValueError("AutoVLA Lightning log bridge accepts scalar values only")
        metric = metric.reshape(())
        if sync_dist:
            self._validate_process_group(sync_dist_group)
            if self.distributed.world_size > 1:
                if not metric.is_floating_point() and not metric.is_complex():
                    metric = metric.float()
                dist.all_reduce(metric, op=dist.ReduceOp.SUM, group=sync_dist_group)
                metric.div_(self.distributed.world_size)
        self._logged_metrics[str(name)] = metric.detach()

    @contextmanager
    def _lightning_services(self):
        native = self.native_module
        replacements = {
            "all_gather": self.lightning_all_gather,
            "log": self.lightning_log,
        }
        previous: dict[str, tuple[bool, Any]] = {}
        for name, replacement in replacements.items():
            previous[name] = (name in native.__dict__, native.__dict__.get(name))
            setattr(native, name, replacement)
        try:
            yield
        finally:
            for name, (was_present, value) in previous.items():
                if was_present:
                    setattr(native, name, value)
                else:
                    delattr(native, name)

    def forward(self, batch):
        if self.training:
            if self.stage in {"rft", "grpo"} and self.distributed.world_size < 2:
                raise ValueError(
                    "AutoVLA GRPO training requires at least two ranks because the "
                    "preserved native unbiased reward std is non-finite for one reward"
                )
            training_step = getattr(self.native_module, "training_step", None)
            if not callable(training_step):
                raise RuntimeError("AutoVLA native module has no training_step")
            self._validate_process_group()
            self._logged_metrics = {}
            with self._lightning_services():
                return training_step(batch)
        return [self.inference_core.predict(value) for value in batch["input_features"]]

    def get_loss(self, output: Any, batch: Any) -> LossResult:
        del batch
        metrics = dict(self._logged_metrics)
        if isinstance(output, Mapping):
            loss = output.get("loss")
            if loss is None:
                raise TypeError("AutoVLA native training output has no loss")
            for key, value in output.items():
                if key == "loss" or getattr(value, "ndim", 0) != 0:
                    continue
                metrics.setdefault(
                    str(key), value.detach() if hasattr(value, "detach") else value
                )
        else:
            loss = output
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("AutoVLA native training_step must return a scalar tensor loss")
        return LossResult(loss, metrics)

    def get_predictions(self, output, batch, canonical_batch=None):
        del batch, canonical_batch
        predictions = []
        for value in output:
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise TypeError("AutoVLA predict must return (trajectory, generated_text)")
            trajectory, text = value
            if hasattr(trajectory, "detach"):
                trajectory = trajectory.detach().cpu().numpy()
            trajectory = np.asarray(trajectory, dtype=np.float32)
            if trajectory.ndim != 2 or trajectory.shape[1] < 2:
                raise ValueError(
                    f"AutoVLA trajectory must have shape (T, >=2), got {trajectory.shape}"
                )
            predictions.append(
                {
                    "planning": {
                        "trajectory": trajectory,
                        "representation": "absolute",
                        "coordinate_system": self.coordinate_system,
                        "interval_seconds": self.interval_seconds,
                    },
                    "language": {"answer": str(text)},
                }
            )
        return predictions

    def load_official_checkpoint(
        self, value: str | Path, *, strict: bool
    ) -> dict[str, Any]:
        path = Path(value).expanduser()
        if not path.is_file():
            raise ModelConfigError(f"AutoVLA checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, Mapping)
            else checkpoint
        )
        if not isinstance(state_dict, Mapping):
            raise ModelConfigError(
                f"AutoVLA checkpoint must contain a state_dict mapping: {path}"
            )
        candidates = [
            ("native_model", self.native_module, dict(state_dict)),
            (
                "native_model",
                self.native_module,
                _strip_checkpoint_prefixes(state_dict, ("module.", "model.")),
            ),
            ("prediction_model", self.inference_core, dict(state_dict)),
            (
                "prediction_model",
                self.inference_core,
                _strip_checkpoint_prefixes(
                    state_dict, ("module.", "model.", "autovla.", "drivevla.")
                ),
            ),
        ]
        target_name, target, selected = max(
            candidates,
            key=lambda candidate: _matching_state_keys(candidate[1], candidate[2]),
        )
        matched = _matching_state_keys(target, selected)
        if matched == 0:
            raise ModelConfigError(
                f"AutoVLA checkpoint {path} has no parameters matching the official model"
            )
        result = target.load_state_dict(selected, strict=strict)
        report = {
            "path": str(path),
            "target": target_name,
            "matched": matched,
            "missing": len(result.missing_keys),
            "unexpected": len(result.unexpected_keys),
        }
        self.checkpoint_report = report
        return report


Model = AutoVLAModel


__all__ = [
    "AutoVLA",
    "AutoVLAModel",
    "GRPOAutoVLA",
    "Model",
    "SFTAutoVLA",
]
