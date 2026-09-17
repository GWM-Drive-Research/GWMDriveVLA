"""Opt-in real-Qwen random acceptance; never a pretrained-performance benchmark.

All assets are explicit local paths. Only this validation process imports the
archived reference. The separate input worker isolates LF's optional PEFT
filename imports from model/optimizer execution. Generated artifacts stay in
--output-dir, which must be new. See the acceptance record for the pinned runtime.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import nullcontext
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Optional

import torch


def require_assertions():
    """Never produce acceptance evidence with Python's assertion gates disabled."""
    if not __debug__:
        raise RuntimeError(
            "RSVLA acceptance requires Python assertions; remove -O/-OO and unset PYTHONOPTIMIZE"
        )


class ParityReport:
    """Strict recursive comparator; persist the failing gate before raising."""

    def __init__(self):
        self.results = {}

    def compare(self, gate, actual, expected):
        require_assertions()
        result = {
            "passed": False,
            "max_abs": 0.0,
            "tensors": 0,
            "dtypes": [],
            "rtol": 0.0,
            "atol": 0.0,
        }
        self.results[gate] = result

        def visit(left, right, path):
            if isinstance(right, torch.Tensor):
                assert isinstance(left, torch.Tensor), path
                assert left.shape == right.shape, f"{path}: shape"
                assert left.dtype == right.dtype, f"{path}: dtype"
                result["tensors"] += 1
                result["dtypes"] = sorted(set(result["dtypes"] + [str(left.dtype)]))
                assert bool(
                    torch.isfinite(left).all() & torch.isfinite(right).all()
                ), f"{path}: nonfinite"
                if left.numel():
                    error = float(
                        (left.detach().double().cpu() - right.detach().double().cpu()).abs().max()
                    )
                    result["max_abs"] = max(result["max_abs"], error)
                assert torch.equal(
                    left.cpu(), right.cpu()
                ), f"{path}: tensor differs ({result['max_abs']})"
            elif isinstance(right, dict):
                assert isinstance(left, dict) and left.keys() == right.keys(), f"{path}: keys"
                for key in right:
                    visit(left[key], right[key], f"{path}.{key}")
            elif isinstance(right, (list, tuple)):
                assert isinstance(left, type(right)) and len(left) == len(
                    right
                ), f"{path}: sequence"
                for index, (a, b) in enumerate(zip(left, right)):
                    visit(a, b, f"{path}[{index}]")
            else:
                if type(left) in (int, float) and type(right) in (int, float):
                    assert math.isfinite(left) and math.isfinite(right), f"{path}: nonfinite"
                    result["max_abs"] = max(result["max_abs"], abs(left - right))
                assert type(left) is type(right) and left == right, f"{path}: {left!r} != {right!r}"

        visit(actual, expected, gate)
        result["passed"] = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    return {
        str(path.relative_to(root)): digest(path)
        for path in sorted(Path(root).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_modules(root):
    native = root / "project/FlexDrive/flexdrive"
    for name, path in [
        ("FlexDrive", native.parent),
        ("FlexDrive.flexdrive", native),
        ("FlexDrive.flexdrive.seq_mv_model", native / "seq_mv_model"),
        ("FlexDrive.flexdrive.llamafactory_integration", native / "llamafactory_integration"),
    ]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    path = native / "tools/infer_seq_mv/infer_eval_action_expert.py"
    spec = importlib.util.spec_from_file_location("rsvla_original_inference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def generate_backbone(tokenizer_path, destination):
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(tokenizer_path, local_files_only=True)
    config = AutoConfig.from_pretrained(tokenizer_path, local_files_only=True)
    text = config.text_config
    for key, value in dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        vocab_size=len(processor.tokenizer),
        tie_word_embeddings=True,
    ).items():
        setattr(text, key, value)
    text.rope_parameters = dict(
        mrope_section=[2, 3, 3], partial_rotary_factor=1.0, rope_theta=10000.0, rope_type="default"
    )
    text.pad_token_id = processor.tokenizer.pad_token_id
    text.eos_token_id = processor.tokenizer.eos_token_id
    text.max_position_embeddings = 32768
    text.dtype = config.dtype = "float32"
    for key, value in dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=64,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
    ).items():
        setattr(config.vision_config, key, value)
    config.tie_word_embeddings = True
    torch.manual_seed(4)
    model = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
    model.save_pretrained(destination)
    processor.save_pretrained(destination)


def fixture(output):
    import numpy as np
    from PIL import Image

    paths = []
    for index in range(21):
        y, x = np.indices((43 + 13 * (index % 4), 67 + 11 * (index % 3)))
        pixels = np.stack(
            [
                (x * 13 + y * 17 + index * 11) % 256,
                (x * 5 + y * 31 + index * 19) % 256,
                (x * 41 + y * 3 + index * 7) % 256,
            ],
            axis=-1,
        ).astype(np.uint8)
        path = output / f"pattern-{index:02}.png"
        Image.fromarray(pixels).save(path)
        paths.append(str(path))
    return {
        "system": "You are a driving assistant.",
        "images": paths,
        "speed_mps": 2.0,
        "navi_info": {"goal_category": [2], "distance_remain": 15.0},
        "conversations": [
            {
                "from": "human",
                "value": "Observe "
                + "<image>" * 21
                + "\nHistorical Trajectory (last 0.2 seconds, timestep=0.10s): [(-0.40,0.00),(-0.20,0.00)]"
                + "\nCurrent ego state: speed is 2.00 m/s.\nPredict future actions.",
            },
            {"from": "gpt", "value": "MUST_NOT_ENTER_INPUT"},
        ],
    }


def model_config(args):
    config = {
        "MODEL": {
            "NAME": "rsvla",
            "ASSET_ROOT": str(args.output_dir),
            "BACKBONE_PATH": "tiny-qwen",
            "ACTION_SPACE_CONFIG": str(args.action_config),
            "CONFIG": {
                "QWEN": {
                    "freeze_qwen": False,
                    "init_kwargs": {
                        "dtype": "bfloat16" if args.bf16 else "float32",
                        "attn_implementation": "sdpa",
                    },
                },
                "MV": {"use_mv_cam_time_embedding": True, "mv_num_cameras": 7},
                "SCENE": {
                    "use_mv_scene_encoder": True,
                    "mv_num_scene_tokens": 8,
                    "mv_flex_depth": 1,
                    "mv_flex_num_heads": 4,
                },
                "QUERY_HEAD": {
                    "use_query_head": True,
                    "num_queries": 64,
                    "chunk_size": 64,
                    "decoder_num_layers": 1,
                    "decoder_num_heads": 4,
                    "decoder_ffn_dim": 128,
                    "mlp_hidden_dims": [32],
                    "predict_distribution": False,
                    "bf16": args.bf16,
                },
                "IMAGE": {"image_resolution": 1024, "image_min_pixels": 1024},
                "AUXILIARY": {"freeze_vision_tower": True},
            },
        }
    }
    if args.auxiliary:
        config["MODEL"]["CONFIG"]["QUERY_HEAD"].update(
            use_integrated_xy_loss=True,
            integrated_xy_loss_weight=0.2,
            use_centerline_attraction_loss=True,
            centerline_attraction_loss_weight=0.1,
            centerline_gate_m=0.75,
            if_parra_tl=True,
        )
        config["MODEL"]["CONFIG"]["LD_HEAD"] = {
            "use_ld_head": True,
            "decoder_num_heads": 4,
            "decoder_ffn_dim": 128,
        }
    return config


def canonical_sample(source):
    return {
        "meta": {
            "sample_id": "generated-0",
            "native_input": {
                "source_type": "prepared_jsonl",
                "system": source["system"],
                "conversations": source["conversations"][:1],
                "image_paths": source["images"],
                "camera_order": [f"CAM_{i}" for i in range(7)],
                "speed_mps": 2.0,
                "navi_info": source["navi_info"],
                "render_config": {"native_interval_seconds": 0.1, "horizon_n_future": 64},
            },
        },
        "sensors": {},
        "ego": {},
        "navigation": {},
        "features": {},
        "targets": {
            "planning": {
                "interval_seconds": 0.1,
                "trajectory": [[99.0, 99.0]] * 64,
                "source": {
                    "waypoints_unicycle": torch.linspace(-0.2, 0.2, 128).reshape(64, 2).tolist(),
                    "speed_mps": 2.0,
                    "trafficlight_valid_int": 1,
                    "trafficlight_colors_list": [1, 2, 3, 4],
                    "trafficlight_direction_weight_list": [1.0, 0.5, 1.0, 0.2],
                    "reward_context": {
                        "lanes_ego": [
                            {
                                "type": "centerline",
                                "points": [[float(x), 0.0] for x in torch.linspace(0.0, 15.0, 32)],
                            }
                        ]
                    },
                },
            }
        },
    }


def input_worker(args):
    """Run original LF template/plugin unchanged, apart from irrelevant PEFT names."""
    from PIL import Image
    from transformers import AutoProcessor

    original = source_modules(args.reference_root)
    lf = args.reference_root / "LLaMA-Factory/src/llamafactory"
    for name, path in [
        ("llamafactory", lf),
        ("llamafactory.data", lf / "data"),
        ("llamafactory.extras", lf / "extras"),
    ]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    for name in ("peft", "peft.utils"):
        module = types.ModuleType(name)
        module.__path__ = []
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = module
    sys.modules["peft.utils"].SAFETENSORS_WEIGHTS_NAME = "adapter_model.safetensors"
    sys.modules["peft.utils"].WEIGHTS_NAME = "adapter_model.bin"
    template = importlib.import_module("llamafactory.data.template").TEMPLATES["qwen_3_vl"]
    cli = args.reference_root / "project/FlexDrive/flexdrive/llamafactory_integration/cli.py"
    node = next(
        node
        for node in ast.parse(cli.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_patch_qwen3_plugin_skip_map_mm_inputs"
    )
    scope = {
        "os": os,
        "sys": sys,
        "Optional": Optional,
        "_SEQMV_LAST_MODEL_ARGS": types.SimpleNamespace(scene={"use_mv_scene_encoder": True}),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(cli), "exec"), scope)
    scope[node.name]()
    source = json.loads((args.output_dir / "source.json").read_text())
    processor = AutoProcessor.from_pretrained(args.output_dir / "tiny-qwen", local_files_only=True)
    processor.image_resolution = 1024
    processor.tokenizer.padding_side = "right"
    processor.image_processor.min_pixels = 1024
    processor.image_processor.max_pixels = 1024
    processor.image_processor.size = {"shortest_edge": 1024, "longest_edge": 1024}
    eval_batch = original.process_sample(
        source, processor, 1024, 8, 7, torch.device("cpu"), processor_min_pixels=1024
    )
    messages = [
        {"role": "user", "content": source["conversations"][0]["value"]},
        {"role": "assistant", "content": ""},
    ]
    messages = template.mm_plugin.process_messages(messages, source["images"], [], processor)
    prompt, response = template.encode_oneturn(
        processor.tokenizer, messages, system=source["system"]
    )
    ids = original._rewrite_scene_only(prompt + response, processor.image_token_id, 8)
    images = [Image.open(path).convert("RGB") for path in source["images"]]
    visual = template.mm_plugin.get_mm_inputs(images, [], [21], [0], [ids], processor)
    train = {
        "input_ids": torch.tensor([ids]),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        "pixel_values": visual["pixel_values"],
        "image_grid_thw": visual["image_grid_thw"],
    }
    torch.save({"train": train, "eval": eval_batch}, args.output_dir / "source-inputs.pt")


def reference_model(args, model):
    from transformers import AutoConfig

    wrapper = importlib.import_module(
        "FlexDrive.flexdrive.seq_mv_model.llamafactory_adapter"
    ).SeqMVModelWithQueryHeadForLLaMAFactory
    config = AutoConfig.from_pretrained(model.compiled.backbone_path, local_files_only=True)
    config._attn_implementation = "sdpa"
    extra = {}
    if args.auxiliary:
        extra.update(
            use_integrated_xy_loss=True,
            integrated_xy_loss_weight=0.2,
            use_centerline_attraction_loss=True,
            centerline_attraction_loss_weight=0.1,
            centerline_gate_m=0.75,
            alpamayo_config_json=str(args.action_config),
            if_parra_tl=True,
            ld_head={"use_ld_head": True, "decoder_num_heads": 4, "decoder_ffn_dim": 128},
        )
    torch.manual_seed(17)
    reference = wrapper(
        qwen_model_path=str(model.compiled.backbone_path),
        processor=model.processor,
        config=config,
        init_kwargs={
            "dtype": torch.bfloat16 if args.bf16 else torch.float32,
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        device=str(args.device),
        freeze_backbone=False,
        use_mv_cam_time_embedding=True,
        mv_num_cameras=7,
        use_mv_scene_encoder=True,
        mv_num_scene_tokens=8,
        mv_flex_depth=1,
        mv_flex_num_heads=4,
        use_query_head=True,
        num_queries=64,
        query_chunk_size=64,
        decoder_num_layers=1,
        decoder_num_heads=4,
        decoder_ffn_dim=128,
        mlp_hidden_dims=(32,),
        predict_distribution=False,
        head_bf16=args.bf16,
        head_fp16=False,
        **extra,
    ).to(args.device)
    for parameter in reference.parameters():
        parameter.data = parameter.data.float()
    reference.seqmv_model.qwen.model.visual.requires_grad_(False)
    return reference


def amp(args):
    return (
        torch.autocast(device_type=args.device.type, dtype=torch.bfloat16)
        if args.bf16
        else nullcontext()
    )


def group_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [
        [names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups
    ]


def scheduler_runtime_state(scheduler):
    # HF uses functools.partial (saved as {}); the shared loop uses a closure
    # (saved as None). Callable representation is not numerical schedule state.
    return {key: value for key, value in scheduler.state_dict().items() if key != "lr_lambdas"}


def optimizer_parity(args, report, model, reference, train_batch, native_args):
    from cwmdrivevla.models.rsvla.trainer import RSVLATrainer
    from transformers import Trainer, TrainingArguments
    from transformers.optimization import get_scheduler
    from transformers.training_args import OptimizerNames

    policy = "adamw_torch_fused" if args.fused else "adamw_torch"
    config = {
        "OPTIMIZATION": {
            "NAME": policy,
            "LR": 3e-5,
            "WEIGHT_DECAY": 0.0,
            "BETAS": [0.9, 0.999],
            "EPS": 1e-8,
            "WARMUP_RATIO": 0.03,
        },
        "TRAINER": {"MAX_STEPS": 6},
    }
    actual = types.SimpleNamespace(
        config=config, model=model, device=args.device, gradient_accumulation_steps=1
    )
    actual.optimizer = RSVLATrainer.build_optimizer(actual)
    scheduler = RSVLATrainer.build_scheduler(actual)
    source_args = types.SimpleNamespace(
        optim=OptimizerNames(policy),
        optim_args=None,
        learning_rate=3e-5,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
    )
    source = Trainer.__new__(Trainer)
    source.model, source.args = reference, source_args
    source.optimizer = source.optimizer_cls_and_kwargs = None
    expected = source.create_optimizer()
    expected_scheduler = get_scheduler(
        "cosine",
        expected,
        num_warmup_steps=TrainingArguments.get_warmup_steps(source_args, 6),
        num_training_steps=6,
    )
    report.compare(
        "optimizer_parameter_groups",
        group_names(model, actual.optimizer),
        group_names(reference, expected),
    )
    report.compare("optimizer_defaults", actual.optimizer.defaults, expected.defaults)
    initial = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    rates = []
    for step in range(3):
        actual.optimizer.zero_grad(set_to_none=True)
        expected.zero_grad(set_to_none=True)
        model.train()
        reference.train()
        with amp(args):
            torch.manual_seed(30 + step)
            left = model(train_batch)
            torch.manual_seed(30 + step)
            right = reference(**native_args)
        report.compare(f"update_{step}_loss", left["loss"], right["loss"])
        left["loss"].backward()
        right["loss"].backward()
        report.compare(
            f"update_{step}_gradients",
            {n: p.grad for n, p in model.named_parameters()},
            {n: p.grad for n, p in reference.named_parameters()},
        )
        report.compare(
            f"update_{step}_clip_norm",
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0),
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.0),
        )
        rates.append(actual.optimizer.param_groups[0]["lr"])
        actual.optimizer.step()
        expected.step()
        scheduler.step()
        expected_scheduler.step()
        report.compare(f"update_{step}_state", model.state_dict(), reference.state_dict())
        report.compare(
            f"update_{step}_optimizer", actual.optimizer.state_dict(), expected.state_dict()
        )
        report.compare(
            f"update_{step}_scheduler",
            scheduler_runtime_state(scheduler),
            scheduler_runtime_state(expected_scheduler),
        )
    changed = [
        name
        for name, parameter in model.named_parameters()
        if name in initial and not torch.equal(initial[name], parameter)
    ]
    assert changed and any(rate > 0 for rate in rates), "No nonzero optimizer update"
    full_trace = [rates[0], rates[1], rates[2], scheduler.get_last_lr()[0]]
    for step in range(3, 6):
        scheduler.step()
        expected_scheduler.step()
        report.compare(
            f"schedule_{step + 1}",
            scheduler_runtime_state(scheduler),
            scheduler_runtime_state(expected_scheduler),
        )
        full_trace.append(scheduler.get_last_lr()[0])
    assert full_trace[-1] == 0.0
    return {
        "policy": policy,
        "rates": rates,
        "full_scheduler_trace": full_trace,
        "scheduler_callable_metadata": {
            "integrated": "function/None",
            "source": "functools.partial/{}",
        },
        "updated_tensors": len(changed),
    }


def native_parity(args, report, config, sample):
    from cwmdrivevla.models.rsvla.rsvla import Model
    from cwmdrivevla.models.rsvla.processor import Processor

    torch.manual_seed(17)
    model = Model.from_config(config, device=args.device, distributed=None).to(args.device)
    processor = Processor.from_model(config, model)
    reference = reference_model(args, model)
    report.compare("initialization_before_copy", model.state_dict(), reference.state_dict())
    report.compare(
        "trainable_masks",
        {n: p.requires_grad for n, p in model.named_parameters()},
        {n: p.requires_grad for n, p in reference.named_parameters()},
    )
    reference.load_state_dict(model.state_dict(), strict=True)
    expected_inputs = torch.load(args.output_dir / "source-inputs.pt", weights_only=True)
    batches = {}
    for training in (True, False):
        key = "train" if training else "eval"
        batch = processor.prepare([sample], training=training)
        keys = (
            expected_inputs[key].keys()
            if training
            else (
                "input_ids",
                "attention_mask",
                "pixel_values",
                "image_grid_thw",
                "mv_camera_ids",
                "mv_timesteps",
            )
        )
        report.compare(
            f"input_{key}", {k: batch[k] for k in keys}, {k: expected_inputs[key][k] for k in keys}
        )
        batches[key] = {
            k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
    train_batch = batches["train"]
    native_args = {k: v for k, v in train_batch.items() if k != "decode_context"}
    model.train()
    reference.train()
    with amp(args):
        torch.manual_seed(23)
        left = model(train_batch)
        torch.manual_seed(23)
        right = reference(**native_args)
    report.compare("forward_outputs", left, right)
    report.compare(
        "loss_components",
        {k: v for k, v in left.items() if k.startswith("loss")},
        {k: v for k, v in right.items() if k.startswith("loss")},
    )
    left["loss"].backward()
    right["loss"].backward()
    report.compare(
        "gradients_and_none_masks",
        {n: p.grad for n, p in model.named_parameters()},
        {n: p.grad for n, p in reference.named_parameters()},
    )
    optimizer = optimizer_parity(args, report, model, reference, train_batch, native_args)
    model.eval()
    reference.eval()
    batch = batches["eval"]
    inference = {k: v for k, v in batch.items() if k != "decode_context"}
    with torch.no_grad(), amp(args):
        actual = model(batch)
        expected = reference.inference_action(**inference)
        if args.auxiliary:
            report.compare("public_tl_classes", actual["tl_logits"].argmax(-1), expected[1])
            expected = expected[0]
            source_full = reference.seqmv_model._predict_actions(
                **{
                    k: batch[k]
                    for k in (
                        "input_ids",
                        "attention_mask",
                        "pixel_values",
                        "image_grid_thw",
                        "mv_camera_ids",
                        "mv_timesteps",
                    )
                },
                geo_meta=None,
                navi_goal=batch.get("navi_goal"),
                navi_dist=batch.get("navi_dist"),
            )
            report.compare(
                "full_auxiliary_payload",
                {k: actual[k] for k in ("ld", "tl_logits")},
                {k: source_full[k] for k in ("ld", "tl_logits")},
            )
    report.compare("inference_actions", actual["mean"], expected)
    from cwmdrivevla.models.rsvla.decoding import history_to_tensors

    sys.path.insert(0, str(args.reference_root / "alpamayo_utils"))
    try:
        action_class = importlib.import_module(
            "alpamayo_r1.action_space.unicycle_accel_curvature"
        ).UnicycleAccelCurvatureActionSpace
    finally:
        sys.path.pop(0)
    action_config = dict(json.loads(args.action_config.read_text())["action_space_cfg"])
    action_config.pop("_target_")
    source_space = action_class(**action_config)
    context = batch["decode_context"][0]
    xyz, rotation = history_to_tensors(context["human_text"], device=args.device)
    source_xy = sys.modules["rsvla_original_inference"]._actions_to_xy(
        expected,
        xyz,
        rotation,
        source_space,
        {"v": torch.tensor([context["speed_mps"]], device=args.device, dtype=torch.float32)},
    )
    report.compare(
        "decoded_xy",
        model.get_predictions(actual, batch)[0]["planning"]["trajectory"],
        source_xy[0],
    )
    return optimizer


def metric_parity(reference_root, report):
    """Independent original function AST, including global and unequal buckets."""
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples

    path = (
        reference_root
        / "project/FlexDrive/flexdrive/tools/infer_seq_mv/infer_eval_action_expert.py"
    )
    wanted = {
        "compute_l2_per_step",
        "compute_min_ade",
        "compute_min_ade_at_horizon",
        "_summarize_metrics",
    }
    definitions = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    original = {"torch": torch}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), original)
    generator = torch.Generator().manual_seed(77)
    names = (
        "l2_1s",
        "l2_2s",
        "l2_3s",
        "l2_all",
        "l2_avg123",
        "minade",
        "minade_3s",
        "minade_6p4s",
        "action_mse",
    )
    for mode in ("random", "linear", "constant"):
        samples = []
        for index in range(3):
            prediction = torch.randn(3, 64, 2, generator=generator)
            target = torch.randn(64, 2, generator=generator)
            if mode != "random":
                target.zero_()
                prediction.zero_()
                prediction[:, :, 0] = (
                    torch.arange(1.0, 65.0) if mode == "linear" else float(index * 3)
                )
            samples.append(
                {
                    "prediction": prediction[0],
                    "candidates": prediction,
                    "ground_truth": target,
                    "prediction_actions": torch.randn(64, 2, generator=generator),
                    "ground_truth_actions": torch.randn(64, 2, generator=generator),
                    "bucket": "small" if index == 0 else "large",
                }
            )
        actual = summarize_native_samples(samples, interval=0.1)
        for bucket in ("overall", "small", "large"):
            selected = (
                samples
                if bucket == "overall"
                else [sample for sample in samples if sample["bucket"] == bucket]
            )
            l2 = torch.zeros(64)
            minade = h3 = h64 = action_mse = 0.0
            for sample in selected:
                l2 += original["compute_l2_per_step"](sample["prediction"], sample["ground_truth"])
                minade += original["compute_min_ade"](sample["candidates"], sample["ground_truth"])
                h3 += original["compute_min_ade_at_horizon"](
                    sample["candidates"], sample["ground_truth"], horizon_steps=30
                )
                h64 += original["compute_min_ade_at_horizon"](
                    sample["candidates"], sample["ground_truth"], horizon_steps=64
                )
                action_mse += float(
                    torch.nn.functional.mse_loss(
                        sample["prediction_actions"], sample["ground_truth_actions"]
                    )
                )
            count = len(selected)
            expected = original["_summarize_metrics"](
                l2,
                count,
                minade,
                h3,
                count,
                h64,
                count,
                action_mse,
                [0.1 * (index + 1) for index in range(64)],
            )
            measured = actual["overall"] if bucket == "overall" else actual["buckets"][bucket]
            report.compare(
                f"metrics_{mode}_{bucket}",
                {k: measured[k] for k in names},
                {k: expected[k] for k in names},
            )
            assert measured["candidate_count_mean"] == 3.0


def main(argv=None):
    require_assertions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--action-config", type=Path)
    parser.add_argument("--real-assets", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--auxiliary", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--input-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.real_assets:
        raise ValueError(
            "Requested real-asset acceptance is unavailable: no trained RSVLA checkpoint, matched statistics or private data; random substitution is forbidden"
        )
    args.output_dir = args.output_dir.resolve()
    args.reference_root = args.reference_root.resolve()
    if args.input_worker:
        input_worker(args)
        return 0
    for name in ("tokenizer_path", "action_config", "reference_root"):
        path = getattr(args, name)
        if path is None or not path.exists():
            raise ValueError(
                f"Explicit local --{name.replace('_', '-')} is required and must exist"
            )
        setattr(args, name, path.resolve())
    args.device = torch.device(args.device)
    if args.bf16 and args.device.type != "cuda":
        raise ValueError("BF16 acceptance requires the pinned CUDA runtime")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["VISION_SHAPE_LOG"] = str(args.output_dir / "source-vision.log")
    report = ParityReport()
    evidence = {
        "mode": "random_native_not_pretrained",
        "seeds": {"backbone": 4, "initialization": 17, "forward": 23, "updates": [30, 31, 32]},
        "device": str(args.device),
        "bf16": args.bf16,
        "auxiliary": args.auxiliary,
        "runtime": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "numpy", "Pillow", "einops", "scipy")
        },
        "tokenizer_sha256": inventory(args.tokenizer_path),
        "action_config_sha256": digest(args.action_config),
        "source_sha256": inventory(
            args.reference_root / "project/FlexDrive/flexdrive/seq_mv_model"
        ),
        "gates": report.results,
        "passed": False,
    }
    try:
        generate_backbone(args.tokenizer_path, args.output_dir / "tiny-qwen")
        source = fixture(args.output_dir)
        write_json(args.output_dir / "source.json", source)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--reference-root",
            str(args.reference_root),
            "--output-dir",
            str(args.output_dir),
            "--input-worker",
        ]
        with (args.output_dir / "input-worker.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        source_modules(args.reference_root)
        config = model_config(args)
        write_json(args.output_dir / "model-config.json", config)
        evidence["optimizer"] = native_parity(args, report, config, canonical_sample(source))
        metric_parity(args.reference_root, report)
        evidence["reference_imports_sha256"] = {
            str(Path(module.__file__).resolve().relative_to(args.reference_root)): digest(
                module.__file__
            )
            for module in list(sys.modules.values())
            if getattr(module, "__file__", None)
            and Path(module.__file__).resolve().is_relative_to(args.reference_root)
            and Path(module.__file__).is_file()
        }
        evidence["validation_tool_sha256"] = digest(__file__)
        evidence["generated_backbone_sha256"] = inventory(args.output_dir / "tiny-qwen")
        evidence["passed"] = True
    except Exception as error:
        evidence["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(args.output_dir / "parity.json", evidence)
    print(json.dumps({"passed": True, "report": str(args.output_dir / "parity.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
