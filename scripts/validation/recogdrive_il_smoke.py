"""Verify two real IL updates and, separately, checkpoint state restoration.

Run on the GPU server with trusted NAVSIM logs and pinned VLM assets. This
does not claim official prediction parity, training convergence or RNG resume.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def state_digest(value):
    """Hash complete tensor state, independent of device and mapping insertion order."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            visit(("tensor", str(tensor.dtype), tuple(tensor.shape)))
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(item, Mapping):
            digest.update(b"mapping[")
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key)
                visit(item[key])
            digest.update(b"]")
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode() + b"[")
            for child in item:
                visit(child)
            digest.update(b"]")
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update((type(item).__name__ + ":" + json.dumps(item, allow_nan=False)).encode())
            digest.update(b";")
        else:
            raise TypeError(f"Unsupported checkpoint state value: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


def gradient_summary(parameters):
    present = nonzero = elements = 0
    maximum = 0.0
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        present += 1
        elements += grad.numel()
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite planner gradient before optimizer update")
        value = float(grad.detach().abs().max()) if grad.numel() else 0.0
        maximum = max(maximum, value)
        nonzero += int(value > 0)
    if not nonzero:
        raise ValueError("No nonzero planner gradients before optimizer update")
    return {
        "tensors": present,
        "nonzero_tensors": nonzero,
        "elements": elements,
        "max_abs": maximum,
    }


def planner_parameter_report(planner):
    constants = []
    for name, parameter in planner.named_parameters():
        if torch.isfinite(parameter).all():
            continue
        # The upstream fixed DDIM eta uses atanh(1)=+inf, then tanh to recover 1.
        if (
            name != "eta.eta_logit"
            or parameter.requires_grad
            or tuple(parameter.shape) != (1,)
            or not torch.isposinf(parameter).all()
            or planner.config.sampling_method != "ddim"
        ):
            raise FloatingPointError(f"Unexpected nonfinite planner parameter: {name}")
        eta = planner.eta(torch.zeros(1, 8, 3, device=parameter.device))
        if tuple(eta.shape) != (1, 1) or not torch.equal(eta, torch.ones_like(eta)):
            raise FloatingPointError("Frozen DDIM eta must evaluate to finite 1")
        constants.append(
            {"name": name, "value": "+inf", "effective_eta": 1.0, "sha256": state_digest(parameter)}
        )
    return {"allowed_frozen_constants": constants}


def snapshot(trainer):
    return {
        "model": state_digest(trainer.model.state_dict()),
        "planner": state_digest(trainer.model.action_head.state_dict()),
        "vlm": state_digest(trainer.model.backbone.state_dict()),
        "optimizers": state_digest([opt.state_dict() for opt in trainer.optimizers]),
        "schedulers": state_digest([scheduler.state_dict() for scheduler in trainer.schedulers]),
        "scaler": state_digest(trainer.scaler.state_dict()),
        "global_step": trainer.global_step,
        "learning_rates": [
            [group["lr"] for group in opt.param_groups] for opt in trainer.optimizers
        ],
    }


def validate_recipe(config, official):
    if config["MODEL"]["NAME"] != "ReCogDrive" or config["MODEL"].get("CHECKPOINT"):
        raise ValueError("This bounded check initializes a ReCogDrive planner from scratch")
    if config["MODEL"]["CONFIG"].get("USE_CACHED_VLM"):
        raise ValueError("This check requires online VLM features")
    if config["DATA"]["SPLIT"] != "train":
        raise ValueError("IL check must use training data")
    source = config["DATA"]["SOURCE"]
    tokens = source.get("TOKENS", [])
    if not 1 <= len(tokens) <= 2 or len(set(tokens)) != len(tokens):
        raise ValueError("Specify one or two unique training tokens")
    if not set(tokens) <= set(official["tokens"]):
        raise ValueError("Selected tokens are not in the official navtrain filter")
    if not source.get("LOG_NAMES") or not set(source["LOG_NAMES"]) <= set(official["log_names"]):
        raise ValueError("Selected logs are not in the official navtrain filter")
    for key, official_key in (
        ("HISTORY_FRAMES", "num_history_frames"),
        ("FUTURE_FRAMES", "num_future_frames"),
        ("FRAME_INTERVAL", "frame_interval"),
        ("HAS_ROUTE", "has_route"),
    ):
        if source.get(key) != official[official_key]:
            raise ValueError(f"SOURCE.{key} must match official navtrain eligibility")
    if config.get("RUN", {}).get("SEED") is None:
        raise ValueError("Specify RUN.SEED for this check")
    loader = config["DATALOADER"]
    if loader.get("BATCH_SIZE") != 1 or loader.get("NUM_WORKERS") != 0 or loader.get("SHUFFLE"):
        raise ValueError("Bounded check requires batch 1, workers 0 and shuffle false")
    if config["TRAINER"].get("AMP") or config["TRAINER"].get("GRADIENT_ACCUMULATION_STEPS") != 1:
        raise ValueError("Bounded check requires AMP false and accumulation 1")


def main(argv=None):
    from cwmdrivevla.engine.manifest import (
        build_run_manifest,
        complete_run_manifest,
        path_metadata,
        sha256_file,
        write_run_manifest,
    )
    from cwmdrivevla.utils.config import load_configs
    from cwmdrivevla.utils.randomness import seed_runtime
    from scripts.parity.prepare_recogdrive_parity import (
        PINNED_WEIGHTS,
        checked_asset,
        require_exact_tokens,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, required=True)
    parser.add_argument("--official-filter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--resume-report", type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"scope": "bounded_real_il", "exact_rng_resume": False, "stage": "configuration"}
    manifest = {"status": "running", "validation": report}
    start = time.monotonic()
    hooks = []
    try:
        config = load_configs(args.config)
        if args.official_filter.name != "navtrain.yaml":
            raise ValueError("Supply the pinned official navtrain.yaml, not a test split")
        official = yaml.safe_load(args.official_filter.read_text())
        validate_recipe(config, official)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one allocated CUDA device for this real model check")
        repro = seed_runtime(config)
        manifest = build_run_manifest(config, config_paths=args.config, reproducibility=repro)
        manifest["validation"] = report
        report["official_filter"] = path_metadata(
            args.official_filter, hash_file=True, required=True
        )
        vlm_root = Path(config["MODEL"]["ASSET_ROOT"]) / config["MODEL"]["VLM_PATH"]
        report["vlm_weight"] = checked_asset(
            vlm_root / "model.safetensors", PINNED_WEIGHTS["ReCogDrive-VLM-2B/model.safetensors"]
        )
        report["stage"] = "input_preflight"
        write_run_manifest(args.output_dir, manifest)
        from cwmdrivevla.datasets import build_dataloader, canonical_collate
        from cwmdrivevla.models import build_trainer
        from cwmdrivevla.models.recogdrive.processor import ReCogDriveProcessor

        loader = build_dataloader(config, training=True)
        require_exact_tokens(config["DATA"]["SOURCE"]["TOKENS"], list(loader.dataset.sample_ids))
        processor = ReCogDriveProcessor(config)
        report["input_probes"] = []
        for index, token in enumerate(loader.dataset.sample_ids):
            native = processor.prepare(canonical_collate([loader.dataset[index]]), training=True)
            if not torch.isfinite(native["pixel_values"]).all():
                raise ValueError(f"Nonfinite pixels for {token}")
            report["input_probes"].append(
                {
                    "token": token,
                    "native_input_sha256": state_digest(native),
                    "pixels_shape": list(native["pixel_values"].shape),
                    "target_shape": list(native["trajectory"].shape),
                }
            )
        report["stage"] = "build_model"
        write_run_manifest(args.output_dir, manifest)
        trainer = build_trainer(config, train_loader=loader, device="cuda:0")
        if len(trainer.optimizers) != 1:
            raise ValueError("Expected the native single AdamW optimizer")
        if any(parameter.requires_grad for parameter in trainer.model.backbone.parameters()):
            raise ValueError("VLM must be frozen")
        if args.resume_report:
            previous = json.loads(args.resume_report.read_text())
            if (
                previous["status"] != "completed"
                or previous["validation"]["scope"] != report["scope"]
            ):
                raise ValueError("Resume requires a completed report from this validator")
            checkpoint = previous["outputs"]["checkpoint"]
            if sha256_file(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError("Resume checkpoint no longer matches the saved report")
            trainer.load_checkpoint(checkpoint["path"], strict=True)
            restored = snapshot(trainer)
            if restored != previous["validation"]["after_training"]:
                raise ValueError(
                    "Restored model/optimizer/scheduler/scaler/step differs from saved state"
                )
            report["restored_state_matches"] = True
            report["resume_report"] = path_metadata(
                args.resume_report, hash_file=True, required=True
            )
            report["resume_checkpoint"] = checkpoint
        report["planner_initial_parameter_check"] = planner_parameter_report(
            trainer.model.action_head
        )
        report["before_training"] = snapshot(trainer)
        report["updates"] = []

        def observe_update(optimizer, _args, _kwargs):
            if any(p.grad is not None for p in trainer.model.backbone.parameters()):
                raise ValueError("Frozen VLM accumulated gradients")
            values = gradient_summary(trainer.model.action_head.parameters())
            values.update(
                step=trainer.global_step + 1, lr=[g["lr"] for g in optimizer.param_groups]
            )
            report["updates"].append(values)
            print(json.dumps(values), flush=True)

        hooks.append(trainer.optimizer.register_step_pre_hook(observe_update))
        report["stage"] = "train"
        write_run_manifest(args.output_dir, manifest)
        torch.cuda.reset_peak_memory_stats()
        summary = trainer.train(max_steps=trainer.global_step + args.steps)
        report["after_training"] = snapshot(trainer)
        before, after = report["before_training"], report["after_training"]
        if before["vlm"] != after["vlm"]:
            raise ValueError("Frozen VLM state changed")
        if before["planner"] == after["planner"]:
            raise ValueError("Planner state did not change")
        if (
            len(report["updates"]) != args.steps
            or after["global_step"] != before["global_step"] + args.steps
        ):
            raise ValueError("Unexpected number of optimizer updates")
        report["planner_final_parameter_check"] = planner_parameter_report(
            trainer.model.action_head
        )
        if report["planner_initial_parameter_check"] != report["planner_final_parameter_check"]:
            raise ValueError("Frozen DDIM constant changed during training")
        report["mean_loss"] = summary.mean_loss
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["stage"] = "save_checkpoint"
        write_run_manifest(args.output_dir, manifest)
        checkpoint_path = trainer.save_checkpoint(args.output_dir / "checkpoint.pt")
        report["stage"] = "complete"
        manifest = complete_run_manifest(
            manifest,
            outputs={"checkpoint": path_metadata(checkpoint_path, hash_file=True, required=True)},
        )
    except Exception as exc:
        manifest = complete_run_manifest(
            manifest, status="failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        report["elapsed_seconds"] = time.monotonic() - start
        manifest["validation"] = report
        write_run_manifest(args.output_dir, manifest)
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
