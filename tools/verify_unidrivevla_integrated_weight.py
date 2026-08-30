"""Capture an ordered UniDriveVLA framework prefix before native output adaption.

This is a heavy executable, intentionally separate from
``tools.unidrivevla_strict_parity``.  Run it only in the dedicated framework
environment with official assets available; it writes all evidence below the
user-selected output directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tools.unidrivevla_strict_parity import (
    build_artifact,
    build_dtype_manifest,
    capture_plain,
    extract_camera_order,
    extract_identity,
    extract_img_bbox,
    iter_scene_prefix,
    run_native_forward_with_capture,
    validate_ordered_identities,
    write_artifact_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--scene-token", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if args.batch_size != 1:
        raise ValueError("strict parity requires --batch-size exactly 1")


def _backend_flags(trainer: Any) -> dict[str, Any]:
    execution_dtype = getattr(trainer, "model_dtype", None)
    if execution_dtype is None:
        execution_dtype = next(trainer.model.native_model.parameters()).dtype
    return {
        "device_type": trainer.device.type,
        "cuda_available": torch.cuda.is_available(),
        "autocast_enabled": bool(getattr(trainer, "_amp_enabled")),
        "autocast_dtype": str(trainer.amp_dtype) if trainer._amp_enabled else None,
        "model_execution_dtype": str(execution_dtype),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "cuda_matmul_allow_tf32": bool(
            getattr(torch.backends.cuda.matmul, "allow_tf32", False)
        ),
    }


def _forward_with_trainer_semantics(trainer: Any, native_batch: dict[str, Any]) -> Any:
    """Mirror the trainer's inference autocast context; never disable it here."""

    with torch.no_grad(), torch.autocast(
        device_type=trainer.device.type,
        dtype=trainer.amp_dtype,
        enabled=trainer._amp_enabled,
    ):
        return trainer.model(native_batch)


def _configured_batch_size(config: Any) -> int:
    loader = config.get("DATALOADER", {})
    if not isinstance(loader, dict) or "BATCH_SIZE" not in loader:
        raise ValueError("strict parity requires DATALOADER.BATCH_SIZE to be explicitly 1")
    batch_size = int(loader["BATCH_SIZE"])
    if batch_size != 1:
        raise ValueError("strict parity requires configured DATALOADER.BATCH_SIZE exactly 1")
    return batch_size


def _canonical_identity(canonical_batch: dict[str, Any], _index: int) -> dict[str, Any]:
    meta = canonical_batch.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("canonical batch requires meta for strict scene selection")

    def scalar(name: str) -> Any:
        value = meta.get(name)
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("strict parity requires actual DataLoader batch size exactly 1")
            value = value[0]
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f"canonical meta.{name} must contain one scalar value")
            return value.detach().cpu().item()
        if isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"canonical meta.{name} must contain one scalar value")
            return value.item()
        return value

    timestamp = scalar("timestamp")
    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("canonical meta.timestamp must be numeric") from exc
    if abs(timestamp) > 1e4:
        timestamp /= 1e6

    return {
        "sample_token": scalar("sample_id"),
        "scene_token": scalar("scene_id"),
        "timestamp": timestamp,
    }


def _validate_native_batch_size(native_batch: dict[str, Any]) -> int:
    image = native_batch.get("img")
    while isinstance(image, (list, tuple)) and len(image) == 1:
        image = image[0]
    shape = getattr(image, "shape", ())
    if not shape:
        raise ValueError("strict parity requires native img with a batch dimension")
    batch_size = int(shape[0])
    if batch_size != 1:
        raise ValueError(
            "strict parity requires native img batch size exactly 1; "
            f"received {batch_size}"
        )
    return batch_size


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)

    # Heavy imports stay after argument validation so malformed CLI use remains clear.
    from cwmdrivevla.datasets import build_dataloader
    from cwmdrivevla.engine.batch import infer_batch_size, move_to_device
    from cwmdrivevla.models import build_trainer
    from cwmdrivevla.utils.config import load_configs

    config = load_configs(args.config)
    _configured_batch_size(config)
    loader = build_dataloader(config, training=False)
    trainer = build_trainer(config, eval_loader=loader)
    trainer.model.eval()
    samples: list[dict[str, Any]] = []
    for selected_index, (_loader_index, canonical_batch, selected_identity) in enumerate(
        iter_scene_prefix(
            loader,
            scene_token=args.scene_token,
            sample_count=args.samples,
            identity_for=_canonical_identity,
        )
    ):
        canonical_batch_size = infer_batch_size(canonical_batch)
        if canonical_batch_size != 1:
            raise ValueError(
                "strict parity requires canonical DataLoader batch size exactly 1; "
                f"received {canonical_batch_size}"
            )
        native_batch = trainer.prepare_batch(canonical_batch, training=False)
        native_batch = move_to_device(native_batch, trainer.native_device)
        _validate_native_batch_size(native_batch)
        identity = extract_identity(native_batch)
        if identity != selected_identity:
            raise ValueError(
                "framework canonical identity differs from native adapter identity: "
                f"{selected_identity!r} != {identity!r}"
            )
        inputs, seed, native_result = run_native_forward_with_capture(
            native_batch,
            base_seed=args.seed,
            index=selected_index,
            forward=lambda: _forward_with_trainer_semantics(trainer, native_batch),
        )
        samples.append(
            {
                "identity": identity,
                "seed": seed,
                "camera_order": extract_camera_order(native_batch),
                "inputs": inputs,
                "outputs": {"img_bbox": capture_plain(extract_img_bbox(native_result), path="outputs.img_bbox")},
            }
        )
    artifact = build_artifact(
        runner_kind="integrated",
        provenance={
            "config_paths": [str(path.resolve()) for path in args.config],
            "model_type": type(trainer.model).__qualname__,
            "native_model_type": type(trainer.model.native_model).__qualname__,
        },
        seed_policy={"base_seed": args.seed, "per_sample": "base_seed + sample_index", "resets": ["python", "numpy", "torch_cpu", "torch_cuda_all"]},
        backend_flags=_backend_flags(trainer),
        dtype_manifest=build_dtype_manifest(trainer.model.native_model),
        samples=samples,
    )
    tensor_path, json_path = write_artifact_bundle(args.output, artifact)
    print(f"wrote {tensor_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
