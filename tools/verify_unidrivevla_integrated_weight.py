"""Capture an ordered UniDriveVLA framework prefix before native output adaption.

This is a heavy executable, intentionally separate from
``tools.unidrivevla_strict_parity``.  Run it only in the dedicated framework
environment with official assets available; it writes all evidence below the
user-selected output directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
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
    checkpoint_load_evidence_from_report,
    extract_camera_order,
    extract_identity,
    extract_img_bbox,
    file_identity,
    iter_scene_prefix,
    reset_rng_for_construction,
    run_native_forward_with_capture,
    runtime_execution_evidence,
    source_tree_summary,
    tree_identity,
    validate_ordered_identities,
    write_artifact_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--scene-token", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.samples < 2:
        raise ValueError("strict temporal parity requires --samples at least 2")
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
        "matmul_precision": str(torch.get_float32_matmul_precision()),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def _forward_with_trainer_semantics(trainer: Any, native_batch: dict[str, Any]) -> Any:
    """Mirror the trainer's inference autocast context; never disable it here."""

    with torch.no_grad(), torch.autocast(
        device_type=trainer.device.type,
        dtype=trainer.amp_dtype,
        enabled=trainer._amp_enabled,
    ):
        execution_dtype = getattr(trainer, "model_dtype", None)
        if execution_dtype is None:
            execution_dtype = next(trainer.model.native_model.parameters()).dtype
        execution = runtime_execution_evidence(
            device=trainer.device, model_execution_dtype=str(execution_dtype)
        )
        return trainer.model(native_batch), execution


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


def _raw_reader(dataset: Any) -> Any:
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    reader = getattr(dataset, "reader", None)
    records = getattr(reader, "records", None)
    if not isinstance(records, (list, tuple)):
        raise ValueError("strict temporal parity requires a dataset reader with raw records")
    return reader


def _normalized_timestamp(value: Any) -> float:
    try:
        timestamp = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("raw dataset timestamp must be numeric") from exc
    if abs(timestamp) > 1e4:
        timestamp /= 1e6
    return timestamp


def _temporal_records(reader: Any) -> Mapping[str, Mapping[str, Any]]:
    """Load the VAD token cache once; native infos do not carry prev/next."""

    context_path = getattr(reader, "context_path", None)
    if not context_path:
        return {}
    from cwmdrivevla.datasets.io import load_object, load_records

    payload = load_object(context_path)
    if isinstance(payload, Mapping) and "infos" not in payload and "records" not in payload:
        return {
            str(token): value for token, value in payload.items()
            if isinstance(value, Mapping)
        }
    return {
        str(record.get("token", record.get("sample_token", ""))): record
        for record in load_records(context_path)
        if isinstance(record, Mapping)
    }


def _raw_identity_for_canonical(
    canonical_batch: dict[str, Any], _index: int, *, reader: Any,
    temporal_records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Supplement lossy canonical metadata with raw reader temporal links."""

    canonical = _canonical_identity(canonical_batch, _index)
    sample_id = str(canonical["sample_token"])
    records = getattr(reader, "records")
    raw = next(
        (
            record for record in records
            if str(record.get("token", record.get("sample_token", ""))) == sample_id
        ),
        None,
    )
    if not isinstance(raw, Mapping):
        raise ValueError(f"raw dataset record is missing for canonical sample {sample_id!r}")
    raw_scene = raw.get("scene_token", raw.get("scene_id"))
    raw_timestamp = _normalized_timestamp(raw.get("timestamp"))
    if str(raw_scene) != str(canonical["scene_token"]) or not np.isclose(raw_timestamp, canonical["timestamp"]):
        raise ValueError("canonical identity differs from raw dataset record")
    temporal = temporal_records.get(sample_id, raw)
    return {
        **canonical,
        "prev_token": temporal.get("prev", temporal.get("prev_idx", "")),
        "next_token": temporal.get("next", temporal.get("next_idx", "")),
    }


def _value(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)


def _assets_from_runtime_plan(config: Any, plan: Any) -> dict[str, Any]:
    """Use the same resolved runtime plan as construction for asset identities."""

    source = _value(config, "SOURCE")
    if not isinstance(source, Mapping):
        raise ValueError("strict parity requires SOURCE paths for native and VAD infos")
    native_infos = _value(source, "ANN_FILE")
    vad_infos = _value(source, "CONTEXT_CACHE")
    decoder = _value(_value(_value(plan.official_config, "model"), "planning_head"), "unified_decoder_cfg")
    det_bank = _value(decoder, "det_instance_bank")
    map_bank = _value(decoder, "map_instance_bank")
    anchors = {
        "detection": _value(det_bank, "anchor"),
        "map": _value(map_bank, "anchor"),
        "motion": _value(decoder, "motion_anchor"),
    }
    if plan.checkpoint is None:
        raise ValueError("strict parity requires a released Stage-3 checkpoint")
    occvae = next(
        (path for path in plan.required_assets if path.suffix in {".pt", ".pth"}), None
    )
    if occvae is None:
        raise ValueError("runtime plan has no resolved OccVAE asset")
    return {
        "stage3_checkpoint": file_identity(plan.checkpoint),
        "occvae": file_identity(occvae),
        "native_infos": file_identity(native_infos),
        "vad_infos": file_identity(vad_infos),
        "anchors": {name: file_identity(path) for name, path in anchors.items()},
        "stage1_vlm": tree_identity(plan.vlm_directory),
        "qwen_overlay": tree_identity(plan.overlay_path),
        "native_config": file_identity(plan.config_path),
        "native_source_tree": tree_identity(plan.project_root / "projects" / "mmdet3d_plugin"),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)

    # Heavy imports stay after argument validation so malformed CLI use remains clear.
    from cwmdrivevla.datasets import build_dataloader
    from cwmdrivevla.engine.batch import infer_batch_size, move_to_device
    from cwmdrivevla.models import build_trainer
    from cwmdrivevla.models.unidrivevla import official_runtime
    from cwmdrivevla.utils.config import load_configs

    config = load_configs(args.config)
    _configured_batch_size(config)
    loader = build_dataloader(config, training=False)
    reset_rng_for_construction(args.seed)
    trainer = build_trainer(config, eval_loader=loader)
    trainer.model.eval()
    runtime_plan = official_runtime.preflight_runtime(config, distributed=trainer.distributed)
    assets = _assets_from_runtime_plan(config, runtime_plan)
    checkpoint_report = getattr(
        trainer.model.native_model, "_cwmdrivevla_checkpoint_load_report", None
    )
    if checkpoint_report is None:
        raise ValueError("native model did not retain first-load checkpoint evidence")
    reader = _raw_reader(loader.dataset)
    temporal_records = _temporal_records(reader)
    samples: list[dict[str, Any]] = []
    for selected_index, (_loader_index, canonical_batch, selected_identity) in enumerate(
        iter_scene_prefix(
            loader,
            scene_token=args.scene_token,
            sample_count=args.samples,
            identity_for=lambda canonical, index: _raw_identity_for_canonical(
                canonical, index, reader=reader, temporal_records=temporal_records
            ),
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
        identity = extract_identity(native_batch, temporal_identity=selected_identity)
        if identity != selected_identity:
            raise ValueError(
                "framework canonical identity differs from native adapter identity: "
                f"{selected_identity!r} != {identity!r}"
            )
        inputs, seed, forward_result = run_native_forward_with_capture(
            native_batch,
            base_seed=args.seed,
            index=selected_index,
            forward=lambda: _forward_with_trainer_semantics(trainer, native_batch),
        )
        native_result, execution = forward_result
        samples.append(
            {
                "identity": identity,
                "seed": seed,
                "camera_order": extract_camera_order(native_batch),
                "temporal_state": "reset" if selected_index == 0 else "carry",
                "execution": execution,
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
            "assets": assets,
            "source": source_tree_summary(runtime_plan.project_root / "projects" / "mmdet3d_plugin"),
        },
        seed_policy={"base_seed": args.seed, "per_sample": "base_seed + sample_index", "resets": ["python", "numpy", "torch_cpu", "torch_cuda_all"], "event_order": ["before_model_construction", "before_sample_forward"]},
        backend_flags=_backend_flags(trainer),
        dtype_manifest=build_dtype_manifest(trainer.model.native_model),
        checkpoint_load=checkpoint_load_evidence_from_report(
            checkpoint_report, source=assets["stage3_checkpoint"]
        ),
        temporal_policy={"initial_state": "fresh_model_before_first_forward", "first_frame": "reset", "subsequent_frames": "carry", "interval_seconds": 0.5},
        samples=samples,
    )
    tensor_path, json_path = write_artifact_bundle(args.output, artifact)
    print(f"wrote {tensor_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
