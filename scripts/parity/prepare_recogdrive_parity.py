#!/usr/bin/env python3
"""Freeze official NAVSIM tokens and audit ReCogDrive inputs on CPU, not predictions.

NAVSIM logs are trusted pickle assets. Run only on the licensed server dataset.
This utility does not import the upstream Agent, load weights, or claim parity.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_REVISION = "6b8d8f5e01346c71094651c81dcaf66405dbc04e"
FILTER_PATH = Path(
    "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
)
PINNED_WEIGHTS = {
    "ReCogDrive_Diffusion_Planner_2B_IL.ckpt": (
        412357272,
        "4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443",
    ),
    "ReCogDrive-VLM-2B/model.safetensors": (
        4178048344,
        "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c",
    ),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_tokens(tokens, count, seed):
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("Official filter must contain a nonempty tokens list")
    if any(not isinstance(token, str) or not token.strip() for token in tokens):
        raise ValueError("Official tokens must be nonempty strings")
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate official tokens")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(tokens):
        raise ValueError("Count must be positive and no larger than the official token set")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Selection seed must be an integer in [0, 2**32)")
    return sorted(
        tokens,
        key=lambda token: (hashlib.sha256(f"{seed}:{token}".encode()).hexdigest(), token),
    )[:count]


def require_exact_tokens(expected, actual):
    if len(set(actual)) != len(actual):
        raise ValueError("Loader returned duplicate tokens")
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"Token coverage mismatch: missing={missing}, extra={extra}")


def checked_asset(path, expected=None):
    path = Path(path)
    size = path.stat().st_size
    if expected is not None and size != expected[0]:
        raise ValueError(f"Asset size mismatch: {path}")
    digest = sha256_file(path)
    if expected is not None and digest != expected[1]:
        raise ValueError(f"Asset SHA256 mismatch: {path}")
    return {"path": str(path.resolve()), "bytes": size, "sha256": digest}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit_selected_assets(frames_by_token, tokens, official, log_root, sensor_root):
    rows, logs, errors = {}, {}, []
    for token in tokens:
        frame = frames_by_token[token][official["num_history_frames"] - 1]
        if str(frame["token"]) != token:
            raise ValueError(f"Anchor token mismatch: {token}")
        log_name = frame["log_name"]
        if log_name not in official["log_names"]:
            raise ValueError(f"Unexpected official log: {log_name}")
        if log_name not in logs:
            logs[log_name] = checked_asset(log_root / f"{log_name}.pkl")
        image_path = sensor_root / frame["cams"]["CAM_F0"]["data_path"]
        row = {"token": token, "log_name": log_name, "image_path": str(image_path)}
        try:
            row["image"] = checked_asset(image_path)
        except OSError as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(row)
        rows[token] = row
    return {"samples": rows, "logs": logs, "errors": errors}


def audit_inputs(args, official, tokens, manifest):
    import torch
    from navsim.common import dataloader as upstream_loader
    from navsim.common.dataclasses import SensorConfig
    from cwmdrivevla.datasets import build_dataset
    from cwmdrivevla.datasets.collate import canonical_collate
    from cwmdrivevla.models.recogdrive.processor import ReCogDriveProcessor
    from cwmdrivevla.utils.config import load_config

    imported = Path(upstream_loader.__file__).resolve()
    if not imported.is_relative_to(args.source_root.resolve()):
        raise ValueError(f"Unexpected NAVSIM import: {imported}")
    torch.set_num_threads(4)
    config = load_config(ROOT / "cfgs/recogdrive/navsim_inference.yaml")
    sensors = SensorConfig.build_no_sensors()
    sensors.cam_f0 = [official["num_history_frames"] - 1]
    source = config["DATA"]["SOURCE"]
    source.update(
        LOG_PATH=str(args.log_root),
        SENSOR_ROOT=str(args.sensor_root),
        LOG_NAMES=official["log_names"],
        TOKENS=tokens,
        HISTORY_FRAMES=official["num_history_frames"],
        FUTURE_FRAMES=official["num_future_frames"],
        FRAME_INTERVAL=official["frame_interval"],
        HAS_ROUTE=official["has_route"],
        MAX_SCENES=None,
        SENSOR_CONFIG=sensors,
    )
    manifest["sensor_scope"] = "latest cam_f0 only; history/status retained; no targets"
    manifest["stage"] = "construct_dataset"
    dataset = build_dataset(config)
    require_exact_tokens(tokens, list(dataset.sample_ids))
    positions = {token: index for index, token in enumerate(dataset.sample_ids)}
    frames_by_token = dataset.reader.loader.scene_frames_dicts
    manifest["stage"] = "audit_selected_assets"
    assets = audit_selected_assets(
        frames_by_token, tokens, official, args.log_root, args.sensor_root
    )
    write_json(args.output_dir / "selected_assets.json", assets)
    manifest["selected_assets"] = checked_asset(args.output_dir / "selected_assets.json")
    manifest["asset_error_count"] = len(assets["errors"])
    manifest["log_count"] = len(assets["logs"])
    if assets["errors"]:
        raise ValueError(
            f"{len(assets['errors'])}/{len(tokens)} selected images unavailable; "
            "see selected_assets.json; tokens were not replaced"
        )
    processor = ReCogDriveProcessor(config)
    manifest["stage"] = "prepare_inputs"
    with (args.output_dir / "inputs.jsonl").open("x", encoding="utf-8") as stream:
        for ordinal, token in enumerate(tokens):
            manifest["current_token"] = token
            frames = frames_by_token[token]
            frame = frames[official["num_history_frames"] - 1]
            log_name = frame["log_name"]
            image = assets["samples"][token]["image"]
            sample = dataset[positions[token]]
            native = processor.prepare(canonical_collate([sample]), training=False)
            if "trajectory" in native:
                raise ValueError("Evaluation input contains a target trajectory")
            pixels = native["pixel_values"]
            if not torch.isfinite(pixels).all():
                raise ValueError(f"Nonfinite pixels: {token}")
            question = native["questions"][0]
            row = {
                "ordinal": ordinal,
                "token": token,
                "log_name": log_name,
                "timestamp": int(frame["timestamp"]),
                "history_tokens": [str(item["token"]) for item in frames[:4]],
                "image": image,
                "prompt": question,
                "prompt_sha256": hashlib.sha256(question.encode()).hexdigest(),
                "pixels_shape": list(pixels.shape),
                "pixels_dtype": str(pixels.dtype),
                "pixels_sha256": hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest(),
                "history": native["history_trajectory"].tolist(),
                "command": native["high_command_one_hot"].tolist(),
                "status": native["status_feature"].tolist(),
                "coordinate_system": sample["meta"]["coordinate_system"],
                "status_result": "input_prepared",
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            manifest["prepared_count"] = ordinal + 1
            print(f"input_prepared {ordinal + 1}/{len(tokens)} {token}", flush=True)
    manifest["inputs"] = checked_asset(args.output_dir / "inputs.jsonl")
    manifest.pop("current_token", None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "log-root", "sensor-root", "asset-root", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--selection-seed", type=int, default=0)
    args = parser.parse_args(argv)
    for name in ("source_root", "log_root", "sensor_root", "asset_root", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "recogdrive-parity-preflight/v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "stage": "select_tokens",
        "prepared_count": 0,
        "prediction_parity_run": False,
        "model_inference_run": False,
        "selection_seed": args.selection_seed,
        "selection_policy": "sort all official tokens by SHA256(seed:token), then take count",
        "source_revision_declared": SOURCE_REVISION,
        "source_revision_note": "archive provenance from integration; hashes recorded, not a Git checkout proof",
        "paths": {
            name: str(getattr(args, name))
            for name in ("source_root", "log_root", "sensor_root", "asset_root")
        },
    }
    try:
        import yaml

        filter_file = args.source_root / FILTER_PATH
        official = yaml.safe_load(filter_file.read_text())
        if not isinstance(official, dict) or not official.get("log_names"):
            raise ValueError("Official scene filter must contain log_names")
        if official.get("num_history_frames") != 4:
            raise ValueError("ReCogDrive requires the official four-frame history")
        tokens = select_tokens(official.get("tokens"), args.count, args.selection_seed)
        manifest["requested_count"] = len(tokens)
        manifest["official_token_count"] = len(official["tokens"])
        manifest["filter"] = checked_asset(filter_file)
        manifest["filter_parameters"] = {
            key: official[key]
            for key in ("num_history_frames", "num_future_frames", "frame_interval", "has_route")
        }
        write_json(args.output_dir / "tokens.json", tokens)
        manifest["tokens"] = checked_asset(args.output_dir / "tokens.json")
        manifest["code_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        manifest["code_status"] = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).splitlines()
        manifest["script_sha256"] = sha256_file(__file__)
        manifest["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "Pillow", "torchvision", "PyYAML")
        }
        manifest["stage"] = "hash_assets"
        manifest["weights"] = {
            name: checked_asset(args.asset_root / name, expected)
            for name, expected in PINNED_WEIGHTS.items()
        }
        vlm_root = args.asset_root / "ReCogDrive-VLM-2B"
        manifest["vlm_support_files"] = {
            str(path.relative_to(vlm_root)): checked_asset(path)
            for path in sorted(vlm_root.iterdir())
            if path.is_file() and path.suffix in {".json", ".py", ".txt", ".model"}
        }
        manifest["upstream_python"] = {
            str(path.relative_to(args.source_root)): sha256_file(path)
            for path in sorted((args.source_root / "navsim/agents/recogdrive").rglob("*.py"))
        }
        write_json(args.output_dir / "manifest.json", manifest)
        audit_inputs(args, official, tokens, manifest)
        manifest.update(status="completed", stage="input_preflight_complete")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(manifest["error"], file=sys.stderr, flush=True)
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output_dir / "manifest.json", manifest)
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
