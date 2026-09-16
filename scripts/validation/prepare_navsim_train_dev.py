"""Prepare a recording-disjoint NAVSIM research split, not an official benchmark.

Uses the pinned upstream scene filter on trusted server pickle logs, one log at
a time. Checks latest-front file metadata only; no image decode or model run.
"""

import argparse
from collections import Counter
from contextlib import redirect_stderr
import hashlib
import inspect
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.parity.prepare_recogdrive_parity import checked_asset, write_json  # noqa: E402

FILTER_HASHES = {
    "navtrain": "c37fea567a0cfdbc29076cca893d4f5dd32db59baec18ae214527206d6b64e6f",
    "navtest": "61284edf5003c0291f843ce9817c822ba306609a62d54544223adae3fc7fc9cd",
}


def recording_id(log):
    match = re.fullmatch(r"(\d{4}(?:\.\d{2}){5}_veh-\d+)_(\d+)_(\d+)", log)
    if not match or int(match[2]) >= int(match[3]):
        raise ValueError(f"Unrecognized NAVSIM recording/segment name: {log}")
    return match[1]


def unique_strings(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a nonempty list")
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {name}")
    return set(values)


def validate_filters(train, test):
    for field in ("tokens", "log_names"):
        a = unique_strings(train[field], f"navtrain {field}")
        b = unique_strings(test[field], f"navtest {field}")
        if a & b:
            raise ValueError(f"Official train/test {field} overlap: {sorted(a & b)[:8]}")
    train_groups = {recording_id(log) for log in train["log_names"]}
    test_groups = {recording_id(log) for log in test["log_names"]}
    if train_groups & test_groups:
        raise ValueError("Official train/test recording overlap")


def partition_logs(logs, dev_fraction, seed):
    unique_strings(logs, "training log names")
    if (
        isinstance(dev_fraction, bool)
        or not math.isfinite(dev_fraction)
        or not 0 < dev_fraction < 1
    ):
        raise ValueError("dev_fraction must be finite and strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    groups = {recording_id(log) for log in logs}
    if len(groups) < 2:
        raise ValueError("At least two independent recordings are needed")
    ranked = sorted(
        groups, key=lambda group: (hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), group)
    )
    count = max(1, min(len(groups) - 1, round(len(groups) * dev_fraction)))
    dev = set(ranked[:count])
    return {log: "dev" if recording_id(log) in dev else "train" for log in sorted(logs)}


def validate_coverage(rows, expected, assignment):
    actual = [row["token"] for row in rows]
    if len(actual) != len(set(actual)):
        raise ValueError("Duplicate selected tokens in source logs")
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ValueError(f"Token coverage mismatch: missing={len(missing)}, extra={len(extra)}")
    for row in rows:
        if row["fold"] != assignment[row["log_name"]]:
            raise ValueError("Token assigned to wrong recording fold")
    if {row["fold"] for row in rows} != {"train", "dev"}:
        raise ValueError("Both folds must contain eligible tokens")


def front_asset(root, relative, log):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or path.parts[:2] != (log, "CAM_F0"):
        raise ValueError(f"Unexpected front-camera path: {relative}")
    full = Path(root) / path
    try:
        info = full.stat()
        if not full.is_file() or info.st_size == 0:
            raise ValueError("Not a nonempty regular image file")
        return {"path": str(full), "bytes": info.st_size, "status": "present_not_decoded"}
    except (OSError, ValueError) as exc:
        return {"path": str(full), "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def source_overlay(fold, logs, tokens, log_root, sensor_root, fields):
    if fold not in {"train", "dev"}:
        raise ValueError("Research fold must be train or dev, never navtest")
    loader = {"MAX_SAMPLES": None}
    if fold == "dev":
        loader["SHUFFLE"] = False
    return {
        "DATA": {
            "NAME": "navsim",
            "SPLIT": fold,
            "SOURCE": {
                "TYPE": "scene_log",
                "LOG_PATH": str(log_root),
                "SENSOR_ROOT": str(sensor_root),
                "LOG_NAMES": logs,
                "TOKENS": tokens,
                "HISTORY_FRAMES": fields["num_history_frames"],
                "FUTURE_FRAMES": fields["num_future_frames"],
                "FRAME_INTERVAL": fields["frame_interval"],
                "HAS_ROUTE": fields["has_route"],
                "MAX_SCENES": None,
            },
        },
        "DATALOADER": loader,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "source-tree", "log-root", "sensor-root", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from cwmdrivevla.engine.manifest import (
        build_run_manifest,
        complete_run_manifest,
        write_run_manifest,
    )
    from scripts.parity.audit_recogdrive_reference import audit_source

    config = {
        "scope": "candidate_navtrain_recording_split",
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    manifest = build_run_manifest(config)
    report = {
        "stage": "source_audit",
        "training_ready": False,
        "split_validated": False,
        "image_scope": "latest CAM_F0 stat only; no decode/hash, other cameras, lidar or maps",
    }
    manifest["validation"] = report
    write_run_manifest(args.output_dir, manifest)
    try:
        report["source_tree"] = checked_asset(args.source_tree)
        source = audit_source(args.source_root, json.loads(args.source_tree.read_text()))
        report["source_checked_count"] = source["checked_count"]
        filters = {}
        filter_root = (
            args.source_root / "navsim/planning/script/config/common/train_test_split/scene_filter"
        )
        for name, digest in FILTER_HASHES.items():
            path = filter_root / f"{name}.yaml"
            metadata = checked_asset(path)
            if metadata["sha256"] != digest:
                raise ValueError(f"Wrong pinned {name} filter")
            report[name] = metadata
            filters[name] = yaml.safe_load(path.read_text())
        train, test = filters["navtrain"], filters["navtest"]
        validate_filters(train, test)
        assignment = partition_logs(train["log_names"], args.dev_fraction, args.seed)
        # Freeze assignment before reading source availability or model results.
        write_json(args.output_dir / "log_assignment.json", assignment)
        report["assignment"] = checked_asset(args.output_dir / "log_assignment.json")
        sys.path.insert(0, str(args.source_root.resolve()))
        from navsim.common.dataloader import filter_scenes
        from navsim.common.dataclasses import SceneFilter

        if (
            Path(inspect.getfile(filter_scenes)).resolve()
            != args.source_root.resolve() / "navsim/common/dataloader.py"
        ):
            raise ValueError("Unexpected upstream scene-filter import")
        expected = set(train["tokens"])
        fields = {
            name: train[name]
            for name in ("num_history_frames", "num_future_frames", "frame_interval", "has_route")
        }
        rows, errors = [], []
        report.update(stage="stream_logs", processed_logs=0, selected_tokens=0)
        with (
            (args.output_dir / "log_assets.jsonl").open("x") as log_stream,
            (args.output_dir / "loader.log").open("x") as loader_log,
        ):
            for ordinal, log in enumerate(assignment, start=1):
                metadata = checked_asset(args.log_root / f"{log}.pkl")
                log_stream.write(json.dumps({"log_name": log, **metadata}) + "\n")
                log_stream.flush()
                scene_filter = SceneFilter(
                    **fields, max_scenes=None, log_names=[log], tokens=expected
                )
                with redirect_stderr(loader_log):
                    scenes = filter_scenes(args.log_root, scene_filter)
                for token, frames in scenes.items():
                    anchor = frames[train["num_history_frames"] - 1]
                    if anchor["token"] != token or any(
                        frame["log_name"] != log for frame in frames
                    ):
                        raise ValueError(f"Scene/log identity mismatch: {token}")
                    image = front_asset(
                        args.sensor_root, anchor["cams"]["CAM_F0"]["data_path"], log
                    )
                    row = {
                        "token": token,
                        "log_name": log,
                        "recording": recording_id(log),
                        "fold": assignment[log],
                        "front_image": image,
                    }
                    rows.append(row)
                    if image["status"] == "unavailable":
                        errors.append(row)
                del scenes
                report.update(
                    processed_logs=ordinal, selected_tokens=len(rows), asset_error_count=len(errors)
                )
                if ordinal % 50 == 0 or ordinal == len(assignment):
                    print(
                        json.dumps(
                            {
                                k: report[k]
                                for k in ("processed_logs", "selected_tokens", "asset_error_count")
                            }
                        ),
                        flush=True,
                    )
                    write_run_manifest(args.output_dir, manifest)
        rows.sort(key=lambda row: row["token"])
        write_json(args.output_dir / "selected_assets.json", rows)
        write_json(args.output_dir / "missing_assets.json", errors)
        validate_coverage(rows, expected, assignment)
        report["split_validated"] = True
        report["folds"] = {}
        for fold in ("train", "dev"):
            tokens = [row["token"] for row in rows if row["fold"] == fold]
            logs = [log for log, label in assignment.items() if label == fold]
            report["folds"][fold] = {
                "tokens": len(tokens),
                "logs": len(logs),
                "recordings": len({recording_id(log) for log in logs}),
                "missing_front_images": sum(row["fold"] == fold for row in errors),
            }
            (args.output_dir / f"{fold}_tokens.txt").write_text("\n".join(tokens) + "\n")
            overlay = source_overlay(fold, logs, tokens, args.log_root, args.sensor_root, fields)
            (args.output_dir / f"{fold}_source.yaml").write_text(
                yaml.safe_dump(overlay, sort_keys=False)
            )
        report["error_types"] = dict(
            Counter(row["front_image"]["error"].split(":", 1)[0] for row in errors)
        )
        report["stage"] = "assets_incomplete" if errors else "metadata_audit_complete"
        outputs = {
            path.name: checked_asset(path)
            for path in sorted(args.output_dir.iterdir())
            if path.is_file() and path.name != "run_manifest.json"
        }
        manifest = complete_run_manifest(
            manifest,
            status="failed" if errors else "completed",
            outputs=outputs,
            **(
                {
                    "error": {
                        "type": "MissingAssets",
                        "message": f"{len(errors)} selected front images unavailable; no tokens removed",
                    }
                }
                if errors
                else {}
            ),
        )
    except Exception as exc:
        manifest = complete_run_manifest(
            manifest, status="failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        manifest["validation"] = report
        write_run_manifest(args.output_dir, manifest)
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
