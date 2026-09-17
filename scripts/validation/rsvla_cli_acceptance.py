"""Generated PD/Thoru public CLI and stochastic cross-epoch replay acceptance.

Requires a real tiny local backbone produced by rsvla_native_parity.py. No source
archive imports, checkpoint fabrication, subprocess monkeypatches or hidden downloads.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.validation.rsvla_native_parity import (
    ParityReport,
    digest,
    fixture,
    model_config,
    require_assertions,
    write_json,
)


CAMERAS = [
    "camera_fm_wide",
    "camera_fm_narrow",
    "camera_lf_pinhole",
    "camera_lb_pinhole",
    "camera_rf_pinhole",
    "camera_rb_pinhole",
    "camera_bm_fisheye",
]


def jsonl(path, values):
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def prepare_case(output, dataset, backbone, action_config, *, bf16=False):
    output.mkdir(parents=True, exist_ok=True)
    source = fixture(output)
    records = []
    base_us = 1700000000123456
    frames = output / "clip-index.jsonl.gz"
    with gzip.open(frames, "wt", encoding="utf-8") as stream:
        for index in range(3):
            stream.write(
                json.dumps(
                    {
                        "label_ts": base_us + index * 500000,
                        "ego_x": index * 0.5,
                        "ego_y": 0.0,
                        "ego_theta": 0.03 * index,
                        "speed_mps": 1.0 + index * 0.2,
                        "steering_angle": 0.01,
                        "images": dict(zip(CAMERAS, source["images"][index * 7 : (index + 1) * 7])),
                    }
                )
                + "\n"
            )
    for index in range(3):
        record = deepcopy(source)
        record.update(
            id=f"{dataset}-generated-{index}",
            bucket="small" if index == 0 else "large",
            waypoints=[[99.0, 99.0]] * 64,
            waypoints_unicycle=[[0.03 * index, 0.01 * (step % 3)] for step in range(64)],
            speed_mps=2.0 + index * 0.25,
            reward_context={
                "lanes_ego": [
                    {"type": "centerline", "points": [[float(x), 0.0] for x in range(32)]}
                ]
            },
        )
        record["conversations"][0]["value"] = (
            f"Distinct context {index}. " + record["conversations"][0]["value"]
        )
        if dataset == "thoru":
            record.update(
                anchor_ts=base_us + 1000000, clip_id="generated-clip", frames_index=str(frames)
            )
            for key in ("system", "conversations", "images"):
                record.pop(key)
        records.append(record)
    data_path = output / "generated__P03_data.jsonl"
    jsonl(data_path, records)
    config = model_config(
        SimpleNamespace(
            output_dir=backbone.parent, action_config=action_config, bf16=bf16, auxiliary=False
        )
    )
    config["MODEL"]["BACKBONE_PATH"] = str(backbone)
    config["MODEL"]["CONFIG"]["SCENE"].update(mv_flex_dropout=0.2, mv_flex_attn_dropout=0.1)
    config["MODEL"]["CONFIG"]["QUERY_HEAD"].update(
        use_temporal_weighting=True,
        temporal_weight_near_sec=3.0 if dataset == "pd" else 5.0,
        temporal_weight_near_scale=2.0,
        temporal_weight_far_scale=0.5,
    )
    if dataset == "thoru":
        config["MODEL"]["CONFIG"]["QUERY_HEAD"].update(
            use_integrated_xy_loss=True,
            integrated_xy_loss_weight=0.2,
            use_centerline_attraction_loss=True,
            centerline_attraction_loss_weight=0.1,
            centerline_gate_m=0.75,
        )
    config.update(
        RUN={"MODE": "train", "SEED": 42},
        DATA={
            "NAME": dataset,
            "SPLIT": "train",
            "SOURCE": {
                "TYPE": "prepared_jsonl" if dataset == "pd" else "anchor_jsonl",
                "PATH": str(data_path),
                "SENSOR_ROOT": str(output),
                "CAMERAS": CAMERAS,
                "HISTORY_FRAMES": 3,
                "HISTORY_INTERVAL_SECONDS": 0.5,
                "TEXT_HISTORY_FRAMES": 0,
                "TEXT_HISTORY_INTERVAL_SECONDS": 0.1,
                "NATIVE_INTERVAL_SECONDS": 0.1,
                "HORIZON_N_FUTURE": 64,
                "PROMPT": {
                    "query_head_slim": True,
                    "use_ego_state": True,
                    "ego_state_angle_source": "heading",
                    "ego_state_drop_prob": 0.25,
                },
                "MIX_STRATEGY": "concat",
                "SHUFFLE_BUFFER_SIZE": 3,
            },
            "INPUTS": ["images", "ego_status", "ego_history", "navigation_command"],
            "TASKS": {"PLANNING": {"FUTURE_STEPS": 64, "INTERVAL_SECONDS": 0.1}},
            "TRANSFORMS": {"TRAIN": [], "EVAL": []},
        },
        DATALOADER={
            "BATCH_SIZE": 1,
            "NUM_WORKERS": 0,
            "SHUFFLE": True,
            "TRAIN_SAMPLER": "rsvla_source",
            "DROP_LAST": False,
            "PIN_MEMORY": False,
        },
        OPTIMIZATION={
            "NAME": "adamw_torch" if dataset == "pd" else "adamw_torch_fused",
            "LR": 3e-5,
            "WEIGHT_DECAY": 0.0,
            "BETAS": [0.9, 0.999],
            "EPS": 1e-8,
            "WARMUP_RATIO": 0.03,
            "LR_SCHEDULER_TYPE": "cosine",
        },
        TRAINER={
            "MAX_STEPS": 7,
            "MAX_GRAD_NORM": 5.0,
            "GRADIENT_ACCUMULATION_STEPS": 1,
            "EXACT_REPLAY": True,
            "REPLAY_DATA_ID": digest(data_path),
            "MOVE_MODEL_TO_DEVICE": True,
            "AMP": bf16,
            "AMP_DTYPE": "bfloat16",
        },
    )
    (output / "train.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    evaluation = deepcopy(config)
    evaluation["RUN"]["MODE"] = "eval"
    evaluation["DATA"]["SPLIT"] = "validation"
    evaluation["DATALOADER"]["SHUFFLE"] = False
    evaluation["DATALOADER"].pop("TRAIN_SAMPLER")
    (output / "eval.yaml").write_text(yaml.safe_dump(evaluation), encoding="utf-8")
    protocol = {
        "DATA": {"NAME": dataset, "SPLIT": "validation", "GROUND_TRUTH_SOURCE": "dataset"},
        "EVALUATION": {
            "TASKS": [
                {
                    "NAME": "planning",
                    "PROTOCOLS": [
                        {"NAME": "rsvla", "VERSION": "1", "ACTION_SPACE_CONFIG": str(action_config)}
                    ],
                }
            ]
        },
    }
    (output / "protocol.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    return config


def execute(command, log_path, commands, *, expected_error=None):
    require_assertions()
    environment = os.environ.copy()
    environment.pop("VISION_SHAPE_LOG", None)
    commands.append(command)
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
    if expected_error is None:
        assert process.returncode == 0, f"Public command failed; see {log_path}"
    else:
        assert process.returncode != 0, f"Invalid prediction unexpectedly accepted: {log_path}"
        messages = (expected_error,) if isinstance(expected_error, str) else expected_error
        log = log_path.read_text(encoding="utf-8")
        assert any(message in log for message in messages), f"Wrong rejection: {log_path}"


def run_case(root, output, report, commands):
    train = [
        sys.executable,
        str(root / "tools/train.py"),
        "--config",
        str(output / "train.yaml"),
        "--checkpoint-every-steps",
        "4",
    ]
    execute(train + ["--output-dir", str(output / "full")], output / "train.log", commands)
    periodic = output / "full/checkpoint_latest.pt"
    middle = torch.load(periodic, map_location="cpu", weights_only=True)
    assert middle["global_step"] == 4
    assert (middle["replay_states"][0]["epoch"], middle["replay_states"][0]["batch"]) == (1, 1)
    execute(
        train + ["--resume", str(periodic), "--output-dir", str(output / "resumed")],
        output / "resume.log",
        commands,
    )
    full = torch.load(output / "full/checkpoint.pt", map_location="cpu", weights_only=True)
    resumed = torch.load(output / "resumed/checkpoint.pt", map_location="cpu", weights_only=True)
    assert full["global_step"] == resumed["global_step"] == 7
    assert (full["replay_states"][0]["epoch"], full["replay_states"][0]["batch"]) == (2, 1)
    for key in ("model", "optimizers", "schedulers", "scaler", "gradients", "replay_states"):
        report.compare(f"{output.name}_resume_{key}", resumed[key], full[key])
    evaluate = [
        sys.executable,
        str(root / "tools/eval.py"),
        "--config",
        str(output / "eval.yaml"),
        "--eval-config",
        str(output / "protocol.yaml"),
    ]
    for label in ("full", "resumed"):
        execute(
            evaluate
            + [
                "--checkpoint",
                str(output / label / "checkpoint.pt"),
                "--output-dir",
                str(output / f"eval-{label}"),
            ],
            output / f"eval-{label}.log",
            commands,
        )
    prediction_path = output / "eval-full/predictions.jsonl"
    predictions = [json.loads(line) for line in prediction_path.read_text().splitlines()]
    resumed_predictions = [
        json.loads(line)
        for line in (output / "eval-resumed/predictions.jsonl").read_text().splitlines()
    ]
    assert len(predictions) == 3 and len({record["sample_id"] for record in predictions}) == 3
    report.compare(f"{output.name}_resume_predictions", resumed_predictions, predictions)
    execute(
        evaluate
        + ["--predictions", str(prediction_path), "--output-dir", str(output / "rescored")],
        output / "rescore.log",
        commands,
    )
    metrics = json.loads((output / "eval-full/metrics/00_protocol.json").read_text())
    rescored = json.loads((output / "rescored/metrics/00_protocol.json").read_text())
    report.compare(f"{output.name}_offline_metrics", rescored, metrics)
    for label, records, message in (
        (
            "duplicate",
            predictions + predictions[:1],
            ("duplicate sample_id", "duplicate ground-truth sample_id"),
        ),
        ("missing", predictions[:-1], "coverage mismatch"),
    ):
        invalid_path = output / f"{label}.jsonl"
        jsonl(invalid_path, records)
        execute(
            evaluate + ["--predictions", str(invalid_path), "--output-dir", str(output / label)],
            output / f"{label}.log",
            commands,
            expected_error=message,
        )
    return {
        "samples": 3,
        "buckets": {"small": 1, "large": 2},
        "total_steps": 7,
        "periodic_step": 4,
        "periodic_cursor": [1, 1],
        "final_cursor": [2, 1],
        "raw_xy_deliberately_not_action_gt": True,
        "strict_rejections": ["duplicate", "missing"],
        "data_sha256": digest(output / "generated__P03_data.jsonl"),
        "full_checkpoint_sha256": digest(output / "full/checkpoint.pt"),
        "resumed_checkpoint_sha256": digest(output / "resumed/checkpoint.pt"),
        "metrics": metrics,
    }


def main(argv=None):
    require_assertions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--backbone-path", type=Path, required=True)
    parser.add_argument("--action-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args(argv)
    for name in ("repo_root", "backbone_path", "action_config", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = ParityReport()
    evidence = {
        "passed": False,
        "mode": "generated_random_not_pretrained",
        "bf16": args.bf16,
        "gates": report.results,
        "commands": [],
        "datasets": {},
    }
    try:
        for dataset in ("pd", "thoru"):
            output = args.output_dir / dataset
            prepare_case(output, dataset, args.backbone_path, args.action_config, bf16=args.bf16)
            evidence["datasets"][dataset] = run_case(
                args.repo_root, output, report, evidence["commands"]
            )
        evidence["passed"] = True
    except Exception as error:
        evidence["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(args.output_dir / "cli-acceptance.json", evidence)
    print(json.dumps({"passed": True, "report": str(args.output_dir / "cli-acceptance.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
