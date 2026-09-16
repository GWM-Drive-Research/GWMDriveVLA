"""Audit the pinned upstream source and released planner on CPU, not predictions."""

from collections.abc import Mapping
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path, PurePosixPath
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.parity.prepare_recogdrive_parity import (  # noqa: E402
    PINNED_WEIGHTS,
    SOURCE_REVISION,
    checked_asset,
    write_json,
)

SOURCE_TREE = "96f93c464e4789187ec559e194fa0db3e151f3c9"
AGENT_PATH = "navsim/agents/recogdrive/recogdrive_agent.py"


def git_blob_digest(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def audit_source(root, tree):
    root = Path(root).resolve()
    if tree.get("sha") != SOURCE_TREE or tree.get("truncated") is not False:
        raise ValueError("Expected the complete pinned upstream Git tree")
    entries = {}
    for item in tree["tree"]:
        path = PurePosixPath(item["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe source path: {path}")
        if item["type"] != "blob" or not str(path).startswith("navsim/"):
            continue
        if path.suffix not in {".py", ".yaml", ".yml"}:
            continue
        if str(path) in entries or item["mode"] not in {"100644", "100755"}:
            raise ValueError(f"Duplicate or unsupported source entry: {path}")
        entries[str(path)] = item["sha"]
    if AGENT_PATH not in entries:
        raise ValueError("Pinned source tree is missing the reference Agent")
    actual_python = {p.relative_to(root).as_posix() for p in (root / "navsim").rglob("*.py")}
    expected_python = {p for p in entries if p.endswith(".py")}
    extras = sorted(actual_python - expected_python)
    if extras:
        raise ValueError(f"Unexpected reference Python files: {extras}")
    checked, errors = {}, []
    for relative, expected in sorted(entries.items()):
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Source path escapes or aliases the pinned tree: {relative}")
        try:
            actual = git_blob_digest(path.read_bytes())
        except OSError as exc:
            errors.append(f"{relative}: {type(exc).__name__}")
            continue
        if actual != expected:
            errors.append(f"{relative}: Git blob mismatch")
        checked[relative] = actual
    if errors:
        raise ValueError(f"Reference source mismatch: {errors}")
    return {"files": checked, "python_count": len(expected_python), "checked_count": len(checked)}


def strict_planner_state(state, expected):
    import torch

    if not isinstance(state, Mapping) or not state:
        raise ValueError("Official state_dict must be a nonempty mapping")
    prefix = "agent.action_head."
    normalized = {}
    for key, tensor in state.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            raise ValueError(f"Unexpected official planner key: {key}")
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Expected tensor for {key}")
        normalized[key[len(prefix) :]] = tensor
    missing = sorted(set(expected) - set(normalized))
    extra = sorted(set(normalized) - set(expected))
    shapes = sorted(
        key
        for key in expected.keys() & normalized.keys()
        if expected[key].shape != normalized[key].shape
    )
    if missing or extra or shapes:
        raise ValueError(
            f"Planner coverage mismatch: missing={missing}, extra={extra}, shape={shapes}"
        )
    return normalized


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "source-tree", "asset-root", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    args.source_root = args.source_root.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "status": "running",
        "scope": "reference_source_import_and_planner_load_only",
        "source_revision": SOURCE_REVISION,
        "source_tree": SOURCE_TREE,
        "prediction_parity_run": False,
        "stage": "source_audit",
    }
    try:
        report["tree_asset"] = checked_asset(args.source_tree)
        report["source_audit"] = audit_source(
            args.source_root, json.loads(args.source_tree.read_text())
        )
        write_json(args.output_dir / "report.json", report)
        sys.path.insert(0, str(args.source_root))
        import torch
        from navsim.agents.recogdrive.recogdrive_agent import (
            ReCogDriveAgent,
            make_recogdrive_config,
        )
        from navsim.agents.recogdrive.recogdrive_diffusion_planner import (
            ReCogDriveDiffusionPlanner,
        )
        from scripts.validation.recogdrive_il_smoke import state_digest

        if torch.cuda.is_available():
            raise ValueError("Hide CUDA devices for this CPU-only reference audit")
        torch.set_num_threads(4)
        agent_file = Path(inspect.getfile(ReCogDriveAgent)).resolve()
        if agent_file != args.source_root / AGENT_PATH:
            raise ValueError(f"Unexpected reference Agent import: {agent_file}")
        report["agent_file"] = str(agent_file)
        report["environment"] = {
            name: importlib.metadata.version(name)
            for name in (
                "pytorch-lightning",
                "torchmetrics",
                "lightning-utilities",
                "decord",
                "torch",
                "transformers",
                "timm",
                "diffusers",
                "numpy",
            )
        }
        report["python"] = sys.version
        report["stage"] = "checkpoint_coverage"
        filename = "ReCogDrive_Diffusion_Planner_2B_IL.ckpt"
        report["checkpoint"] = checked_asset(args.asset_root / filename, PINNED_WEIGHTS[filename])
        # Only this exact, hash-verified released pickle is accepted by this audit.
        payload = torch.load(args.asset_root / filename, map_location="cpu", weights_only=False)
        config = make_recogdrive_config(
            "small",
            action_dim=3,
            action_horizon=8,
            input_embedding_dim=384,
            sampling_method="ddim",
            grpo=False,
        )
        config.vlm_size = "small"
        planner = ReCogDriveDiffusionPlanner(config)
        state = strict_planner_state(payload["state_dict"], planner.state_dict())
        planner.load_state_dict(state, strict=True)
        if state_digest(planner.state_dict()) != state_digest(state):
            raise ValueError("Loaded planner state differs from the released tensors")
        report["planner"] = {
            "matched_keys": len(state),
            "state_sha256": state_digest(state),
            "missing_keys": [],
            "unexpected_keys": [],
            "shape_mismatches": [],
            "strict_load": True,
        }
        report["stage"] = "complete"
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output_dir / "report.json", report)
    print(json.dumps({k: report[k] for k in ("status", "stage", "prediction_parity_run")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
