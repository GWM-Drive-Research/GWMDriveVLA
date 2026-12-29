# Modified for GWMDriveVLA: package integration and release scope.
"""Optional AlpaSim runner reached through the unified evaluation entry point."""

import copy
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gwmdrivevla.utils.config import normalized_config

UPSTREAM_COMMIT = "20235345d7ea9eed5d5156099cf219cd35b2e4dc"


def build_plan(config, checkpoint=None):
    config = normalized_config(config)
    options = config.get("ALPASIM", {})
    model_name = str(config.get("MODEL", {}).get("NAME", "")).lower()
    if model_name not in {"transfuser", "unidrivevla", "alpamayo2edge"}:
        raise ValueError("unsupported AlpaSim model")
    profile = str(options.get("PROFILE", "official-compatible"))
    if profile not in {"official-compatible", "unidrivevla-history-warmup-v1", "alpamayo2edge-mtgs-transfer-v1"}:
        raise ValueError("unsupported AlpaSim sampling profile")
    if ((profile == 'unidrivevla-history-warmup-v1' and model_name != 'unidrivevla')):
        raise ValueError('sampling profile belongs to a different frozen model')
    if (profile == 'alpamayo2edge-mtgs-transfer-v1') != (model_name == 'alpamayo2edge'):
        raise ValueError('Edge MTGS requires its explicit transfer profile')
    if model_name != "transfuser" and not options.get("MANIFEST"):
        raise ValueError("online model requires ALPASIM.MANIFEST")
    mode = str(options.get("MODE", "probe")).lower()
    if mode not in {"probe", "closed_loop"}:
        raise ValueError("ALPASIM.MODE must be probe or closed_loop")
    execution = str(options.get("EXECUTION", "docker")).lower()
    if execution not in {"docker", "native"}:
        raise ValueError("ALPASIM.EXECUTION must be docker or native")
    preset = str(options.get("EVAL_PRESET", "dev")).lower()
    if preset not in {"dev", "full"}:
        raise ValueError("ALPASIM.EVAL_PRESET must be dev or full")
    scene_id = options.get("SCENE_ID")
    if "SCENE_ID" in options and (
        not isinstance(scene_id, str)
        or not re.fullmatch(r"\d{4}(?:\.\d{2}){5}_veh-\d+_\d+_\d+-[0-9a-f]{16}", scene_id)
    ):
        raise ValueError("ALPASIM.SCENE_ID must be a single official navtest scene identifier")
    if preset == "full" and scene_id is None:
        raise ValueError("full-preset per-scene evaluation requires ALPASIM.SCENE_ID")
    uv = str(options.get("UV", "uv"))
    if uv != "uv" and not Path(uv).is_absolute():
        raise ValueError("ALPASIM.UV must be an absolute executable path or uv")
    native_timeouts = {}
    for name, option, default in (
        ("inference", "INFERENCE_TIMEOUT_SECONDS", 30),
        ("config", "NATIVE_CONFIG_TIMEOUT_SECONDS", 180),
        ("readiness", "NATIVE_READY_TIMEOUT_SECONDS", 600),
        ("runtime", "NATIVE_RUNTIME_TIMEOUT_SECONDS", 1800),
        ("shutdown", "NATIVE_SHUTDOWN_TIMEOUT_SECONDS", 10),
    ):
        value = options.get(option, default)
        if isinstance(value, bool):
            raise ValueError(f"ALPASIM.{option} must be finite and positive")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ALPASIM.{option} must be finite and positive") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"ALPASIM.{option} must be finite and positive")
        if name == "inference" and value >= threading.TIMEOUT_MAX:
            raise ValueError(f"ALPASIM.{option} must be below the platform wait limit")
        native_timeouts[name] = value
    if execution == "native" and mode == "closed_loop" and str(options.get("HOST", "127.0.0.1")) not in {"127.0.0.1", "localhost"}:
        raise ValueError("native AlpaSim requires ALPASIM.HOST to be localhost or 127.0.0.1")
    render_gpu = options.get("RENDER_GPU")
    if mode == "closed_loop" and (type(render_gpu) is not int or render_gpu < 0):
        raise ValueError("set ALPASIM.RENDER_GPU explicitly to an unused physical GPU index")
    plan = {
        "mode": mode,
        "execution": execution,
        "eval_preset": preset,
        "scene_id": scene_id,
        "uv": uv,
        "native_timeouts": native_timeouts,
        "model": model_name,
        "track": "nuplan_mtgs",
        "device": str(options.get("DEVICE", "cpu")),
        "checkpoint": str(checkpoint or config.get("MODEL", {}).get("CHECKPOINT", "")),
        "upstream_commit": UPSTREAM_COMMIT,
        "runtime_root": str(options.get("ROOT", "")),
        "data_root": str(options.get("DATA_ROOT", "")),
        "closed_loop_evaluation": mode == "closed_loop",
        "scenes": 1 if mode == "closed_loop" else 0,
        "renderer_gpu": render_gpu,
    }
    if model_name != "transfuser":
        plan.update(manifest=str(options["MANIFEST"]), profile=profile)
    return plan


def wizard_command(plan, output):
    from .profiles import sampling_overrides
    native = plan.get("execution", "docker") == "native"
    return [
        plan.get("uv", "uv"), "run",
        *(["--no-sync"] if native else []),
        "alpasim_wizard",
        f"+e2e_challenge_nuplan={plan.get('eval_preset', 'dev')}",
        *([f"scenes.scene_ids=[{plan['scene_id']}]", "scenes.limit_to_first_n=0"] if plan.get("scene_id") else []),
        f"services.renderer.gpus=[{plan['renderer_gpu']}]",
        f"wizard.log_dir={Path(output) / 'simulation'}",
        *(["wizard.run_method=NONE", "wizard.debug_flags.use_localhost=true"] if native else []),
        *sampling_overrides(plan.get('profile','official-compatible')),
    ]


def _check_runtime(plan):
    if platform.system() != "Linux":
        raise RuntimeError("AlpaSim closed-loop simulation requires Linux; probe supports CPU")
    root, data = Path(plan["runtime_root"]), Path(plan["data_root"])
    if "third_party" in root.resolve().parts:
        raise ValueError("official AlpaSim runtime must be installed outside third_party")
    if not plan["runtime_root"] or not (root / "setup_local_env.sh").is_file():
        raise FileNotFoundError("ALPASIM.ROOT must identify the official AlpaSim installation")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"AlpaSim runtime commit {commit}; expected {UPSTREAM_COMMIT}")
    for relative in ["navtest/configs", "navtest/assets", "nuplan_test"]:
        if not plan["data_root"] or not (data / relative).is_dir():
            raise FileNotFoundError(f"missing AlpaSim nuPlan assets: {data / relative}")
    uv = plan.get("uv", "uv")
    if shutil.which(uv) is None and not (Path(uv).is_absolute() and Path(uv).is_file() and os.access(uv, os.X_OK)):
        raise RuntimeError("closed-loop evaluation requires an available uv executable")
    if plan.get("execution", "docker") == "native":
        return
    if shutil.which("docker") is None:
        raise RuntimeError("closed-loop evaluation requires available docker and uv executables")
    subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        check=True,
        timeout=15,
        capture_output=True,
        text=True,
    )


def run(config, *, config_paths, evaluation_paths, output_dir, checkpoint, argv, dry_run):
    del config_paths, evaluation_paths, argv
    plan = build_plan(config, checkpoint)
    if plan["model"] != "transfuser":
        from .online_runner import run_online
        return run_online(config, plan, output_dir, dry_run=dry_run)
    output = Path(output_dir).resolve()
    result_path = output / (
        "probe_result.json" if plan["mode"] == "probe" else "closed_loop_result.json"
    )
    if not dry_run and (result_path.exists() or (output / "driver.log").exists()):
        raise FileExistsError(
            f"evaluation evidence already exists in {output}; choose a fresh output"
        )
    if not dry_run and plan["execution"] == "native" and (
        (output / "simulation").exists() or (output / "native_processes.json").exists()
    ):
        raise FileExistsError(f"native simulation evidence already exists in {output}; choose a fresh output")
    output.mkdir(parents=True, exist_ok=True)
    (output / "launch_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    try:
        if plan["mode"] == "closed_loop":
            _check_runtime(plan)
        if not plan["checkpoint"]:
            raise ValueError("set MODEL.CHECKPOINT or --checkpoint to the released LTF checkpoint")
    except Exception as exc:
        result_path.write_text(
            json.dumps(
                {
                    "status": "failed_preflight",
                    "plan": plan,
                    "closed_loop_evaluation": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise

    # All optional dependencies load only after configuration/preflight.
    import grpc
    import torch
    from alpasim_grpc.v0 import egodriver_pb2_grpc

    from gwmdrivevla.models import build_model

    from .acceptance import validate_counters, validate_summary
    from .driver import NavsimTransfuserDriver, PolicyHandle
    from .probe import probe

    options = normalized_config(config).get("ALPASIM", {})
    torch.set_num_threads(int(options.get("CPU_THREADS", 4)))
    runtime_config = copy.deepcopy(normalized_config(config))
    runtime_config["MODEL"]["CHECKPOINT"] = plan["checkpoint"]
    loaded = {}

    def load():
        model = build_model(runtime_config, device=plan["device"])
        loaded["identity"] = model.checkpoint_identity
        loaded["tensor_count"] = model.policy.state_dict_count
        return model

    handle = PolicyHandle(loader=load, max_batch_size=2)
    service = NavsimTransfuserDriver(handle, inference_timeout_s=plan["native_timeouts"]["inference"])
    executor = ThreadPoolExecutor(max_workers=4)
    server = grpc.server(executor)
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(service, server)
    host = str(options.get("HOST", "127.0.0.1"))
    port = server.add_insecure_port(f"{host}:{int(options.get('PORT', 0))}")
    if port == 0:
        service.stop()
        executor.shutdown(wait=True)
        raise RuntimeError("unable to bind AlpaSim driver address")
    handler = logging.FileHandler(output / "driver.log", mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger = logging.getLogger("gwmdrivevla")
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    result = {"status": "running", "plan": plan, "closed_loop_evaluation": False}
    try:
        server.start()
        handle.start()
        if plan["mode"] == "probe":
            result.update(
                probe(f"{host}:{port}", timeout=float(options.get("TIMEOUT_SECONDS", 180)))
            )
        else:
            # The official simulator services retain their own pinned dependencies and scoring.
            environment = os.environ.copy()
            environment.update(
                ALPASIM_DRIVER_HOST=host,
                ALPASIM_DRIVER_PORT=str(port),
                ALPASIM_NUPLAN_ROOT=plan["data_root"],
            )
            if plan["execution"] == "native":
                from .native import run_native

                result.update(run_native(plan, output, environment, wizard_command(plan, output)))
            else:
                with (output / "simulator.log").open("x", encoding="utf-8") as stream:
                    subprocess.run(
                        wizard_command(plan, output), cwd=plan["runtime_root"], env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, check=True,
                    )
            summary_path = output / "simulation/aggregate/results-summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            validate_summary(summary)
            result.update(
                closed_loop_evaluation=True,
                official_summary=summary,
                official_summary_path=str(summary_path),
            )
        counters = service.snapshot_counters()
        validate_counters(counters)
        result.update(
            status="passed",
            counters=counters,
            checkpoint=loaded["identity"],
            state_dict_tensors=loaded["tensor_count"],
            python=sys.version.split()[0],
            torch=torch.__version__,
        )
        print(json.dumps({"status": "passed", "mode": plan["mode"], "counters": counters}))
        return 0
    except Exception as exc:
        result.update(
            status="failed",
            error={"type": type(exc).__name__, "message": str(exc)},
            counters=service.snapshot_counters(),
        )
        raise
    finally:
        # Save evidence even if teardown itself fails, without masking a primary failure.
        active_error = sys.exc_info()[0] is not None
        cleanup_errors = []
        for cleanup in (
            lambda: server.stop(0).wait(timeout=10),
            service.stop,
            lambda: executor.shutdown(wait=True),
        ):
            try:
                cleanup()
            except Exception as exc:
                cleanup_errors.append({"type": type(exc).__name__, "message": str(exc)})
        # In-flight RPCs can record errors while teardown waits for them to finish.
        # Persist and validate the final counters, not the earlier failure snapshot.
        result["counters"] = service.snapshot_counters()
        if result["status"] == "passed" and not cleanup_errors:
            try:
                validate_counters(result["counters"])
            except Exception as exc:
                cleanup_errors.append({"type": type(exc).__name__, "message": str(exc)})
        if cleanup_errors:
            result.update(status="failed", cleanup_errors=cleanup_errors)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if cleanup_errors and not active_error:
            raise RuntimeError("AlpaSim driver teardown failed; see result JSON")
