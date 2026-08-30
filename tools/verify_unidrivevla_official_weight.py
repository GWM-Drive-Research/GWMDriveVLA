"""Capture an ordered UniDriveVLA prefix through the untouched upstream runtime.

``--upstream-root`` is the published repository root, whose ``nuScenes``
subdirectory contains the upstream MMDetection project. Every released asset
that the published Stage-2 config otherwise defaults to ``/path/to`` is an
explicit argument. No framework model code is imported here.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tools.unidrivevla_strict_parity import (
    build_artifact,
    build_dtype_manifest,
    capture_plain,
    extract_camera_order,
    extract_img_bbox,
    extract_official_identity,
    iter_scene_prefix,
    run_native_forward_with_capture,
    validate_ordered_identities,
    write_artifact_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True, type=Path, help="published repository root containing nuScenes/")
    parser.add_argument("--config", required=True, type=Path, help="published nuScenes MMDetection config")
    parser.add_argument("--checkpoint", required=True, type=Path, help="released Stage-3 overlay checkpoint")
    parser.add_argument("--stage1-vlm-dir", required=True, type=Path)
    parser.add_argument("--occvae", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path, help="raw nuScenes data root")
    parser.add_argument("--native-infos-dir", required=True, type=Path)
    parser.add_argument("--vad-infos-dir", required=True, type=Path)
    parser.add_argument("--working-dir", required=True, type=Path)
    parser.add_argument("--kmeans-root", required=True, type=Path)
    parser.add_argument("--qwen-overlay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--scene-token", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser


def _resolve_upstream_layout(root: Path) -> tuple[Path, Path]:
    repository = root.resolve()
    project = repository / "nuScenes"
    if not repository.is_dir() or not project.is_dir():
        raise ValueError(
            "--upstream-root must be the published repository root containing nuScenes/: "
            f"{repository}"
        )
    return repository, project.resolve()


def _require_path(args: argparse.Namespace, name: str, *, directory: bool) -> None:
    path = getattr(args, name)
    if not (path.is_dir() if directory else path.is_file()):
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"--{name.replace('_', '-')} must be an existing {kind}: {path}")


def _validate_args(args: argparse.Namespace) -> None:
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if args.batch_size != 1:
        raise ValueError("strict parity requires --batch-size exactly 1")
    _repository, project_root = _resolve_upstream_layout(args.upstream_root)
    for name, directory in (
        ("config", False), ("checkpoint", False), ("stage1_vlm_dir", True),
        ("occvae", False), ("data_root", True),
        ("native_infos_dir", True), ("vad_infos_dir", True), ("working_dir", True),
        ("kmeans_root", True), ("qwen_overlay", False),
    ):
        _require_path(args, name, directory=directory)
    if project_root not in args.config.resolve().parents:
        raise ValueError(
            "--config must be the published config under --upstream-root/nuScenes: "
            f"{args.config}"
        )
    for directory, filename in (
        (args.native_infos_dir, "nuscenes_infos_val.pkl"),
        (args.vad_infos_dir, "vad_nuscenes_infos_temporal_val.pkl"),
        (args.kmeans_root, "kmeans_det_900.npy"),
        (args.kmeans_root, "kmeans_map_100.npy"),
        (args.kmeans_root, "kmeans_motion_6.npy"),
    ):
        if not (directory / filename).is_file():
            raise FileNotFoundError(f"required official asset does not exist: {directory / filename}")


def _official_config_environment(args: argparse.Namespace) -> dict[str, str]:
    return {
        "VLM_PRETRAINED_PATH": str(args.stage1_vlm_dir.resolve()),
        "OCCWORLD_VAE_PATH": str(args.occvae.resolve()),
        "DATA_INFOS_ROOT": str(args.vad_infos_dir.resolve()),
        "PROJECT_DIR": str(args.working_dir.resolve()),
        "NUM_GPUS": "1",
    }


@contextmanager
def _scoped_environment(directory: Path, values: Mapping[str, str]) -> Iterator[None]:
    previous_cwd = Path.cwd()
    previous = {name: os.environ.get(name) for name in values}
    try:
        os.chdir(directory)
        os.environ.update(values)
        yield
    finally:
        os.chdir(previous_cwd)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _upstream_import_path(project_root: Path) -> Iterator[None]:
    previous = list(sys.path)
    sys.path.insert(0, str(project_root))
    try:
        yield
    finally:
        sys.path[:] = previous


def _plugin_module_name(plugin_dir: str) -> str:
    module = plugin_dir.replace("\\", "/").strip("/").replace("/", ".")
    if not module:
        raise ValueError("upstream config plugin_dir must not be empty")
    return module


@contextmanager
def _transactional_qwen_overlay(path: Path) -> Iterator[None]:
    """Install the upstream replacement module and restore imports on failure."""

    modules = dict(sys.modules)
    namespaces = {
        module: dict(module.__dict__)
        for module in modules.values()
        if isinstance(module, ModuleType)
        and (module.__name__ == "transformers" or module.__name__.startswith("transformers."))
    }
    try:
        parent = importlib.import_module("transformers.models.qwen3_vl")
        name = "transformers.models.qwen3_vl.modeling_qwen3_vl"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load Qwen overlay: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        setattr(parent, "modeling_qwen3_vl", module)
        yield
    except BaseException:
        for name in tuple(sys.modules):
            if name not in modules:
                sys.modules.pop(name, None)
        sys.modules.update(modules)
        for module, namespace in namespaces.items():
            for name in tuple(module.__dict__):
                if name not in namespace:
                    module.__dict__.pop(name, None)
            module.__dict__.update(namespace)
        importlib.invalidate_caches()
        raise


def _assign(target: Any, key: str, value: Any) -> None:
    if isinstance(target, Mapping):
        target[key] = value
    else:
        setattr(target, key, value)


def _value(target: Any, key: str) -> Any:
    return target[key] if isinstance(target, Mapping) else getattr(target, key)


def _configure_official_paths(config: Any, args: argparse.Namespace) -> None:
    test = _value(_value(config, "data"), "test")
    for dataset in test if isinstance(test, (list, tuple)) else (test,):
        _assign(dataset, "data_root", str(args.data_root.resolve()))
        _assign(dataset, "ann_file", str((args.native_infos_dir / "nuscenes_infos_val.pkl").resolve()))
        _assign(dataset, "vad_ann_file", str((args.vad_infos_dir / "vad_nuscenes_infos_temporal_val.pkl").resolve()))
        evaluation = _value(dataset, "eval_config")
        _assign(evaluation, "ann_file", str((args.native_infos_dir / "nuscenes_infos_val.pkl").resolve()))
        _assign(evaluation, "vad_ann_file", str((args.vad_infos_dir / "vad_nuscenes_infos_temporal_val.pkl").resolve()))
    data = _value(config, "data")
    _assign(data, "samples_per_gpu", 1)
    if not isinstance(test, (list, tuple)):
        _assign(test, "samples_per_gpu", 1)
    decoder = _value(_value(_value(config, "model"), "planning_head"), "unified_decoder_cfg")
    _assign(_value(decoder, "det_instance_bank"), "anchor", str((args.kmeans_root / "kmeans_det_900.npy").resolve()))
    _assign(_value(decoder, "map_instance_bank"), "anchor", str((args.kmeans_root / "kmeans_map_100.npy").resolve()))
    _assign(decoder, "motion_anchor", str((args.kmeans_root / "kmeans_motion_6.npy").resolve()))
    _assign(config, "work_dir", str(args.working_dir.resolve()))
    _assign(config, "load_from", None)


def _unwrap_data_containers(value: Any) -> Any:
    if hasattr(value, "data") and type(value).__name__ == "DataContainer":
        return _unwrap_data_containers(value.data)
    if isinstance(value, Mapping):
        return {key: _unwrap_data_containers(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_unwrap_data_containers(item) for item in value]
    if isinstance(value, list):
        return [_unwrap_data_containers(item) for item in value]
    return value


def _validate_actual_batch_size(native_batch: Mapping[str, Any]) -> int:
    image = native_batch.get("img")
    while isinstance(image, (list, tuple)) and len(image) == 1:
        image = image[0]
    if not isinstance(image, torch.Tensor) or image.ndim == 0:
        raise ValueError("cannot determine actual DataLoader batch size from native img tensor")
    batch_size = int(image.shape[0])
    if batch_size != 1:
        raise ValueError(
            "strict parity requires actual DataLoader batch size exactly 1; "
            f"received {batch_size}"
        )
    return batch_size


def _backend_flags(model: Any, config: Any, device: torch.device) -> dict[str, Any]:
    planning = _value(_value(config, "model"), "planning_head")
    configured_dtype = _value(planning, "dtype")
    execution_dtype = (
        f"torch.{configured_dtype}" if configured_dtype else str(next(model.parameters()).dtype)
    )
    return {
        "device_type": device.type,
        "cuda_available": torch.cuda.is_available(),
        "autocast_enabled": False,
        "autocast_dtype": None,
        "model_execution_dtype": execution_dtype,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    repository, project_root = _resolve_upstream_layout(args.upstream_root)
    config_path = args.config.resolve()
    environment = _official_config_environment(args)
    with _upstream_import_path(project_root), _scoped_environment(args.working_dir.resolve(), environment):
        from mmcv import Config
        from mmcv.parallel import scatter
        from mmcv.runner import load_checkpoint
        from mmdet3d.datasets import build_dataset
        from mmdet3d.models import build_model

        config = Config.fromfile(str(config_path))
        _configure_official_paths(config, args)
        with _transactional_qwen_overlay(args.qwen_overlay.resolve()):
            if config.get("plugin", False):
                importlib.import_module(
                    _plugin_module_name(str(config.get("plugin_dir", "projects")))
                )
            build_dataloader = importlib.import_module(
                "projects.mmdet3d_plugin.datasets.builder"
            ).build_dataloader
            _assign(config.model, "pretrained", None)
            _assign(config.model, "train_cfg", None)
            dataset = build_dataset(config.data.test)
            loader = build_dataloader(
                dataset,
                samples_per_gpu=int(config.data.samples_per_gpu),
                workers_per_gpu=int(config.data.get("workers_per_gpu", 0)),
                dist=False,
                shuffle=False,
                nonshuffler_sampler=config.data.get("nonshuffler_sampler"),
            )
            model = build_model(config.model, test_cfg=config.get("test_cfg"))
            load_checkpoint(model, str(args.checkpoint.resolve()), map_location="cpu")
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()
            samples: list[dict[str, Any]] = []
            def identity_for(raw_batch: Any, loader_index: int) -> dict[str, Any]:
                try:
                    data_info = dataset.data_infos[loader_index]
                except (AttributeError, IndexError) as exc:
                    raise ValueError(
                        f"official dataset has no data_infos record for loader index {loader_index}"
                    ) from exc
                return extract_official_identity(
                    data_info, _unwrap_data_containers(raw_batch)
                )
            for selected_index, (loader_index, raw_batch, identity) in enumerate(
                iter_scene_prefix(
                    loader,
                    scene_token=args.scene_token,
                    sample_count=args.samples,
                    identity_for=identity_for,
                )
            ):
                forward_batch = scatter(raw_batch, [device])[0] if device.type == "cuda" else raw_batch
                capture_batch = _unwrap_data_containers(forward_batch)
                _validate_actual_batch_size(capture_batch)
                identity = extract_official_identity(
                    dataset.data_infos[loader_index], capture_batch
                )
                inputs, seed, native_result = run_native_forward_with_capture(
                    capture_batch,
                    base_seed=args.seed,
                    index=selected_index,
                    forward=lambda: model(return_loss=False, rescale=True, **forward_batch),
                )
                samples.append({
                    "identity": identity,
                    "seed": seed,
                    "raw_timestamp": dataset.data_infos[loader_index].get("timestamp"),
                    "camera_order": extract_camera_order(
                        capture_batch, dataset.data_infos[loader_index]
                    ),
                    "inputs": inputs,
                    "outputs": {"img_bbox": capture_plain(extract_img_bbox(native_result), path="outputs.img_bbox")},
                })
            artifact = build_artifact(
                runner_kind="official",
                provenance={
                    "upstream_repository_root": str(repository),
                    "upstream_project_root": str(project_root),
                    "config_path": str(config_path),
                    "checkpoint_path": str(args.checkpoint.resolve()),
                    "stage1_vlm_dir": str(args.stage1_vlm_dir.resolve()),
                    "occvae_path": str(args.occvae.resolve()),
                    "data_root": str(args.data_root.resolve()),
                    "native_infos_dir": str(args.native_infos_dir.resolve()),
                    "vad_infos_dir": str(args.vad_infos_dir.resolve()),
                    "working_dir": str(args.working_dir.resolve()),
                    "kmeans_root": str(args.kmeans_root.resolve()),
                    "qwen_overlay": str(args.qwen_overlay.resolve()),
                    "model_type": type(model).__qualname__,
                },
                seed_policy={"base_seed": args.seed, "per_sample": "base_seed + sample_index", "resets": ["python", "numpy", "torch_cpu", "torch_cuda_all"]},
                backend_flags=_backend_flags(model, config, device),
                dtype_manifest=build_dtype_manifest(model),
                samples=samples,
            )
    tensor_path, json_path = write_artifact_bundle(args.output, artifact)
    print(f"wrote {tensor_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
