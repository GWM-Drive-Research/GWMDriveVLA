"""Small, framework-independent artifacts and comparisons for strict parity runs.

The module deliberately imports only Python, NumPy, and Torch.  Upstream MMCV,
MMDetection3D, nuScenes, CUDA availability, and framework model code belong in
the two executable runners, not in testable artifact handling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = "unidrivevla-strict-parity/v1"
_EMPTY_MAPPING = object()
_EMPTY_SEQUENCE = object()
_EXECUTION_POLICY_KEYS = (
    "device_type", "cuda_available", "autocast_enabled", "autocast_dtype",
    "model_execution_dtype", "cudnn_benchmark", "cudnn_deterministic",
    "cudnn_allow_tf32", "cuda_matmul_allow_tf32",
)
_REQUIRED_NATIVE_INPUTS = (
    "image", "projection_matrix", "image_size", "timestamp", "ego_status",
    "command", "history_trajectory", "metadata_transforms",
)
_REQUIRED_OUTPUT_FAMILIES = {
    "planning": (("final_planning", "planning"),),
    "detection": (("boxes_3d",), ("scores_3d",), ("labels_3d",)),
    "motion": (("trajs_3d",), ("traj_scores", "trajs_score")),
}
_MAP_OUTPUT_TRIPLETS = (
    ("map_pts_3d", "map_scores_3d", "map_labels_3d"),
    ("vectors", "scores", "labels"),
)
_TENSOR_NATIVE_INPUTS = frozenset(_REQUIRED_NATIVE_INPUTS) - {
    "history_trajectory", "metadata_transforms",
}


class CaptureError(TypeError):
    """A value could not be represented in the trusted plain tensor artifact."""


def _field_path(parent: str, child: str | int) -> str:
    return f"{parent}[{child}]" if isinstance(child, int) else f"{parent}.{child}"


def _tensor_digest(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("utf-8"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _as_cpu_tensor(value: torch.Tensor | np.ndarray, *, path: str = "tensor") -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().contiguous().cpu()
    array = np.ascontiguousarray(value)
    try:
        return torch.from_numpy(array).contiguous().cpu()
    except (TypeError, ValueError) as exc:
        raise CaptureError(
            f"Cannot convert NumPy dtype {array.dtype!s} at {path} to a CPU tensor"
        ) from exc


def capture_plain(value: Any, *, path: str = "artifact") -> Any:
    """Return a recursively plain, detached, contiguous CPU-only representation.

    Tensor-like custom box objects are intentionally flattened to their public
    ``.tensor`` value.  Everything else must be an explicitly allowed plain
    type so ``torch.save`` never serializes live runtime objects.
    """

    if isinstance(value, torch.Tensor):
        return _as_cpu_tensor(value, path=path)
    if isinstance(value, np.ndarray):
        return _as_cpu_tensor(value, path=path)
    if hasattr(value, "tensor") and isinstance(getattr(value, "tensor"), torch.Tensor):
        return _as_cpu_tensor(getattr(value, "tensor"), path=path)
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CaptureError(f"Unsupported mapping key at {path}: {key!r}")
            output[key] = capture_plain(item, path=_field_path(path, key))
        return output
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [capture_plain(item, path=_field_path(path, index)) for index, item in enumerate(value)]
    if isinstance(value, np.generic):
        return capture_plain(value.item(), path=path)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise CaptureError(f"Unsupported value at {path}: {type(value).__name__}")


def tensor_metadata(tensor: torch.Tensor) -> dict[str, Any]:
    """Compact, deterministic metadata for one already-captured tensor."""

    captured = _as_cpu_tensor(tensor)
    is_numeric = captured.is_floating_point() or captured.is_complex() or captured.dtype == torch.bool
    finite = bool(torch.isfinite(captured).all().item()) if is_numeric else True
    result: dict[str, Any] = {
        "shape": list(captured.shape),
        "dtype": str(captured.dtype),
        "finite": finite,
        "sha256": _tensor_digest(captured),
    }
    if captured.numel() and (captured.is_floating_point() or captured.is_complex()):
        real = captured.real if captured.is_complex() else captured
        result["min"] = float(real.min().item())
        result["max"] = float(real.max().item())
    return result


def summarize_plain(value: Any) -> Any:
    """Summarize every tensor without duplicating its content into JSON."""

    if isinstance(value, torch.Tensor):
        return tensor_metadata(value)
    if isinstance(value, Mapping):
        return {key: summarize_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [summarize_plain(item) for item in value]
    return value


def build_dtype_manifest(model: torch.nn.Module) -> dict[str, Any]:
    """Capture parameter and buffer dtype/shape only, in name-sorted order."""

    entries = [
        {"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "kind": kind}
        for kind, values in (("parameter", model.named_parameters()), ("buffer", model.named_buffers()))
        for name, value in values
    ]
    entries.sort(key=lambda item: item["name"])
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "entries": entries,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "counts": {
            "parameters": sum(item["kind"] == "parameter" for item in entries),
            "buffers": sum(item["kind"] == "buffer" for item in entries),
        },
    }


def derive_sample_seed(base_seed: int, index: int) -> int:
    if index < 0:
        raise ValueError("sample index must be non-negative")
    return int(base_seed) + int(index)


def reset_rng_for_sample(base_seed: int, index: int) -> int:
    """Set every relevant RNG immediately before a corresponding native forward."""

    seed = derive_sample_seed(base_seed, index)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def validate_ordered_identities(identities: Sequence[Mapping[str, Any]]) -> None:
    """Require a positive ordered prefix within exactly one scene."""

    if not identities:
        raise ValueError("at least one sample identity is required")
    first_scene: str | None = None
    previous_timestamp: float | None = None
    for index, identity in enumerate(identities):
        for key in ("sample_token", "scene_token", "timestamp"):
            if identity.get(key) in (None, ""):
                raise ValueError(f"sample[{index}].{key} is required")
        scene = str(identity["scene_token"])
        try:
            timestamp = float(identity["timestamp"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample[{index}].timestamp must be numeric") from exc
        if not np.isfinite(timestamp):
            raise ValueError(f"sample[{index}].timestamp must be finite")
        if first_scene is None:
            first_scene = scene
        elif scene != first_scene:
            raise ValueError(
                f"sample[{index}].scene_token changed from {first_scene!r} to {scene!r}"
            )
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError(
                f"sample[{index}].timestamp is non-increasing timestamp: "
                f"{timestamp} <= {previous_timestamp}"
            )
        previous_timestamp = timestamp


def extract_identity(native_batch: Mapping[str, Any]) -> dict[str, Any]:
    metas = native_batch.get("img_metas")
    while isinstance(metas, (list, tuple)) and len(metas) == 1:
        metas = metas[0]
    meta = metas[0] if isinstance(metas, (list, tuple)) and metas else metas
    if not isinstance(meta, Mapping):
        raise ValueError("native batch requires img_metas[0] to identify a parity sample")
    identity = {
        "sample_token": meta.get("sample_token", meta.get("token", meta.get("sample_idx"))),
        "scene_token": meta.get("scene_token", meta.get("scene_id")),
        "timestamp": meta.get("timestamp"),
    }
    validate_ordered_identities([identity])
    return identity


def extract_official_identity(
    data_info: Mapping[str, Any], native_batch: Mapping[str, Any]
) -> dict[str, Any]:
    """Use upstream ``data_infos`` identity fields, not lossy test-pipeline meta."""

    raw_timestamp = data_info.get("timestamp")
    try:
        timestamp = float(raw_timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("official data_infos timestamp must be numeric") from exc
    # Official NuScenes data_infos use microseconds, while pipeline metadata is
    # seconds for temporal banks. Keep the common identity in seconds.
    if abs(timestamp) > 1e4:
        timestamp /= 1e6
    identity = {
        "sample_token": data_info.get("token", data_info.get("sample_token")),
        "scene_token": data_info.get("scene_token", data_info.get("scene_id")),
        "timestamp": timestamp,
    }
    validate_ordered_identities([identity])
    metas = native_batch.get("img_metas")
    while isinstance(metas, (list, tuple)) and len(metas) == 1:
        metas = metas[0]
    meta = metas[0] if isinstance(metas, (list, tuple)) and metas else metas
    if isinstance(meta, Mapping):
        aliases = {
            "sample_token": ("sample_token", "token", "sample_idx"),
            "scene_token": ("scene_token", "scene_id"),
            "timestamp": ("timestamp",),
        }
        for key, names in aliases.items():
            value = next((meta[name] for name in names if name in meta), None)
            if value is None:
                continue
            if key == "timestamp":
                if float(value) != float(identity[key]):
                    raise ValueError(
                        "official data_infos timestamp differs from img_metas timestamp: "
                        f"{identity[key]!r} != {value!r}"
                    )
            elif str(value) != str(identity[key]):
                raise ValueError(
                    f"official data_infos {key} differs from img_metas: "
                    f"{identity[key]!r} != {value!r}"
                )
    return identity


def iter_scene_prefix(
    items: Any,
    *,
    scene_token: str,
    sample_count: int,
    identity_for: Any,
):
    """Yield the requested chronological scene prefix without forwarding skips."""

    if not scene_token:
        raise ValueError("scene_token must be non-empty")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    identities: list[Mapping[str, Any]] = []
    for index, item in enumerate(items):
        identity = identity_for(item, index)
        if str(identity.get("scene_token")) != scene_token:
            continue
        identities.append(identity)
        validate_ordered_identities(identities)
        yield index, item, identity
        if len(identities) == sample_count:
            return
    raise ValueError(
        f"scene {scene_token!r} ended before requested sample_count={sample_count}"
    )


_METADATA_TRANSFORM_KEYS = (
    "T_global",
    "T_global_inv",
    "lidar2img",
    "lidar2cam",
    "lidar2ego",
    "ego2global",
    "camera_intrinsics",
    "camera2ego",
    "img_aug_matrix",
    "img_transform",
    "img_shape",
    "ori_shape",
    "pad_shape",
    "scale_factor",
    "flip",
    "flip_direction",
    "pcd_rotation",
    "pcd_scale_factor",
    "pcd_trans",
    "transformation_3d_flow",
    "timestamp",
    "sample_token",
    "scene_token",
    "token",
    "sample_idx",
)


def _capture_metadata_transforms(value: Any, *, path: str) -> Any:
    if isinstance(value, Mapping):
        return {
            key: capture_plain(value[key], path=_field_path(path, key))
            for key in _METADATA_TRANSFORM_KEYS
            if key in value
        }
    if isinstance(value, (list, tuple)):
        return [
            _capture_metadata_transforms(item, path=_field_path(path, index))
            for index, item in enumerate(value)
        ]
    raise CaptureError(f"Unsupported metadata transforms at {path}: {type(value).__name__}")


def extract_camera_order(
    native_batch: Mapping[str, Any], data_info: Mapping[str, Any] | None = None
) -> list[str] | None:
    """Return camera names only when already represented as safe scalar names."""

    candidates = [native_batch.get("camera_names")]
    metas = native_batch.get("img_metas")
    if isinstance(metas, Mapping):
        candidates.append(metas.get("camera_names"))
    elif isinstance(metas, (list, tuple)) and metas and isinstance(metas[0], Mapping):
        candidates.append(metas[0].get("camera_names"))
    for names in candidates:
        if isinstance(names, (list, tuple)) and all(isinstance(name, str) for name in names):
            return list(names)
    cameras = data_info.get("cams") if isinstance(data_info, Mapping) else None
    if isinstance(cameras, Mapping) and all(isinstance(name, str) for name in cameras):
        return list(cameras)
    return None


def capture_native_inputs(native_batch: Mapping[str, Any]) -> dict[str, Any]:
    """Select the native fields required for parity without retaining live wrappers."""

    aliases = {
        "image": ("img",),
        "projection_matrix": ("projection_mat", "projection"),
        "image_size": ("image_wh", "img_shape"),
        "timestamp": ("timestamp",),
        "ego_status": ("ego_status",),
        "command": ("gt_ego_fut_cmd", "command"),
        "history_trajectory": ("hist_traj",),
        "metadata_transforms": ("img_metas",),
    }
    captured: dict[str, Any] = {}
    for canonical, names in aliases.items():
        for name in names:
            if name in native_batch:
                path = f"inputs.{canonical}"
                captured[canonical] = (
                    _capture_metadata_transforms(native_batch[name], path=path)
                    if canonical == "metadata_transforms"
                    else capture_plain(native_batch[name], path=path)
                )
                break
    return captured


def run_native_forward_with_capture(
    native_batch: Mapping[str, Any],
    *,
    base_seed: int,
    index: int,
    forward: Any,
) -> tuple[dict[str, Any], int, Any]:
    """Capture adapter input, then reset RNGs immediately before one native call."""

    inputs = capture_native_inputs(native_batch)
    seed = reset_rng_for_sample(base_seed, index)
    return inputs, seed, forward()


def extract_img_bbox(native_result: Any) -> Any:
    """Normalize usual single-sample native result shapes to its ``img_bbox`` value."""

    if isinstance(native_result, Mapping):
        if "img_bbox" in native_result:
            return native_result["img_bbox"]
        if len(native_result) == 1:
            return extract_img_bbox(next(iter(native_result.values())))
    if isinstance(native_result, (list, tuple)) and len(native_result) == 1:
        return extract_img_bbox(native_result[0])
    raise ValueError("native model result must expose one img_bbox result for batch size 1")


def build_artifact(
    *,
    runner_kind: str,
    provenance: Mapping[str, Any],
    seed_policy: Mapping[str, Any],
    backend_flags: Mapping[str, Any],
    dtype_manifest: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    identities = [sample["identity"] for sample in samples]
    validate_ordered_identities(identities)
    artifact = capture_plain(
        {
            "schema_version": SCHEMA_VERSION,
            "runner_kind": runner_kind,
            "provenance": dict(provenance),
            "seed_policy": dict(seed_policy),
            "backend_flags": dict(backend_flags),
            "dtype_manifest": dict(dtype_manifest),
            "samples": list(samples),
        }
    )
    errors = validate_artifact_contract(artifact, expected_runner_kind=runner_kind)
    if errors:
        raise ValueError(errors[0])
    return artifact


def validate_artifact_contract(
    artifact: Mapping[str, Any], *, expected_runner_kind: str | None = None
) -> list[str]:
    """Validate the evidence needed before a parity pass is meaningful."""

    errors: list[str] = []
    runner_kind = artifact.get("runner_kind")
    if expected_runner_kind is not None and runner_kind != expected_runner_kind:
        errors.append(f"{expected_runner_kind} runner_kind is required, got {runner_kind!r}")
        return errors
    if runner_kind not in {"official", "integrated"}:
        errors.append(f"runner_kind must be official or integrated, got {runner_kind!r}")
        return errors
    provenance = artifact.get("provenance")
    if not isinstance(provenance, Mapping):
        errors.append("provenance must be a mapping")
        return errors
    required_provenance = (
        (
            "upstream_repository_root", "upstream_project_root", "config_path",
            "checkpoint_path", "stage1_vlm_dir", "occvae_path", "data_root",
            "native_infos_dir", "vad_infos_dir", "working_dir", "kmeans_root",
            "qwen_overlay", "model_type",
        )
        if runner_kind == "official"
        else ("config_paths", "model_type", "native_model_type")
    )
    for key in required_provenance:
        value = provenance.get(key)
        valid = (
            isinstance(value, str) and bool(value)
            or isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)
        )
        if not valid:
            errors.append(f"required provenance field {key!r} is missing or empty")
    backend = artifact.get("backend_flags")
    if not isinstance(backend, Mapping) or any(key not in backend for key in _EXECUTION_POLICY_KEYS):
        errors.append("execution policy backend_flags schema is incomplete")
    elif (
        not isinstance(backend["device_type"], str) or not backend["device_type"]
        or not isinstance(backend["cuda_available"], bool)
        or not isinstance(backend["autocast_enabled"], bool)
        or not isinstance(backend["model_execution_dtype"], str) or not backend["model_execution_dtype"]
        or any(not isinstance(backend[key], bool) for key in _EXECUTION_POLICY_KEYS[5:])
        or (backend["autocast_enabled"] and not isinstance(backend["autocast_dtype"], str))
        or (not backend["autocast_enabled"] and backend["autocast_dtype"] is not None)
    ):
        errors.append("execution policy backend_flags values are inconsistent")
    seed_policy = artifact.get("seed_policy")
    expected_resets = ["python", "numpy", "torch_cpu", "torch_cuda_all"]
    if (
        not isinstance(seed_policy, Mapping)
        or not isinstance(seed_policy.get("base_seed"), int)
        or isinstance(seed_policy.get("base_seed"), bool)
        or seed_policy.get("per_sample") != "base_seed + sample_index"
        or seed_policy.get("resets") != expected_resets
    ):
        errors.append("seed policy is incomplete or non-deterministic")
        return errors
    manifest = artifact.get("dtype_manifest")
    if not isinstance(manifest, Mapping):
        errors.append("dtype manifest must be a mapping")
        return errors
    entries = manifest.get("entries")
    counts = manifest.get("counts")
    if (
        not isinstance(entries, list)
        or not entries
        or not isinstance(manifest.get("sha256"), str)
        or not isinstance(counts, Mapping)
        or set(counts) != {"parameters", "buffers"}
        or not all(
            isinstance(counts[key], int) and not isinstance(counts[key], bool) and counts[key] >= 0
            for key in counts
        )
        or counts["parameters"] <= 0
        or any(
            not isinstance(entry, Mapping)
            or set(entry) != {"name", "shape", "dtype", "kind"}
            or not isinstance(entry["name"], str) or not entry["name"]
            or not isinstance(entry["shape"], list)
            or not all(
                isinstance(size, int) and not isinstance(size, bool) and size >= 0
                for size in entry["shape"]
            )
            or not isinstance(entry["dtype"], str) or not entry["dtype"]
            or entry["kind"] not in {"parameter", "buffer"}
            for entry in entries
        )
        or [entry["name"] for entry in entries] != sorted(entry["name"] for entry in entries)
        or len({entry["name"] for entry in entries}) != len(entries)
        or counts["parameters"] != sum(entry["kind"] == "parameter" for entry in entries)
        or counts["buffers"] != sum(entry["kind"] == "buffer" for entry in entries)
        or manifest["sha256"] != hashlib.sha256(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    ):
        errors.append("dtype manifest entries, counts, or hash are incomplete")
        return errors
    samples = artifact.get("samples")
    if not isinstance(samples, list) or not samples:
        errors.append("artifact requires one or more samples")
        return errors
    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            errors.append(f"sample[{index}] must be a mapping")
            continue
        if sample.get("seed") != derive_sample_seed(int(seed_policy["base_seed"]), index):
            errors.append(f"sample[{index}] seed does not match the declared seed policy")
        camera_order = sample.get("camera_order")
        if not isinstance(camera_order, list) or not camera_order or not all(isinstance(name, str) and name for name in camera_order):
            errors.append(f"sample[{index}] camera order must be present and non-empty")
        inputs = sample.get("inputs")
        if not isinstance(inputs, Mapping):
            errors.append(f"sample[{index}] inputs must be a mapping")
        else:
            for key in _REQUIRED_NATIVE_INPUTS:
                if key not in inputs or not _is_valid_native_input(key, inputs.get(key)):
                    errors.append(f"sample[{index}] required native input {key!r} is missing or invalid")
        outputs = sample.get("outputs")
        img_bbox = outputs.get("img_bbox") if isinstance(outputs, Mapping) else None
        if not isinstance(img_bbox, Mapping):
            errors.append(f"sample[{index}] required output img_bbox is missing")
        else:
            for family, groups in _REQUIRED_OUTPUT_FAMILIES.items():
                for keys in groups:
                    if not any(key in img_bbox and _is_tensor_evidence(img_bbox[key]) for key in keys):
                        errors.append(
                            f"sample[{index}] required output {family} field {keys!r} is missing"
                        )
            if not _has_coherent_map_triplet(img_bbox):
                errors.append(
                    f"sample[{index}] required output must use one coherent map output triplet"
                )
    return errors


def _is_tensor_evidence(value: Any) -> bool:
    """A captured tensor is evidence even when its legitimate length is zero."""

    return isinstance(value, torch.Tensor)


def _is_tensor_list_evidence(value: Any) -> bool:
    """Upstream map vectors are captured as a non-empty list of tensors."""

    return isinstance(value, list) and bool(value) and all(_is_tensor_evidence(item) for item in value)


def _is_valid_native_input(key: str, value: Any) -> bool:
    if key in _TENSOR_NATIVE_INPUTS:
        return _is_tensor_evidence(value)
    if key == "history_trajectory":
        return _is_tensor_evidence(value) or _is_tensor_list_evidence(value)
    return isinstance(value, (Mapping, list)) and _has_evidence(value)


def _has_coherent_map_triplet(img_bbox: Mapping[str, Any]) -> bool:
    canonical, upstream = _MAP_OUTPUT_TRIPLETS
    present = [tuple(key in img_bbox for key in triplet) for triplet in (canonical, upstream)]
    if present.count((True, True, True)) != 1 or any(
        any(values) and values != (True, True, True) for values in present
    ):
        return False
    if present[0] == (True, True, True):
        return all(_is_tensor_evidence(img_bbox[key]) for key in canonical)
    return (
        _is_tensor_list_evidence(img_bbox["vectors"])
        and _is_tensor_evidence(img_bbox["scores"])
        and _is_tensor_evidence(img_bbox["labels"])
    )


def _has_evidence(value: Any) -> bool:
    """Require a real captured value while preserving valid empty tensor outputs."""

    if isinstance(value, torch.Tensor):
        return True
    if value is None:
        return False
    if isinstance(value, Mapping):
        return bool(value) and all(_has_evidence(item) for item in value.values())
    if isinstance(value, list):
        return bool(value) and all(_has_evidence(item) for item in value)
    return True


def write_tensor_artifact(destination: str | Path, artifact: Mapping[str, Any]) -> Path:
    destination = Path(destination)
    captured = capture_plain(artifact, path="artifact")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(captured, destination)
    return destination


def write_artifact_bundle(output_root: str | Path, artifact: Mapping[str, Any]) -> tuple[Path, Path]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    tensor_path = write_tensor_artifact(root / "parity_tensors.pt", artifact)
    artifact_sha256 = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    sidecar = {
        key: artifact[key]
        for key in (
            "schema_version",
            "runner_kind",
            "provenance",
            "seed_policy",
            "backend_flags",
            "dtype_manifest",
        )
    }
    sidecar["samples"] = [
        {
            "identity": sample["identity"],
            "seed": sample.get("seed"),
            "raw_timestamp": sample.get("raw_timestamp"),
            "camera_order": sample.get("camera_order"),
            "inputs": summarize_plain(sample["inputs"]),
            "outputs": summarize_plain(sample["outputs"]),
        }
        for sample in artifact["samples"]
    ]
    sidecar["tensor_artifact"] = tensor_path.name
    sidecar["artifact_sha256"] = artifact_sha256
    json_path = root / "parity_summary.json"
    json_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    return tensor_path, json_path


def _flatten(value: Any, *, path: str, output: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        if not value:
            output[path] = _EMPTY_MAPPING
            return
        for key in sorted(value):
            _flatten(value[key], path=_field_path(path, key), output=output)
    elif isinstance(value, list):
        if not value:
            output[path] = _EMPTY_SEQUENCE
            return
        for index, item in enumerate(value):
            _flatten(item, path=_field_path(path, index), output=output)
    else:
        output[path] = value


def _compare_value(official: Any, integrated: Any, *, atol: float, rtol: float) -> dict[str, Any]:
    result: dict[str, Any] = {"shape_equal": None, "dtype_equal": None, "finite": None, "exact_equal": False, "max_abs_error": None, "mean_abs_error": None}
    if isinstance(official, torch.Tensor) and isinstance(integrated, torch.Tensor):
        result["shape_equal"] = list(official.shape) == list(integrated.shape)
        result["dtype_equal"] = official.dtype == integrated.dtype
        if not result["shape_equal"] or not result["dtype_equal"]:
            return result
        supports_finite = official.is_floating_point() or official.is_complex()
        finite_official = bool(torch.isfinite(official).all().item()) if supports_finite else True
        finite_integrated = bool(torch.isfinite(integrated).all().item()) if supports_finite else True
        result["finite"] = {"official": finite_official, "integrated": finite_integrated}
        if not (finite_official and finite_integrated):
            return result
        result["exact_equal"] = bool(torch.equal(official, integrated))
        if official.is_floating_point() or official.is_complex():
            delta = (official - integrated).abs().float()
            result["max_abs_error"] = float(delta.max().item()) if delta.numel() else 0.0
            result["mean_abs_error"] = float(delta.mean().item()) if delta.numel() else 0.0
            result["numeric_equal"] = bool(torch.allclose(official, integrated, atol=atol, rtol=rtol, equal_nan=False))
        else:
            result["numeric_equal"] = result["exact_equal"]
        return result
    if type(official) is not type(integrated):
        return result
    result["exact_equal"] = official == integrated
    result["numeric_equal"] = result["exact_equal"]
    return result


def compare_artifacts(
    official: Mapping[str, Any], integrated: Mapping[str, Any], *, atol: float = 0.0, rtol: float = 0.0
) -> dict[str, Any]:
    """Compare compatible plain artifacts and return only strict contract statuses."""

    if atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be non-negative")
    result: dict[str, Any] = {"status": "FAIL", "atol": atol, "rtol": rtol, "fields": {}, "missing_fields": [], "extra_fields": [], "errors": []}
    for label, artifact in (("official", official), ("integrated", integrated)):
        if artifact.get("schema_version") != SCHEMA_VERSION:
            result["errors"].append(f"{label} schema_version is incompatible")
    if result["errors"]:
        return result
    for label, artifact in (("official", official), ("integrated", integrated)):
        errors = validate_artifact_contract(artifact, expected_runner_kind=label)
        if errors:
            result["errors"].append(errors[0])
            return result
    official_backend = official.get("backend_flags", {})
    integrated_backend = integrated.get("backend_flags", {})
    if official.get("seed_policy") != integrated.get("seed_policy") or any(
        official_backend.get(key) != integrated_backend.get(key)
        for key in _EXECUTION_POLICY_KEYS
    ):
        result["errors"].append("execution policy differs between official and integrated artifacts")
        return result
    official_samples = official.get("samples", [])
    integrated_samples = integrated.get("samples", [])
    official_identities = [sample.get("identity", {}) for sample in official_samples]
    integrated_identities = [sample.get("identity", {}) for sample in integrated_samples]
    try:
        validate_ordered_identities(official_identities)
        validate_ordered_identities(integrated_identities)
    except ValueError as exc:
        result["errors"].append(str(exc))
        return result
    if official_identities != integrated_identities:
        result["errors"].append("ordered sample identities differ")
        return result
    for index, (official_sample, integrated_sample) in enumerate(
        zip(official_samples, integrated_samples, strict=True)
    ):
        official_order = official_sample.get("camera_order")
        integrated_order = integrated_sample.get("camera_order")
        if (
            official_order is not None
            and integrated_order is not None
            and official_order != integrated_order
        ):
            result["errors"].append(
                f"sample[{index}] camera order differs between official and integrated artifacts"
            )
            return result
        if official_sample.get("seed") != integrated_sample.get("seed"):
            result["errors"].append(
                f"sample[{index}] seed differs between official and integrated artifacts"
            )
            return result
    if official.get("dtype_manifest", {}).get("sha256") != integrated.get("dtype_manifest", {}).get("sha256"):
        result["errors"].append("dtype manifests are incompatible")
        return result
    left: dict[str, Any] = {}
    right: dict[str, Any] = {}
    for index, sample in enumerate(official_samples):
        for section in ("inputs", "outputs"):
            _flatten(sample.get(section, {}), path=f"samples[{index}].{section}", output=left)
    for index, sample in enumerate(integrated_samples):
        for section in ("inputs", "outputs"):
            _flatten(sample.get(section, {}), path=f"samples[{index}].{section}", output=right)
    result["missing_fields"] = sorted(set(left) - set(right))
    result["extra_fields"] = sorted(set(right) - set(left))
    exact = not result["missing_fields"] and not result["extra_fields"]
    numeric = exact
    for path in sorted(set(left) & set(right)):
        field = _compare_value(left[path], right[path], atol=atol, rtol=rtol)
        result["fields"][path] = field
        exact = exact and field["exact_equal"]
        numeric = numeric and bool(field.get("numeric_equal")) and field["shape_equal"] is not False and field["dtype_equal"] is not False
    if exact:
        result["status"] = "EXACT_PASS"
    elif numeric:
        result["status"] = "NUMERIC_PASS"
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two trusted ``parity_tensors.pt`` artifacts from the command line."""

    parser = argparse.ArgumentParser(description="Compare UniDriveVLA strict parity artifacts")
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--integrated", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args(argv)
    official = torch.load(args.official, map_location="cpu", weights_only=True)
    integrated = torch.load(args.integrated, map_location="cpu", weights_only=True)
    result = compare_artifacts(official, integrated, atol=args.atol, rtol=args.rtol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] != "FAIL" else 1


__all__ = [
    "SCHEMA_VERSION", "CaptureError", "build_artifact", "build_dtype_manifest", "capture_native_inputs",
    "capture_plain", "compare_artifacts", "derive_sample_seed", "extract_identity", "extract_img_bbox",
    "extract_camera_order", "extract_official_identity", "iter_scene_prefix",
    "reset_rng_for_sample", "summarize_plain", "tensor_metadata", "validate_ordered_identities",
    "run_native_forward_with_capture", "validate_artifact_contract", "write_artifact_bundle", "write_tensor_artifact",
]


if __name__ == "__main__":
    raise SystemExit(main())
