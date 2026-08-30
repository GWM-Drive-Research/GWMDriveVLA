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
import math
from pathlib import Path
import random
import subprocess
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
    "matmul_precision", "torch_version", "cuda_version", "cudnn_version",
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


def _json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    """Return a content and stat identity for one required immutable asset."""

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"asset must be an existing file: {resolved}")
    stat = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(resolved), "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns), "sha256": digest.hexdigest(),
    }


def tree_identity(path: str | Path) -> dict[str, Any]:
    """Return a deterministic recursive file list without copying asset contents."""

    resolved = Path(path).resolve()
    if resolved.is_file():
        entry = file_identity(resolved)
        entry["path"] = resolved.name
        files = [entry]
    elif resolved.is_dir():
        files = []
        for child in sorted(
            candidate for candidate in resolved.rglob("*")
            if candidate.is_file()
            and "__pycache__" not in candidate.parts
            and candidate.suffix != ".pyc"
        ):
            entry = file_identity(child)
            entry["path"] = child.relative_to(resolved).as_posix()
            files.append(entry)
    else:
        raise FileNotFoundError(f"asset tree must exist: {resolved}")
    if not files:
        raise ValueError(f"asset tree must contain at least one file: {resolved}")
    content_entries = [
        {key: entry[key] for key in ("path", "size_bytes", "sha256")}
        for entry in files
    ]
    return {"path": str(resolved), "files": files, "sha256": _json_digest(content_entries)}


def source_tree_summary(path: str | Path) -> dict[str, Any]:
    """Record source provenance while allowing different checkout locations."""

    resolved = Path(path).resolve()
    tree = tree_identity(resolved)
    commit = "unknown"
    dirty = True
    try:
        commit = subprocess.run(
            ["git", "-C", str(resolved), "rev-parse", "HEAD"],
            capture_output=True, check=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(resolved), "status", "--porcelain"],
            capture_output=True, check=True, text=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"path": str(resolved), "git_commit": commit, "git_dirty": dirty, "tree_sha256": tree["sha256"]}


def state_dict_manifest(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Summarize checkpoint/model structure without copying tensor values."""

    entries = [
        {"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "numel": int(value.numel())}
        for name, value in state.items() if isinstance(name, str) and isinstance(value, torch.Tensor)
    ]
    entries.sort(key=lambda entry: entry["name"])
    if len(entries) != len(state):
        raise TypeError("state manifest requires string tensor entries only")
    return {
        "entries": entries, "sha256": _json_digest(entries),
        "counts": {"entries": len(entries), "numel": sum(entry["numel"] for entry in entries)},
    }


def _normalized_checkpoint_state(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Match the published loader's harmless wrapper-prefix normalization."""

    normalized: dict[str, torch.Tensor] = {}
    for source_name, value in state.items():
        name = source_name
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    changed = True
                    break
        if name in normalized:
            raise ValueError(
                f"checkpoint prefix normalization collision for {name!r}"
            )
        normalized[name] = value
    return normalized


def checkpoint_load_evidence(
    model: torch.nn.Module, checkpoint_state: Mapping[str, torch.Tensor], *, source: Mapping[str, Any]
) -> dict[str, Any]:
    """Report checkpoint/model structural compatibility without cloning model values."""

    model_state = model.state_dict()
    checkpoint = _normalized_checkpoint_state(checkpoint_state)
    matched = 0
    mismatched = 0
    for name, value in checkpoint.items():
        target = model_state.get(name)
        if isinstance(target, torch.Tensor) and isinstance(value, torch.Tensor):
            if tuple(target.shape) == tuple(value.shape):
                matched += 1
            else:
                mismatched += 1
    return {
        "role": "released_stage3_overlay", "source": dict(source), "matched": matched,
        "missing": sum(name not in checkpoint for name in model_state),
        "unexpected": sum(name not in model_state for name in checkpoint),
        "mismatched_shape": mismatched, "manifest": state_dict_manifest(checkpoint),
    }


def checkpoint_load_evidence_from_report(
    report: Mapping[str, Any], *, source: Mapping[str, Any]
) -> dict[str, Any]:
    """Make a safe artifact copy of the model's first-load observability report."""

    required = {"role", "matched", "missing", "unexpected", "mismatched_shape", "manifest"}
    if not isinstance(report, Mapping) or set(report) != required:
        raise ValueError("native model did not retain a complete checkpoint load report")
    return capture_plain(
        {"source": dict(source), **dict(report)}, path="checkpoint_load"
    )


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


def reset_rng_for_construction(base_seed: int) -> int:
    """Set the same deterministic RNG set before either runner builds its model."""

    return reset_rng_for_sample(base_seed, 0)


def runtime_execution_evidence(
    *, device: torch.device, model_execution_dtype: str
) -> dict[str, Any]:
    """Snapshot actual autograd/autocast state from inside a native forward context."""

    try:
        autocast_enabled = bool(torch.is_autocast_enabled(device.type))
    except TypeError:
        autocast_enabled = bool(torch.is_autocast_enabled())
    autocast_dtype = None
    if autocast_enabled:
        try:
            autocast_dtype = str(torch.get_autocast_dtype(device.type))
        except AttributeError:
            autocast_dtype = str(torch.get_autocast_gpu_dtype()) if device.type == "cuda" else str(torch.get_autocast_cpu_dtype())
    return {
        "grad_enabled": bool(torch.is_grad_enabled()),
        "inference_mode_enabled": bool(torch.is_inference_mode_enabled()),
        "autocast_enabled": autocast_enabled, "autocast_dtype": autocast_dtype,
        "device_type": device.type, "model_execution_dtype": model_execution_dtype,
    }


def validate_ordered_identities(
    identities: Sequence[Mapping[str, Any]], *, minimum_samples: int = 2
) -> None:
    """Require a contiguous scene prefix, using token links before cadence fallback."""

    if len(identities) < minimum_samples:
        raise ValueError(f"strict parity requires at least {minimum_samples} samples")
    first_scene: str | None = None
    previous_timestamp: float | None = None
    previous_token: str | None = None
    previous_next: str | None = None
    seen_tokens: set[str] = set()
    link_evidence = any(
        identity.get(key) not in (None, "")
        for identity in identities
        for key in ("prev_token", "next_token")
    )
    for index, identity in enumerate(identities):
        for key in ("sample_token", "scene_token", "timestamp", "prev_token", "next_token"):
            if identity.get(key) in (None, ""):
                if key in {"prev_token", "next_token"}:
                    continue
                raise ValueError(f"sample[{index}].{key} is required")
        scene = str(identity["scene_token"])
        token = str(identity["sample_token"])
        if token in seen_tokens:
            raise ValueError(f"sample[{index}].sample_token is duplicated: {token!r}")
        seen_tokens.add(token)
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
        if index == 0:
            if str(identity.get("prev_token", "")) != "":
                raise ValueError("first frame must have an empty prev_token")
        else:
            delta = timestamp - float(previous_timestamp)
            if link_evidence:
                if (
                    str(identity.get("prev_token", "")) != previous_token
                    or previous_next != token
                ):
                    raise ValueError("sample token chain is not contiguous")
            elif not 0.4 <= delta <= 0.6:
                raise ValueError(
                    "samples without temporal tokens must advance within the 0.4-0.6 second fallback window"
                )
        previous_timestamp = timestamp
        previous_token = token
        previous_next = str(identity.get("next_token", ""))


def extract_identity(
    native_batch: Mapping[str, Any], *, temporal_identity: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    metas = native_batch.get("img_metas")
    while isinstance(metas, (list, tuple)) and len(metas) == 1:
        metas = metas[0]
    meta = metas[0] if isinstance(metas, (list, tuple)) and metas else metas
    if not isinstance(meta, Mapping):
        raise ValueError("native batch requires img_metas[0] to identify a parity sample")
    timestamp = meta.get("timestamp")
    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("native batch img_metas timestamp must be numeric") from exc
    if abs(timestamp) > 1e4:
        timestamp /= 1e6
    identity = {
        "sample_token": meta.get("sample_token", meta.get("token", meta.get("sample_idx"))),
        "scene_token": meta.get("scene_token", meta.get("scene_id")),
        "timestamp": timestamp,
        "prev_token": meta.get("prev_token", meta.get("prev", meta.get("prev_idx", ""))),
        "next_token": meta.get("next_token", meta.get("next", meta.get("next_idx", ""))),
    }
    if temporal_identity is not None:
        if not isinstance(temporal_identity, Mapping):
            raise ValueError("temporal identity fallback must be a mapping")
        for key in ("sample_token", "scene_token"):
            expected = temporal_identity.get(key)
            if expected not in (None, "") and str(identity[key]) != str(expected):
                raise ValueError(f"native img_metas {key} differs from selected raw identity")
        expected_timestamp = temporal_identity.get("timestamp")
        if expected_timestamp is not None and not math.isclose(
            float(identity["timestamp"]), float(expected_timestamp), abs_tol=1e-6
        ):
            raise ValueError("native img_metas timestamp differs from selected raw identity")
        for key in ("prev_token", "next_token"):
            if identity[key] in (None, ""):
                identity[key] = temporal_identity.get(key, "")
    validate_ordered_identities([identity], minimum_samples=1)
    return identity


def extract_official_identity(
    data_info: Mapping[str, Any], native_batch: Mapping[str, Any],
    *, temporal_record: Mapping[str, Any] | None = None,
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
    temporal_record = temporal_record or {}
    if not isinstance(temporal_record, Mapping):
        raise ValueError("official temporal record must be a mapping")
    record_token = temporal_record.get("token", temporal_record.get("sample_token"))
    if record_token not in (None, "") and str(record_token) != str(data_info.get("token", data_info.get("sample_token"))):
        raise ValueError("official temporal record token differs from data_infos")
    record_scene = temporal_record.get("scene_token", temporal_record.get("scene_id"))
    data_scene = data_info.get("scene_token", data_info.get("scene_id"))
    if record_scene not in (None, "") and data_scene not in (None, "") and str(record_scene) != str(data_scene):
        raise ValueError("official temporal record scene differs from data_infos")
    record_timestamp = temporal_record.get("timestamp")
    if record_timestamp is not None:
        try:
            normalized_record_timestamp = float(record_timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("official temporal record timestamp must be numeric") from exc
        if abs(normalized_record_timestamp) > 1e4:
            normalized_record_timestamp /= 1e6
        if not math.isclose(timestamp, normalized_record_timestamp, abs_tol=1e-6):
            raise ValueError("official temporal record timestamp differs from data_infos")
    identity = {
        "sample_token": data_info.get("token", data_info.get("sample_token")),
        "scene_token": data_scene if data_scene not in (None, "") else record_scene,
        "timestamp": timestamp,
        "prev_token": temporal_record.get("prev", temporal_record.get("prev_idx", data_info.get("prev", data_info.get("prev_idx", "")))),
        "next_token": temporal_record.get("next", temporal_record.get("next_idx", data_info.get("next", data_info.get("next_idx", "")))),
    }
    validate_ordered_identities([identity], minimum_samples=1)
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
                candidate = float(value)
                if abs(candidate) > 1e4:
                    candidate /= 1e6
                if not math.isclose(candidate, float(identity[key]), abs_tol=1e-6):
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
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2 for strict temporal parity")
    identities: list[Mapping[str, Any]] = []
    for index, item in enumerate(items):
        identity = identity_for(item, index)
        if str(identity.get("scene_token")) != scene_token:
            continue
        identities.append(identity)
        validate_ordered_identities(identities, minimum_samples=1)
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
    checkpoint_load: Mapping[str, Any],
    temporal_policy: Mapping[str, Any],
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
            "checkpoint_load": dict(checkpoint_load),
            "temporal_policy": dict(temporal_policy),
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
            "qwen_overlay", "model_type", "assets", "source",
        )
        if runner_kind == "official"
        else ("config_paths", "model_type", "native_model_type", "assets", "source")
    )
    for key in required_provenance:
        value = provenance.get(key)
        valid = (
            isinstance(value, str) and bool(value)
            or isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)
            or key in {"assets", "source"} and isinstance(value, Mapping)
        )
        if not valid:
            errors.append(f"required provenance field {key!r} is missing or empty")
    errors.extend(_validate_provenance_evidence(provenance))
    backend = artifact.get("backend_flags")
    if not isinstance(backend, Mapping) or any(key not in backend for key in _EXECUTION_POLICY_KEYS):
        errors.append("execution policy backend_flags schema is incomplete")
    elif (
        not isinstance(backend["device_type"], str) or not backend["device_type"]
        or not isinstance(backend["cuda_available"], bool)
        or (backend["device_type"] == "cuda" and backend["cuda_available"] is not True)
        or backend["device_type"] not in {"cpu", "cuda", "mps", "xpu"}
        or not isinstance(backend["autocast_enabled"], bool)
        or not isinstance(backend["model_execution_dtype"], str) or not backend["model_execution_dtype"]
        or any(not isinstance(backend[key], bool) for key in _EXECUTION_POLICY_KEYS[5:9])
        or (backend["autocast_enabled"] and not isinstance(backend["autocast_dtype"], str))
        or (not backend["autocast_enabled"] and backend["autocast_dtype"] is not None)
        or backend["matmul_precision"] not in {"highest", "high", "medium"}
        or not isinstance(backend["torch_version"], str) or not backend["torch_version"]
        or backend["cuda_version"] is not None and not isinstance(backend["cuda_version"], str)
        or backend["cudnn_version"] is not None and not isinstance(backend["cudnn_version"], int)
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
        or seed_policy.get("event_order") != ["before_model_construction", "before_sample_forward"]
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
    checkpoint_errors = _validate_checkpoint_load(artifact.get("checkpoint_load"))
    if checkpoint_errors:
        errors.extend(checkpoint_errors)
        return errors
    temporal_policy = artifact.get("temporal_policy")
    if (
        not isinstance(temporal_policy, Mapping)
        or temporal_policy.get("initial_state") != "fresh_model_before_first_forward"
        or temporal_policy.get("first_frame") != "reset"
        or temporal_policy.get("subsequent_frames") != "carry"
        or not isinstance(temporal_policy.get("interval_seconds"), (int, float))
        or not math.isclose(float(temporal_policy["interval_seconds"]), 0.5, abs_tol=1e-6)
    ):
        errors.append("temporal policy is incomplete")
        return errors
    samples = artifact.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        errors.append("strict parity requires at least two samples")
        return errors
    try:
        validate_ordered_identities([sample.get("identity", {}) for sample in samples])
    except ValueError as exc:
        errors.append(str(exc))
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
        expected_temporal = "reset" if index == 0 else "carry"
        if sample.get("temporal_state") != expected_temporal:
            errors.append(f"sample[{index}] temporal state must be {expected_temporal!r}")
        execution_error = _validate_execution(sample.get("execution"), backend)
        if execution_error:
            errors.append(f"sample[{index}] execution evidence {execution_error}")
        inputs = sample.get("inputs")
        if not isinstance(inputs, Mapping):
            errors.append(f"sample[{index}] inputs must be a mapping")
        else:
            input_error = _validate_native_input_shapes(inputs, camera_order)
            if input_error:
                errors.append(f"sample[{index}] required native input {input_error}")
        outputs = sample.get("outputs")
        img_bbox = outputs.get("img_bbox") if isinstance(outputs, Mapping) else None
        if not isinstance(img_bbox, Mapping):
            errors.append(f"sample[{index}] required output img_bbox is missing")
        else:
            output_error = _validate_output_shapes(img_bbox)
            if output_error:
                errors.append(f"sample[{index}] required output {output_error}")
    return errors


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value.lower())


def _valid_file_identity(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and isinstance(value.get("path"), str) and bool(value["path"])
        and isinstance(value.get("size_bytes"), int) and not isinstance(value["size_bytes"], bool) and value["size_bytes"] >= 0
        and isinstance(value.get("mtime_ns"), int) and not isinstance(value["mtime_ns"], bool) and value["mtime_ns"] >= 0
        and _is_sha256(value.get("sha256"))
    )


def _valid_tree_identity(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and isinstance(value.get("path"), str) and bool(value["path"])
        and isinstance(value.get("files"), list) and bool(value["files"])
        and all(isinstance(entry, Mapping) and _valid_file_identity(entry) for entry in value["files"])
        and len(value["files"]) == len({entry["path"] for entry in value["files"] if isinstance(entry, Mapping)})
        and _is_sha256(value.get("sha256"))
    )


def _validate_provenance_evidence(provenance: Mapping[str, Any]) -> list[str]:
    assets = provenance.get("assets")
    if not isinstance(assets, Mapping):
        return ["provenance assets are missing"]
    for key in ("stage3_checkpoint", "occvae", "native_infos", "vad_infos", "native_config"):
        if not _valid_file_identity(assets.get(key)):
            return [f"provenance asset identity {key!r} is incomplete"]
    anchors = assets.get("anchors")
    if not isinstance(anchors, Mapping) or any(
        not _valid_file_identity(anchors.get(key)) for key in ("detection", "map", "motion")
    ):
        return ["provenance asset identity anchors is incomplete"]
    for key in ("stage1_vlm", "qwen_overlay", "native_source_tree"):
        if not _valid_tree_identity(assets.get(key)):
            return [f"provenance asset tree {key!r} is incomplete"]
    source = provenance.get("source")
    if (
        not isinstance(source, Mapping)
        or not isinstance(source.get("path"), str) or not source["path"]
        or not isinstance(source.get("git_commit"), str) or not source["git_commit"]
        or not isinstance(source.get("git_dirty"), bool)
        or not _is_sha256(source.get("tree_sha256"))
    ):
        return ["provenance source summary is incomplete"]
    return []


def _validate_checkpoint_load(value: Any) -> list[str]:
    if (
        not isinstance(value, Mapping)
        or value.get("role") != "released_stage3_overlay"
        or not _valid_file_identity(value.get("source"))
    ):
        return ["checkpoint load evidence is missing"]
    if any(
        not isinstance(value.get(key), int) or isinstance(value.get(key), bool) or value[key] < 0
        for key in ("matched", "missing", "unexpected", "mismatched_shape")
    ):
        return ["checkpoint load counts are invalid"]
    if value["matched"] <= 0:
        return ["checkpoint load must contain matched parameters"]
    manifest = value.get("manifest")
    if not isinstance(manifest, Mapping):
        return ["checkpoint load manifest is missing"]
    entries = manifest.get("entries")
    counts = manifest.get("counts")
    if (
        not isinstance(entries, list) or not entries
        or not isinstance(counts, Mapping) or set(counts) != {"entries", "numel"}
        or not all(isinstance(counts[key], int) and not isinstance(counts[key], bool) and counts[key] >= 0 for key in counts)
        or any(
            not isinstance(entry, Mapping) or set(entry) != {"name", "shape", "dtype", "numel"}
            or not isinstance(entry["name"], str) or not entry["name"]
            or not isinstance(entry["shape"], list) or not all(isinstance(size, int) and size >= 0 for size in entry["shape"])
            or not isinstance(entry["dtype"], str) or not entry["dtype"]
            or not isinstance(entry["numel"], int) or entry["numel"] < 0
            for entry in entries
        )
        or [entry["name"] for entry in entries] != sorted(entry["name"] for entry in entries)
        or len({entry["name"] for entry in entries}) != len(entries)
        or counts["entries"] != len(entries)
        or counts["numel"] != sum(entry["numel"] for entry in entries)
        or manifest.get("sha256") != _json_digest(entries)
    ):
        return ["checkpoint load manifest is incomplete"]
    return []


def _validate_execution(value: Any, backend: Mapping[str, Any]) -> str | None:
    if not isinstance(value, Mapping):
        return "is missing"
    required = {"grad_enabled", "inference_mode_enabled", "autocast_enabled", "autocast_dtype", "device_type", "model_execution_dtype"}
    if set(value) != required:
        return "schema is incomplete"
    if value["grad_enabled"] is not False or value["inference_mode_enabled"] is not False:
        return "must record no-grad execution"
    if (
        value["autocast_enabled"] != backend["autocast_enabled"]
        or value["autocast_dtype"] != backend["autocast_dtype"]
        or value["device_type"] != backend["device_type"]
        or value["model_execution_dtype"] != backend["model_execution_dtype"]
    ):
        return "does not match backend policy"
    return None


def _unbatch_tensor(value: Any, *, rank: int) -> torch.Tensor | None:
    if not isinstance(value, torch.Tensor):
        return None
    if value.ndim == rank:
        return value
    if value.ndim == rank + 1 and value.shape[0] == 1:
        return value[0]
    return None


def _is_finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all().item()) if value.is_floating_point() or value.is_complex() else True


def _validate_native_input_shapes(inputs: Mapping[str, Any], camera_order: Any) -> str | None:
    missing = [key for key in _REQUIRED_NATIVE_INPUTS if key not in inputs]
    if missing:
        return f"{missing[0]!r} is missing"
    views = len(camera_order) if isinstance(camera_order, list) else 0
    image = inputs["image"]
    if not isinstance(image, torch.Tensor) or image.ndim != 5 or image.shape[0] != 1 or image.shape[1] != views or any(size <= 0 for size in image.shape[2:]):
        return "'image' must have non-empty shape [1, V, C, H, W] matching camera_order"
    projection = inputs["projection_matrix"]
    if not isinstance(projection, torch.Tensor) or tuple(projection.shape) != (1, views, 4, 4):
        return "'projection_matrix' must have shape [1, V, 4, 4]"
    image_size = inputs["image_size"]
    if not isinstance(image_size, torch.Tensor) or tuple(image_size.shape) != (1, views, 2):
        return "'image_size' must have shape [1, V, 2]"
    timestamp = inputs["timestamp"]
    if not isinstance(timestamp, torch.Tensor) or timestamp.numel() != 1 or not _is_finite_tensor(timestamp):
        return "'timestamp' must be one finite tensor value"
    for key in ("ego_status", "command"):
        value = inputs[key]
        if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != 1 or value.numel() == 0:
            return f"{key!r} must be a non-empty batch-one tensor"
    history = inputs["history_trajectory"]
    if isinstance(history, list):
        history = history[0] if len(history) == 1 else None
    if not isinstance(history, torch.Tensor):
        return "'history_trajectory' must be a tensor or one-tensor list"
    history = _unbatch_tensor(history, rank=2)
    if history is None or history.shape[0] < 4 or history.shape[1] != 2:
        return "'history_trajectory' must represent at least [1, 4, 2]"
    metadata = inputs["metadata_transforms"]
    if not isinstance(metadata, (Mapping, list)) or not _has_evidence(metadata):
        return "'metadata_transforms' is missing or invalid"
    return None


def _validate_output_shapes(img_bbox: Mapping[str, Any]) -> str | None:
    planning_key = "final_planning" if "final_planning" in img_bbox else "planning"
    planning = _unbatch_tensor(img_bbox.get(planning_key), rank=2)
    if planning is None or planning.shape[0] <= 0 or planning.shape[1] < 2:
        return f"{planning_key!r} must be non-empty with trailing dimension >= 2"
    boxes = _unbatch_tensor(img_bbox.get("boxes_3d"), rank=2)
    scores = _unbatch_tensor(img_bbox.get("scores_3d"), rank=1)
    labels = _unbatch_tensor(img_bbox.get("labels_3d"), rank=1)
    if boxes is None or boxes.shape[1] < 7:
        return "'boxes_3d' must have shape [N, D>=7]"
    if scores is None or labels is None or not (boxes.shape[0] == scores.shape[0] == labels.shape[0]):
        return "'scores_3d'/'labels_3d' cardinality must match boxes_3d"
    canonical, upstream = _MAP_OUTPUT_TRIPLETS
    has_canonical = all(key in img_bbox for key in canonical)
    has_upstream = all(key in img_bbox for key in upstream)
    canonical_partial = any(key in img_bbox for key in canonical) and not has_canonical
    upstream_partial = any(key in img_bbox for key in upstream) and not has_upstream
    if has_canonical == has_upstream or canonical_partial or upstream_partial:
        return "must use one coherent map output triplet"
    if has_canonical:
        vectors = _unbatch_tensor(img_bbox["map_pts_3d"], rank=3)
        map_scores = _unbatch_tensor(img_bbox["map_scores_3d"], rank=1)
        map_labels = _unbatch_tensor(img_bbox["map_labels_3d"], rank=1)
        score_key, label_key = "map_scores_3d", "map_labels_3d"
        if vectors is None or vectors.shape[1] <= 0 or vectors.shape[2] != 2:
            return "'map_pts_3d' must have shape [N, P, 2]"
    else:
        vectors = img_bbox["vectors"]
        map_scores = _unbatch_tensor(img_bbox["scores"], rank=1)
        map_labels = _unbatch_tensor(img_bbox["labels"], rank=1)
        score_key, label_key = "scores", "labels"
        if not isinstance(vectors, list) or any(
            not isinstance(vector, torch.Tensor) or vector.ndim != 2 or vector.shape[1] != 2
            for vector in vectors
        ):
            return "'vectors' must be a list of [P, 2] tensors"
    if map_scores is None:
        return f"{score_key!r} must be a rank-one map score tensor"
    if map_labels is None:
        return f"{label_key!r} must be a rank-one map label tensor"
    if len(vectors) != map_scores.shape[0]:
        return f"{score_key!r} cardinality must match map vectors"
    if len(vectors) != map_labels.shape[0]:
        return f"{label_key!r} cardinality must match map vectors"
    trajectories = _unbatch_tensor(img_bbox.get("trajs_3d"), rank=4)
    trajectory_scores = _unbatch_tensor(img_bbox.get("traj_scores", img_bbox.get("trajs_score")), rank=2)
    if trajectories is None or trajectories.shape[1] <= 0 or trajectories.shape[2] <= 0 or trajectories.shape[3] != 2:
        return "'trajs_3d' must have shape [N, M, T, 2]"
    if trajectory_scores is None or tuple(trajectory_scores.shape) != tuple(trajectories.shape[:2]):
        return "'traj_scores' must have shape [N, M]"
    if trajectories.shape[0] != boxes.shape[0]:
        return "'trajs_3d' agent cardinality must match boxes_3d"
    return None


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
            "checkpoint_load",
            "temporal_policy",
        )
    }
    sidecar["samples"] = [
        {
            "identity": sample["identity"],
            "seed": sample.get("seed"),
            "raw_timestamp": sample.get("raw_timestamp"),
            "camera_order": sample.get("camera_order"),
            "temporal_state": sample.get("temporal_state"),
            "execution": sample.get("execution"),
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


def _same_file_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare immutable file identities without conflating source checkout paths."""

    return all(
        left.get(key) == right.get(key)
        for key in ("path", "size_bytes", "mtime_ns", "sha256")
    )


def _same_tree_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Tree roots may differ between upstream and bundled checkouts."""

    def contents(value: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [
            {key: entry.get(key) for key in ("path", "size_bytes", "sha256")}
            for entry in value.get("files", []) if isinstance(entry, Mapping)
        ]

    return left.get("sha256") == right.get("sha256") and contents(left) == contents(right)


def _compare_asset_evidence(official: Mapping[str, Any], integrated: Mapping[str, Any]) -> str | None:
    left = official.get("provenance", {}).get("assets", {})
    right = integrated.get("provenance", {}).get("assets", {})
    for key in ("stage3_checkpoint", "occvae", "native_infos", "vad_infos"):
        if not _same_file_content(left.get(key, {}), right.get(key, {})):
            return f"asset identity differs for {key}"
    for key in ("detection", "map", "motion"):
        if not _same_file_content(
            left.get("anchors", {}).get(key, {}), right.get("anchors", {}).get(key, {})
        ):
            return f"asset identity differs for anchor {key}"
    for key in ("stage1_vlm", "qwen_overlay", "native_source_tree"):
        if not _same_tree_content(left.get(key, {}), right.get(key, {})):
            return f"asset content digest differs for {key}"
    if left.get("native_config", {}).get("sha256") != right.get("native_config", {}).get("sha256"):
        return "asset content digest differs for native_config"
    return None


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
    asset_error = _compare_asset_evidence(official, integrated)
    if asset_error:
        result["errors"].append(asset_error)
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
        if official_sample.get("temporal_state") != integrated_sample.get("temporal_state"):
            result["errors"].append(
                f"sample[{index}] temporal state differs between official and integrated artifacts"
            )
            return result
        if official_sample.get("execution") != integrated_sample.get("execution"):
            result["errors"].append(
                f"sample[{index}] execution evidence differs between official and integrated artifacts"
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
    "checkpoint_load_evidence", "checkpoint_load_evidence_from_report", "file_identity", "tree_identity",
    "source_tree_summary", "reset_rng_for_construction", "reset_rng_for_sample", "runtime_execution_evidence",
    "summarize_plain", "tensor_metadata", "validate_ordered_identities",
    "run_native_forward_with_capture", "validate_artifact_contract", "write_artifact_bundle", "write_tensor_artifact",
]


if __name__ == "__main__":
    raise SystemExit(main())
