from __future__ import annotations

import copy
from enum import Enum
import hashlib
import json
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import scripts.parity.unidrivevla_strict_parity as parity
import scripts.parity.verify_unidrivevla_integrated_weight as integrated_runner_module
import scripts.parity.verify_unidrivevla_official_weight as official_runner_module

import numpy as np
import pytest
import torch

from scripts.parity.unidrivevla_strict_parity import (
    SCHEMA_VERSION,
    CaptureError,
    build_dtype_manifest,
    capture_native_inputs,
    capture_plain,
    compare_artifacts,
    derive_sample_seed,
    extract_official_identity,
    iter_scene_prefix,
    reset_rng_for_sample,
    run_native_forward_with_capture,
    validate_artifact_contract,
    validate_ordered_identities,
    write_tensor_artifact,
)
from scripts.parity.verify_unidrivevla_official_weight import (
    _configure_official_paths,
    _official_temporal_record,
    _official_config_environment,
    _official_runtime_cwd,
    _mmcv_scatter_target,
    _plugin_module_name,
    _resolve_upstream_layout,
    _runner_source_summary as _official_runner_source_summary,
    _validate_actual_batch_size,
)
from scripts.parity.verify_unidrivevla_integrated_weight import (
    _assets_from_runtime_plan,
    _canonical_identity,
    _normalized_timestamp,
    _raw_identity_for_canonical,
    _runner_source_summary as _integrated_runner_source_summary,
    _validate_native_batch_size,
)


class _Box:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


class _MetadataBoxType:
    pass


class _MetadataMode(Enum):
    LIDAR = "lidar"


_UNIDRIVEVLA_INPUT_ONLY_UPSTREAM_PYTHON_PATHS = frozenset({
    "apis/__init__.py",
    "apis/ar_cotrain_hook.py",
    "apis/lora_merge_hook.py",
    "apis/mmdet_train.py",
    "apis/test.py",
    "apis/train.py",
    "apis/util_distribution.py",
    "core/evaluation/__init__.py",
    "core/evaluation/eval_hooks.py",
    "core/hook/__init__.py",
    "core/hook/nan_debug_hook.py",
    "datasets/__init__.py",
    "datasets/ar_planning_qa_dataset.py",
    "datasets/builder.py",
    "datasets/evaluation/__init__.py",
    "datasets/evaluation/map/AP.py",
    "datasets/evaluation/map/distance.py",
    "datasets/evaluation/map/vector_eval.py",
    "datasets/evaluation/motion/motion_eval_uniad.py",
    "datasets/evaluation/motion/motion_utils.py",
    "datasets/evaluation/planning/planning_eval.py",
    "datasets/evaluation/planning/planning_eval_old.py",
    "datasets/evaluation/planning/planning_eval_v2.py",
    "datasets/map_utils/nuscmap_extractor.py",
    "datasets/map_utils/utils.py",
    "datasets/nuscenes_3d_dataset.py",
    "datasets/pipelines/__init__.py",
    "datasets/pipelines/augment.py",
    "datasets/pipelines/loading.py",
    "datasets/pipelines/transform.py",
    "datasets/pipelines/vectorize.py",
    "datasets/samplers/__init__.py",
    "datasets/samplers/distributed_sampler.py",
    "datasets/samplers/group_in_batch_sampler.py",
    "datasets/samplers/group_sampler.py",
    "datasets/samplers/sampler.py",
})

_UNIDRIVEVLA_SHARED_NATIVE_PYTHON_PATHS = frozenset({
    "__init__.py",
    "core/bbox/assigners/__init__.py",
    "core/bbox/assigners/hungarian_assigner_3d.py",
    "core/bbox/assigners/hungarian_assigner_3d_track.py",
    "core/bbox/coders/__init__.py",
    "core/bbox/coders/detr3d_track_coder.py",
    "core/bbox/coders/nms_free_coder.py",
    "core/bbox/match_costs/__init__.py",
    "core/bbox/match_costs/match_cost.py",
    "core/bbox/util.py",
    "core/box3d.py",
    "losses/__init__.py",
    "losses/collision_loss.py",
    "losses/flow_planning_loss.py",
    "losses/plan_map_loss.py",
    "losses/planning_loss.py",
    "models/__init__.py",
    "models/attention.py",
    "models/base_target.py",
    "models/blocks.py",
    "models/detection3d/__init__.py",
    "models/detection3d/decoder.py",
    "models/detection3d/detection3d_blocks.py",
    "models/detection3d/detection3d_head.py",
    "models/detection3d/losses.py",
    "models/detection3d/target.py",
    "models/ego/__init__.py",
    "models/ego/blocks.py",
    "models/ego/instance_bank.py",
    "models/grid_mask.py",
    "models/instance_bank.py",
    "models/map/__init__.py",
    "models/map/decoder.py",
    "models/map/loss.py",
    "models/map/map_blocks.py",
    "models/map/match_cost.py",
    "models/map/target.py",
    "models/motion/__init__.py",
    "models/motion/blocks.py",
    "models/motion/decoder.py",
    "models/motion/instance_queue.py",
    "models/motion/motion_blocks.py",
    "models/motion/motion_planning_head.py",
    "models/motion/target.py",
    "models/separate_attn.py",
    "models/sparsedrive.py",
    "models/sparsedrive_head.py",
    "ops/__init__.py",
    "ops/deformable_aggregation.py",
    "ops/setup.py",
    "unidrivevla/__init__.py",
    "unidrivevla/dense_heads/__init__.py",
    "unidrivevla/dense_heads/constants.py",
    "unidrivevla/dense_heads/flex_attention_opt.py",
    "unidrivevla/dense_heads/modules.py",
    "unidrivevla/dense_heads/qwenvl3_vla_planning_head.py",
    "unidrivevla/dense_heads/shared-weight_decoder/qwenvl3_vla_planning_head_single_decoder.py",
    "unidrivevla/dense_heads/shared-weight_decoder/unidrivevla_vlm_qwenvl3_single_decoder.py",
    "unidrivevla/dense_heads/unidrivevla_vlm_qwenvl3.py",
    "unidrivevla/dense_heads/unified_perception_decoder.py",
    "unidrivevla/dense_heads/utils.py",
    "unidrivevla/detectors/__init__.py",
    "unidrivevla/detectors/unidrivevla.py",
    "unidrivevla/detectors/unidrivevlm.py",
    "unidrivevla/vae/__init__.py",
    "unidrivevla/vae/quantizer.py",
    "unidrivevla/vae/vae_2d_resnet.py",
})

_UNIDRIVEVLA_ALLOWED_NATIVE_SOURCE_PAIRS = {
    "__init__.py": {
        "official_sha256": "ad185258519c07047ce629ee189f0997f4796cb5f62ea226fb3a8a4147ad512b",
        "integrated_sha256": "94cfc1c70b51fe2c94ed2ce3ecd8f6aa629babb2a0d1e170f3ed5d6ceb58cc21",
    },
    "models/motion/decoder.py": {
        "official_sha256": "aa2c0a654463e7a09504905823921009dc19a294f2d5b673dcfd30b90ad56ccd",
        "integrated_sha256": "f0a7c2cb6c65d360e4d8de25b77019a41e4df1bfe80e513834ea67c178812e90",
    },
    "models/motion/motion_planning_head.py": {
        "official_sha256": "2e0f6a12e612932c8a74af33254e818c7f60bde96f18106badfe9f76be2fdf57",
        "integrated_sha256": "36e471085f318dcd72738e9adc0f5798c5c5abf0bd13820be021a929bccfa0c2",
    },
}

_UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE = {
    "official_path": "datasets/utils.py",
    "integrated_path": "models/box_geometry.py",
    "sha256": "ae25c3d6c2a4539ba86f392bc8a3bb3fefbb10aabafc84e07978b1bdc104264a",
}

_UNIDRIVEVLA_AUTHORITATIVE_STAGE2_2B_CONFIG = {
    "size_bytes": 22_841,
    "sha256": "a32d9ae7bc9ae869e558874cf3f1a276b17487c0308ff0f79bb8273a3c3599e5",
}

_UNIDRIVEVLA_AUTHORITATIVE_QWEN_OVERLAY = {
    "path": "modeling_qwen3_vl.py",
    "size_bytes": 71_392,
    "sha256": "4fc1f406bc9dc908411c4fb142179bb021c32afc3515f6f140ec956d66320509",
}

_UNIDRIVEVLA_NATIVE_OP_FILES = {
    "ops/deformable_aggregation_ext.cpython-310-x86_64-linux-gnu.so": {
        "size_bytes": 423_728,
        "sha256": "6450826f9291f1ef0424017c46cf032665764968eeea0653ab5ab301735ed913",
    },
    "ops/src/deformable_aggregation.cpp": {
        "size_bytes": 4_384,
        "sha256": "925cc48e13668f968c7d8ede6063157db467aa985ca52acaaa9b0a4c78933167",
    },
    "ops/src/deformable_aggregation_cuda.cu": {
        "size_bytes": 10_233,
        "sha256": "53af1fe29d11fc5318533e6401a3cd25d3c30c1346e4a009c840757ed4723a76",
    },
}

_UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS = (
    "ops/build/lib.linux-x86_64-cpython-39/deformable_aggregation_ext.cpython-39-x86_64-linux-gnu.so",
    "ops/build/temp.linux-x86_64-cpython-39/.ninja_deps",
    "ops/build/temp.linux-x86_64-cpython-39/.ninja_log",
    "ops/build/temp.linux-x86_64-cpython-39/build.ninja",
    "ops/build/temp.linux-x86_64-cpython-39/src/deformable_aggregation.o",
    "ops/build/temp.linux-x86_64-cpython-39/src/deformable_aggregation_cuda.o",
    "ops/deformable_aggregation_ext.cpython-39-x86_64-linux-gnu.so",
    "ops/deformable_aggregation_ext.egg-info/PKG-INFO",
    "ops/deformable_aggregation_ext.egg-info/SOURCES.txt",
    "ops/deformable_aggregation_ext.egg-info/dependency_links.txt",
    "ops/deformable_aggregation_ext.egg-info/top_level.txt",
)


def _native_source_entry(path, sha256=None):
    return {
        "path": path,
        "size_bytes": 1,
        "mtime_ns": 1,
        "sha256": sha256 or hashlib.sha256(path.encode("utf-8")).hexdigest(),
    }


def _native_source_tree(path, entries):
    ordered = sorted(entries, key=lambda entry: entry["path"])
    content = [
        {key: entry[key] for key in ("path", "size_bytes", "sha256")}
        for entry in ordered
    ]
    return {
        "path": path,
        "files": ordered,
        "sha256": hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _audited_native_plugin_trees():
    assert len(_UNIDRIVEVLA_INPUT_ONLY_UPSTREAM_PYTHON_PATHS) == 36
    assert len(_UNIDRIVEVLA_SHARED_NATIVE_PYTHON_PATHS) == 67
    assert set(_UNIDRIVEVLA_ALLOWED_NATIVE_SOURCE_PAIRS) == {
        "__init__.py",
        "models/motion/decoder.py",
        "models/motion/motion_planning_head.py",
    }

    official_entries = []
    integrated_entries = []
    for path in _UNIDRIVEVLA_SHARED_NATIVE_PYTHON_PATHS:
        allowed_pair = _UNIDRIVEVLA_ALLOWED_NATIVE_SOURCE_PAIRS.get(path)
        if allowed_pair is None:
            digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
            official_entries.append(_native_source_entry(path, digest))
            integrated_entries.append(_native_source_entry(path, digest))
        else:
            official_entries.append(
                _native_source_entry(path, allowed_pair["official_sha256"])
            )
            integrated_entries.append(
                _native_source_entry(path, allowed_pair["integrated_sha256"])
            )
    official_entries.extend(
        _native_source_entry(path)
        for path in _UNIDRIVEVLA_INPUT_ONLY_UPSTREAM_PYTHON_PATHS
    )
    official_entries.append(_native_source_entry(
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["official_path"],
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["sha256"],
    ))
    integrated_entries.append(_native_source_entry(
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["integrated_path"],
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["sha256"],
    ))
    for path, identity in _UNIDRIVEVLA_NATIVE_OP_FILES.items():
        official_entries.append({
            "path": path,
            "size_bytes": identity["size_bytes"],
            "mtime_ns": 1,
            "sha256": identity["sha256"],
        })
        integrated_entries.append({
            "path": path,
            "size_bytes": identity["size_bytes"],
            "mtime_ns": 2,
            "sha256": identity["sha256"],
        })
    official_entries.extend(
        _native_source_entry(path, hashlib.sha256(f"generated:{path}".encode()).hexdigest())
        for path in _UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS
    )
    return (
        _native_source_tree("/official/projects/mmdet3d_plugin", official_entries),
        _native_source_tree("/integrated/projects/mmdet3d_plugin", integrated_entries),
    )


def _install_audited_native_plugin_trees(official, integrated):
    official_tree, integrated_tree = _audited_native_plugin_trees()
    official["provenance"]["assets"]["native_source_tree"] = official_tree
    integrated["provenance"]["assets"]["native_source_tree"] = integrated_tree


def _install_real_official_generated_native_op_inventory(artifact):
    tree = artifact["provenance"]["assets"]["native_source_tree"]
    entries = list(tree["files"])
    present = {entry["path"] for entry in entries}
    entries.extend(
        _native_source_entry(path, hashlib.sha256(f"generated:{path}".encode()).hexdigest())
        for path in _UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS
        if path not in present
    )
    artifact["provenance"]["assets"]["native_source_tree"] = _native_source_tree(
        tree["path"], entries
    )


def _artifact(*, tensor: torch.Tensor, identities=None, manifest=None, runner_kind="official"):
    identities = identities or [
        {
            "sample_token": "sample-1", "scene_token": "scene-1", "timestamp": 1.0,
            "prev_token": "", "next_token": "sample-2",
        },
        {
            "sample_token": "sample-2", "scene_token": "scene-1", "timestamp": 1.5,
            "prev_token": "sample-1", "next_token": "sample-3",
        },
    ]
    value = float(tensor.detach().reshape(-1)[0].item()) if tensor.numel() else 1.0
    assets = {
        "stage3_checkpoint": {"path": "/assets/stage3.pt", "size_bytes": 6_119_289_574, "mtime_ns": 1, "sha256": "3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db"},
        "occvae": {"path": "/assets/occvae.pt", "size_bytes": 1, "mtime_ns": 1, "sha256": "b" * 64},
        "native_infos": {"path": "/assets/native.pkl", "size_bytes": 1, "mtime_ns": 1, "sha256": "c" * 64},
        "vad_infos": {"path": "/assets/vad.pkl", "size_bytes": 1, "mtime_ns": 1, "sha256": "d" * 64},
        "anchors": {
            "detection": {"path": "/assets/det.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "e" * 64},
            "map": {"path": "/assets/map.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "f" * 64},
            "motion": {"path": "/assets/motion.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "0" * 64},
        },
        "stage1_vlm": {"path": "/assets/stage1", "files": [
            {"path": "config.json", "size_bytes": 1, "mtime_ns": 1, "sha256": "1" * 64},
            {"path": "model.safetensors", "size_bytes": 4_255_140_280, "mtime_ns": 1, "sha256": "b811d2a8e4528d10d9d98d1fa414e4873b8f9b8bed07877177e2f8b994d365e7"},
        ], "sha256": "2" * 64},
        "qwen_overlay": {"path": "/assets/qwen", "files": [{
            "path": _UNIDRIVEVLA_AUTHORITATIVE_QWEN_OVERLAY["path"],
            "size_bytes": _UNIDRIVEVLA_AUTHORITATIVE_QWEN_OVERLAY["size_bytes"],
            "mtime_ns": 1,
            "sha256": _UNIDRIVEVLA_AUTHORITATIVE_QWEN_OVERLAY["sha256"],
        }], "sha256": "4" * 64},
        "native_config": {
            "path": "/assets/unidrivevla_stage2_2b.py",
            "size_bytes": _UNIDRIVEVLA_AUTHORITATIVE_STAGE2_2B_CONFIG["size_bytes"],
            "mtime_ns": 1,
            "sha256": _UNIDRIVEVLA_AUTHORITATIVE_STAGE2_2B_CONFIG["sha256"],
        },
        "native_source_tree": {"path": "/assets/source", "files": [{"path": "model.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "6" * 64}], "sha256": "7" * 64},
    }
    official_native_tree, integrated_native_tree = _audited_native_plugin_trees()
    assets["native_source_tree"] = (
        official_native_tree if runner_kind == "official" else integrated_native_tree
    )
    for tree_key in ("stage1_vlm", "qwen_overlay"):
        tree = assets[tree_key]
        assets[tree_key] = _native_source_tree(tree["path"], tree["files"])
    checkpoint_entries = [
        {"name": "planning_head.unified_decoder.det_instance_bank.anchor", "shape": [900, 11], "dtype": "torch.float32", "numel": 9900},
        {"name": "planning_head.unified_decoder.map_instance_bank.anchor", "shape": [100, 40], "dtype": "torch.float32", "numel": 4000},
        {"name": "planning_head.unified_decoder.motion_anchor", "shape": [10, 6, 12, 2], "dtype": "torch.float32", "numel": 1440},
        {"name": "planning_head.weight", "shape": [1, 1], "dtype": "torch.float32", "numel": 1},
    ]
    source_content = {
        "runner": {"path": "/source/runner.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "9" * 64},
        "helper": {"path": "/source/helper.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "a" * 64},
        "deformable_aggregation_ext": {
            "path": "/source/deformable_aggregation_ext.cpython-310-x86_64-linux-gnu.so",
            "size_bytes": _UNIDRIVEVLA_NATIVE_OP_FILES[
                "ops/deformable_aggregation_ext.cpython-310-x86_64-linux-gnu.so"
            ]["size_bytes"],
            "mtime_ns": 1,
            "sha256": _UNIDRIVEVLA_NATIVE_OP_FILES[
                "ops/deformable_aggregation_ext.cpython-310-x86_64-linux-gnu.so"
            ]["sha256"],
        },
    }
    if runner_kind == "integrated":
        source_content.update({
            "reader": {"path": "/source/reader.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "b" * 64},
            "processor": {"path": "/source/processor.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "c" * 64},
            "adapter": {"path": "/source/adapter.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "d" * 64},
            "runtime": {"path": "/source/runtime.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "e" * 64},
            "wrapper": {"path": "/source/wrapper.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "f" * 64},
        })
    active_mmdet3d = {
        "module": {"path": "/source/mmdet3d/__init__.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "1" * 64},
        "python_tree": {"path": "/source/mmdet3d", "files": [
            {"path": "__init__.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "1" * 64},
            {"path": "datasets/custom_3d.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "03617acc2b5aaeb271a1d9670bed929509a8b97297fd34755e003645444a9bc5"},
            {"path": "datasets/nuscenes_dataset.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "2f3a395b07b4ff2e593735ecff09b4984f5c3667f9433431c233f0a00eb37a75"},
        ], "sha256": "2" * 64},
        "forward_runtime_allowlist": {
            "id": "unidrivevla-mmdet3d-forward-runtime-v1",
            "pairs": [
                {
                    "path": "datasets/custom_3d.py",
                    "official_sha256": "03617acc2b5aaeb271a1d9670bed929509a8b97297fd34755e003645444a9bc5",
                    "integrated_sha256": "1eea761cff0564a7492accdc1b882708859b07a2b0dd0f3d2874843bc045c3e4",
                    "reason": "eval-dead training group flag",
                },
                {
                    "path": "datasets/nuscenes_dataset.py",
                    "official_sha256": "2f3a395b07b4ff2e593735ecff09b4984f5c3667f9433431c233f0a00eb37a75",
                    "integrated_sha256": "7c3b17c911a376b9abd6dcb7953f426aeff46555872096c59e76e5370a5d3b11",
                    "reason": "dict_keys-to-list serialization compatibility",
                },
            ],
        },
    }
    active_tree = active_mmdet3d["python_tree"]
    active_mmdet3d["python_tree"] = _native_source_tree(
        active_tree["path"], active_tree["files"]
    )
    def sample(index, identity):
        timestamp = torch.tensor([identity["timestamp"]], dtype=torch.float64)
        return {
            "identity": identity,
            "seed": index,
            "camera_order": ["CAM_FRONT"],
            "temporal_state": "reset" if index == 0 else "carry",
            "temporal_observation": _temporal_observation(index, runner_kind=runner_kind),
            "invocation": {
                "return_loss": False,
                "rescale": True,
                "framework_private_metadata_present": False,
            },
            "execution": {
                "grad_enabled": False, "inference_mode_enabled": False,
                "autocast_enabled": False, "autocast_dtype": None,
                "device_type": "cuda", "model_execution_dtype": "torch.bfloat16",
            },
            "inputs": {
                "image": torch.full((1, 1, 3, 2, 2), value),
                "projection_matrix": torch.eye(4).reshape(1, 1, 4, 4),
                "image_size": torch.tensor([[[2.0, 2.0]]]),
                "timestamp": timestamp,
                "ego_status": torch.tensor([[value]]),
                "command": torch.tensor([[value]]),
                "history_trajectory": [torch.zeros(4, 2)],
                "metadata_transforms": [{"timestamp": identity["timestamp"]}],
                "ignored_gt_only_keys": [],
                "gt_only_inputs": {},
            },
            "outputs": {"img_bbox": {
                "final_planning": torch.full((6, 2), value),
                "boxes_3d": torch.zeros(1, 7), "scores_3d": torch.tensor([value]),
                "labels_3d": torch.tensor([0]), "map_pts_3d": torch.zeros(1, 2, 2),
                "map_scores_3d": torch.tensor([value]), "map_labels_3d": torch.tensor([0]),
                "trajs_3d": torch.zeros(1, 1, 6, 2), "traj_scores": torch.zeros(1, 1),
            }},
            "raw_outputs": {
                "det_instance_feature": torch.zeros(1, 1, 2),
                "det_classifications": [torch.zeros(1, 1, 1)],
            },
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "runner_kind": runner_kind,
        "provenance": {
            "upstream_repository_root": "official" if runner_kind == "official" else None,
            "upstream_project_root": "official-project" if runner_kind == "official" else None,
            "config_paths": [{"path": "/config/integrated.yaml", "size_bytes": 1, "mtime_ns": 1, "sha256": "3" * 64}] if runner_kind == "integrated" else None,
            "effective_config_sha256": "4" * 64 if runner_kind == "integrated" else None,
            "wrapper_model_type": "UniDriveVLAModel" if runner_kind == "integrated" else None,
            "config_path": "official-config" if runner_kind == "official" else None,
            "checkpoint_path": "official-checkpoint" if runner_kind == "official" else None,
            "stage1_vlm_dir": "official-vlm" if runner_kind == "official" else None,
            "occvae_path": "official-occvae" if runner_kind == "official" else None,
            "data_root": "official-data" if runner_kind == "official" else None,
            "native_infos_dir": "official-native-infos" if runner_kind == "official" else None,
            "vad_infos_dir": "official-vad-infos" if runner_kind == "official" else None,
            "working_dir": "official-work" if runner_kind == "official" else None,
            "kmeans_root": "official-kmeans" if runner_kind == "official" else None,
            "qwen_overlay": "official-qwen" if runner_kind == "official" else None,
            "model_type": "unidrive.NativeModel",
            "native_model_type": "unidrive.NativeModel",
            "assets": assets,
            "source": {"path": "/source", "git_commit": "a" * 40, "git_dirty": False, "tree_sha256": "8" * 64, "content": source_content, "active_mmdet3d": active_mmdet3d},
        },
        "seed_policy": {
            "base_seed": 0, "per_sample": "base_seed + sample_index",
            "resets": ["python", "numpy", "torch_cpu", "torch_cuda_all"],
            "event_order": ["before_model_construction", "before_sample_forward"],
        },
        "backend_flags": {
            "device_type": "cuda",
            "cuda_available": True,
            "autocast_enabled": False,
            "autocast_dtype": None,
            "model_execution_dtype": "torch.bfloat16",
            "cudnn_benchmark": False,
            "cudnn_deterministic": False,
            "cudnn_allow_tf32": False,
            "cuda_matmul_allow_tf32": False,
            "matmul_precision": "highest",
            "torch_version": "2.0", "cuda_version": "12.0", "cudnn_version": 1,
            "python_version": "3.10", "numpy_version": "1.24", "mmcv_version": "1.7",
            "mmdet_version": "2.26", "mmdet3d_version": "1.0", "transformers_version": "4.57",
            "deepspeed_version": "0.14",
            "flash_attn_version": None, "torchvision_version": "0.15",
            "mmsegmentation_version": None, "nuscenes_devkit_version": "1.1",
            "cuda_device_name": "NVIDIA A100", "cuda_compute_capability": [8, 0],
            "cuda_total_memory_bytes": 80_000_000_000, "cuda_uuid": "GPU-test",
            "cuda_driver_version": "12080",
            "platform_system": "Linux", "platform_release": "test",
            "platform_machine": "x86_64", "python_implementation": "CPython",
            "deterministic_algorithms_enabled": True,
            "cublas_workspace_config": ":4096:8", "pythonhashseed": "0",
        },
        "dtype_manifest": manifest or build_dtype_manifest(torch.nn.Linear(1, 1, bias=False)),
        "native_model_state": _fake_native_model_state_manifest(),
        "checkpoint_load": {
            "role": "released_stage3_overlay", "source": assets["stage3_checkpoint"], "matched": len(checkpoint_entries), "missing": 0,
            "unexpected": 0, "mismatched_shape": 0,
            "manifest": {"entries": checkpoint_entries, "sha256": hashlib.sha256(json.dumps(checkpoint_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(), "counts": {"entries": len(checkpoint_entries), "numel": sum(entry["numel"] for entry in checkpoint_entries)}},
        },
        "temporal_policy": {"initial_state": "fresh_model_before_first_forward", "first_frame": "reset", "subsequent_frames": "carry", "interval_seconds": 0.5},
        "samples": [sample(index, identity) for index, identity in enumerate(identities)],
    }


def _compare(official, integrated, *, normalize_active_mmdet3d=True, **kwargs):
    integrated["runner_kind"] = "integrated"
    provenance = integrated["provenance"]
    native_tree = provenance["assets"]["native_source_tree"]
    native_python_paths = {
        entry["path"] for entry in native_tree["files"]
        if entry["path"].endswith(".py")
    }
    official_native_tree, integrated_native_tree = _audited_native_plugin_trees()
    if native_python_paths == {
        entry["path"] for entry in official_native_tree["files"]
        if entry["path"].endswith(".py")
    }:
        provenance["assets"]["native_source_tree"] = integrated_native_tree
    provenance["config_paths"] = [
        {"path": "/config/integrated.yaml", "size_bytes": 1, "mtime_ns": 1, "sha256": "3" * 64}
    ]
    if not provenance.get("effective_config_sha256"):
        provenance["effective_config_sha256"] = "4" * 64
    if not provenance.get("wrapper_model_type"):
        provenance["wrapper_model_type"] = "UniDriveVLAModel"
    if not provenance.get("native_model_type"):
        provenance["native_model_type"] = "unidrive.NativeModel"
    active = provenance["source"]["active_mmdet3d"]
    if normalize_active_mmdet3d:
        for pair in active["forward_runtime_allowlist"]["pairs"]:
            for entry in active["python_tree"]["files"]:
                if entry["path"] == pair["path"]:
                    entry["sha256"] = pair["integrated_sha256"]
        active_tree = active["python_tree"]
        active["python_tree"] = _native_source_tree(
            active_tree["path"], active_tree["files"]
        )
    content = provenance["source"].setdefault("content", {})
    for name, digest in (("reader", "b"), ("processor", "c"), ("adapter", "d"), ("runtime", "e"), ("wrapper", "f")):
        content.setdefault(
            name,
            {"path": f"/source/{name}.py", "size_bytes": 1, "mtime_ns": 1, "sha256": digest * 64},
        )
    for index, sample in enumerate(integrated.get("samples", [])):
        sample.setdefault("temporal_observation", _temporal_observation(index, runner_kind="integrated"))
        sample["temporal_observation"].setdefault(
            "wrapper", _temporal_observation(index, runner_kind="integrated")["wrapper"]
        )
    return compare_artifacts(official, integrated, **kwargs)


def test_capture_plain_converts_nested_tensor_numpy_and_box_to_cpu_tensors():
    value = {
        "tensor": torch.tensor([1.0], requires_grad=True),
        "nested": [np.array([[2, 3]], dtype=np.int16), _Box(torch.tensor([4]))],
    }

    captured = capture_plain(value, path="sample.outputs")

    assert isinstance(captured["tensor"], torch.Tensor)
    assert captured["tensor"].device.type == "cpu"
    assert captured["tensor"].requires_grad is False
    assert captured["nested"][0].dtype == torch.int16
    assert torch.equal(captured["nested"][1], torch.tensor([4]))


def test_capture_plain_reports_the_complete_path_for_unsupported_values():
    with pytest.raises(CaptureError, match=r"sample\.outputs\.img_bbox\.bad\[1\]"):
        capture_plain({"img_bbox": {"bad": [0, object()]}}, path="sample.outputs")


def test_tensor_metadata_hashes_scalar_and_noncontiguous_raw_bytes_without_coercion():
    nan_payload = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32).reshape(())
    values = [
        torch.tensor(7, dtype=torch.int64),
        torch.tensor(-0.0, dtype=torch.float32),
        nan_payload,
        torch.tensor(1.5, dtype=torch.bfloat16),
        torch.arange(12, dtype=torch.int16).reshape(3, 4).transpose(0, 1),
    ]

    for value in values:
        contiguous = value.detach().contiguous().cpu()
        raw = contiguous.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest = hashlib.sha256()
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("utf-8"))
        digest.update(raw)

        assert parity.tensor_metadata(value)["sha256"] == digest.hexdigest()

    assert parity.tensor_metadata(torch.tensor(0.0))["sha256"] != (
        parity.tensor_metadata(torch.tensor(-0.0))["sha256"]
    )


def test_dtype_manifest_is_name_sorted_and_digest_is_stable():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.z = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
            self.a = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
            self.register_buffer("middle", torch.ones(3, dtype=torch.int64))

    first = build_dtype_manifest(Model())
    second = build_dtype_manifest(Model())

    assert [entry["name"] for entry in first["entries"]] == ["a", "middle", "z"]
    assert first["sha256"] == second["sha256"]
    assert first["counts"] == {"parameters": 2, "buffers": 1}


def test_per_sample_rng_reset_covers_python_numpy_and_torch_with_distinct_stable_seeds():
    first_seed = reset_rng_for_sample(17, 0)
    first_values = (random.random(), float(np.random.rand()), float(torch.rand(())))
    second_seed = reset_rng_for_sample(17, 1)
    second_values = (random.random(), float(np.random.rand()), float(torch.rand(())))
    reset_rng_for_sample(17, 0)

    assert first_seed == derive_sample_seed(17, 0)
    assert second_seed == derive_sample_seed(17, 1)
    assert first_seed != second_seed
    assert first_values == (random.random(), float(np.random.rand()), float(torch.rand(())))
    assert first_values != second_values


def test_identity_validation_rejects_scene_changes_and_non_increasing_timestamps():
    with pytest.raises(ValueError, match="scene_token changed"):
        validate_ordered_identities(
            [
                {"sample_token": "a", "scene_token": "one", "timestamp": 1, "prev_token": "", "next_token": "b"},
                {"sample_token": "b", "scene_token": "two", "timestamp": 1.5, "prev_token": "a", "next_token": ""},
            ]
        )
    with pytest.raises(ValueError, match="non-increasing timestamp"):
        validate_ordered_identities(
            [
                {"sample_token": "a", "scene_token": "one", "timestamp": 2, "prev_token": "", "next_token": "b"},
                {"sample_token": "b", "scene_token": "one", "timestamp": 2, "prev_token": "a", "next_token": ""},
            ]
        )


def test_comparator_reports_exact_pass_for_identical_plain_artifacts():
    result = _compare(_artifact(tensor=torch.tensor([1.0])), _artifact(tensor=torch.tensor([1.0])))

    assert result["status"] == "EXACT_PASS"
    assert result["fields"]["samples[0].inputs.image"]["exact_equal"] is True


def test_comparator_reports_numeric_pass_only_when_tolerance_covers_tensor_delta():
    result = _compare(
        _artifact(tensor=torch.tensor([1.0])),
        _artifact(tensor=torch.tensor([1.001])),
        atol=0.01,
        rtol=0.0,
    )

    assert result["status"] == "NUMERIC_PASS"
    assert result["fields"]["samples[0].outputs.img_bbox.final_planning"]["exact_equal"] is False


@pytest.mark.parametrize(
    ("section", "path"),
    [
        ("inputs", ("image", (0, 0, 0, 0, 0))),
        ("inputs", ("metadata_transforms", 0, "scale_factor")),
    ],
)
def test_comparator_requires_bytewise_zero_sign_equality(section, path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    if path[0] == "image":
        official["samples"][0][section][path[0]][path[1:]] = 0.0
        integrated["samples"][0][section][path[0]][path[1:]] = -0.0
    else:
        official["samples"][0][section][path[0]][path[1]][path[2]] = 0.0
        integrated["samples"][0][section][path[0]][path[1]][path[2]] = -0.0

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("inputs", np.float32("nan")),
        ("outputs", float("inf")),
        ("metadata", float("nan")),
    ],
)
def test_contract_rejects_nested_nonfinite_python_or_numpy_scalar_evidence(section, value):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    sample = artifact["samples"][0]
    if section == "inputs":
        sample["inputs"]["debug_scalar"] = value
    elif section == "outputs":
        sample["outputs"]["img_bbox"]["debug_scalar"] = value
    else:
        sample["inputs"]["metadata_transforms"][0]["debug_scalar"] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "finite" in errors[0]


def test_comparator_does_not_numeric_pass_complex_signed_zero_difference():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    official["samples"][0]["outputs"]["img_bbox"]["debug_complex"] = torch.tensor(
        [complex(0.0, 0.0)], dtype=torch.complex64
    )
    integrated["samples"][0]["outputs"]["img_bbox"]["debug_complex"] = torch.tensor(
        [complex(0.0, -0.0)], dtype=torch.complex64
    )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert result["fields"]["samples[0].outputs.img_bbox.debug_complex"]["numeric_equal"] is False


def test_comparator_returns_structured_failure_for_sample_count_mismatch():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["samples"].append(copy.deepcopy(integrated["samples"][-1]))
    integrated["samples"][-1]["identity"] = {
        "sample_token": "sample-3", "scene_token": "scene-1", "timestamp": 2.0,
        "prev_token": "sample-2", "next_token": "",
    }
    integrated["samples"][-1]["seed"] = 2
    integrated["samples"][-1]["temporal_observation"] = _temporal_observation(
        2, runner_kind="official"
    )
    integrated["samples"][-1]["inputs"]["timestamp"] = torch.tensor([2.0])
    integrated["samples"][-1]["inputs"]["metadata_transforms"][0]["timestamp"] = 2.0

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "identities" in result["errors"][0]


@pytest.mark.parametrize(
    ("asset_path", "field", "value", "needle"),
    [
        (("stage3_checkpoint",), "sha256", "a" * 64, "Stage3"),
        (("stage3_checkpoint",), "size_bytes", 1, "Stage3"),
        (("stage1_vlm", "files", 1), "sha256", "a" * 64, "Stage1"),
        (("stage1_vlm", "files", 1), "size_bytes", 1, "Stage1"),
    ],
)
def test_contract_pins_authoritative_released_stage_weights(asset_path, field, value, needle):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    target = artifact["provenance"]["assets"]
    for key in asset_path:
        target = target[key]
    target[field] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert needle.lower() in errors[0].lower()


def test_contract_rejects_wrong_but_self_consistent_authoritative_stage3_identity():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    replacement = {"size_bytes": 1, "sha256": "a" * 64}
    artifact["provenance"]["assets"]["stage3_checkpoint"].update(replacement)
    artifact["checkpoint_load"]["source"].update(replacement)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "Stage3" in errors[0]


def test_contract_requires_raw_stage2_outputs_for_each_sample():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"][0].pop("raw_outputs")

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "raw stage2" in errors[0]


def test_comparator_requires_exact_raw_stage2_output_evidence():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["samples"][0]["raw_outputs"]["det_instance_feature"][0, 0, 0] = 1.0

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "samples[0].raw_outputs.det_instance_feature" in result["fields"]


def test_forward_stage2_capture_is_call_through_captures_finite_tensors_and_restores_method():
    class Decoder:
        def __init__(self):
            self.calls = []

        def forward_stage2(self, value):
            self.calls.append(value)
            return {"feature": torch.tensor([float(value)]), "layers": [torch.ones(1)]}

    decoder = Decoder()
    original = decoder.forward_stage2.__func__

    result, raw_outputs = parity.capture_forward_stage2(
        decoder, lambda: decoder.forward_stage2(3)
    )

    assert result["feature"].item() == 3.0
    assert torch.equal(raw_outputs["feature"], torch.tensor([3.0]))
    assert decoder.calls == [3]
    assert decoder.forward_stage2.__func__ is original


def test_forward_stage2_capture_restores_method_when_forward_raises():
    class Decoder:
        def forward_stage2(self):
            return {"feature": torch.ones(1)}

    decoder = Decoder()
    original = decoder.forward_stage2.__func__

    def failing_forward():
        decoder.forward_stage2()
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        parity.capture_forward_stage2(decoder, failing_forward)

    assert decoder.forward_stage2.__func__ is original


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda artifact: artifact["checkpoint_load"]["source"].update(size_bytes=2), "stage3"),
        (lambda artifact: artifact["checkpoint_load"].update(unexpected=1), "unexpected"),
        (lambda artifact: artifact["checkpoint_load"].update(mismatched_shape=1), "mismatched"),
    ],
)
def test_contract_binds_checkpoint_load_to_stage3_and_rejects_incompatible_counts(mutate, needle):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["checkpoint_load"]["source"] = dict(artifact["checkpoint_load"]["source"])
    mutate(artifact)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert needle.lower() in errors[0].lower()


def test_comparator_requires_equivalent_checkpoint_load_report_content():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["checkpoint_load"]["missing"] = 1

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "checkpoint load" in result["errors"][0]


def test_comparator_uses_immutable_file_content_not_path_or_mtime_diagnostics():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["provenance"]["assets"]["stage3_checkpoint"].update(
        path="/another/mount/stage3.pt", mtime_ns=99
    )

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS"


@pytest.mark.parametrize(
    ("runner_kind", "source_key"),
    [
        ("official", "helper"),
        ("integrated", "processor"),
        ("integrated", "wrapper"),
    ],
)
def test_contract_requires_role_specific_source_content_binding(runner_kind, source_key):
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind=runner_kind)
    del artifact["provenance"]["source"]["content"][source_key]

    errors = validate_artifact_contract(artifact, expected_runner_kind=runner_kind)

    assert errors
    assert "source content" in errors[0]


def test_contract_requires_shared_dependency_versions_in_execution_manifest():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    del artifact["backend_flags"]["python_version"]

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution policy" in errors[0]


@pytest.mark.parametrize(
    ("target", "value", "needle"),
    [
        (("inputs", "image"), torch.ones(1, 1, 3, 2, 2, dtype=torch.int64), "image"),
        (("inputs", "projection_matrix"), torch.ones(1, 1, 4, 4, dtype=torch.bool), "projection_matrix"),
        (("inputs", "ego_status"), torch.ones(1, 1, dtype=torch.int64), "ego_status"),
        (("outputs", "final_planning"), torch.ones(6, 2, dtype=torch.int64), "final_planning"),
        (("outputs", "scores_3d"), torch.ones(1, dtype=torch.int64), "scores_3d"),
        (("outputs", "labels_3d"), torch.ones(1, dtype=torch.float32), "labels_3d"),
        (("outputs", "map_scores_3d"), torch.ones(1, dtype=torch.int64), "map_scores_3d"),
        (("outputs", "trajs_3d"), torch.ones(1, 1, 6, 2, dtype=torch.int64), "trajs_3d"),
        (("outputs", "traj_scores"), torch.full((1, 1), float("nan")), "traj_scores"),
    ],
)
def test_contract_requires_semantic_tensor_dtypes_and_finite_values(target, value, needle):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    section, key = target
    destination = (
        artifact["samples"][0]["inputs"]
        if section == "inputs"
        else artifact["samples"][0]["outputs"]["img_bbox"]
    )
    destination[key] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert needle in errors[0]


@pytest.mark.parametrize(
    ("official", "integrated"),
    [
        (torch.tensor([1.0]), torch.tensor([[1.0]])),
        (torch.tensor([1.0], dtype=torch.float32), torch.tensor([1], dtype=torch.int64)),
    ],
)
def test_comparator_fails_for_shape_or_dtype_mismatch(official, integrated):
    official_artifact = _artifact(tensor=official)
    integrated_artifact = _artifact(tensor=integrated)
    integrated_artifact["samples"][0]["inputs"]["image"] = torch.zeros(1, 1, 3, 3, 2, dtype=integrated.dtype)
    result = _compare(official_artifact, integrated_artifact)

    assert result["status"] == "FAIL"


def test_comparator_fails_and_reports_missing_and_extra_fields():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    del integrated["samples"][0]["inputs"]["image"]
    integrated["samples"][0]["inputs"]["extra"] = torch.tensor([1.0])

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "required native input" in result["errors"][0]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("backend_flags", "cudnn_allow_tf32", True),
    ],
)
def test_comparator_rejects_different_execution_policy(section, key, value):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated[section][key] = value

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "execution policy" in result["errors"][0]


def test_tensor_artifact_rejects_non_plain_values_and_saves_only_plain_types(tmp_path):
    destination = tmp_path / "artifact.pt"
    artifact = _artifact(tensor=torch.tensor([1.0]))
    written = write_tensor_artifact(destination, artifact)
    loaded = torch.load(destination, map_location="cpu", weights_only=True)

    assert written == destination
    assert isinstance(loaded["samples"][0]["inputs"]["image"], torch.Tensor)

    def assert_plain(value):
        if isinstance(value, dict):
            assert all(isinstance(key, str) for key in value)
            for item in value.values():
                assert_plain(item)
        elif isinstance(value, list):
            for item in value:
                assert_plain(item)
        else:
            assert value is None or isinstance(value, (torch.Tensor, bool, int, float, str))

    assert_plain(loaded)
    with pytest.raises(CaptureError, match=r"artifact\.bad"):
        write_tensor_artifact(tmp_path / "bad.pt", {"bad": object()})


def test_artifact_sidecar_digest_is_diagnostic_and_detects_payload_change_when_held_fixed(
    tmp_path,
):
    tensor_path, summary_path = parity.write_artifact_bundle(
        tmp_path, _artifact(tensor=torch.tensor([1.0]))
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["tensor_artifact"] == tensor_path.name
    assert summary["artifact_sha256"] == hashlib.sha256(
        tensor_path.read_bytes()
    ).hexdigest()
    tensor_path.write_bytes(tensor_path.read_bytes() + b"\0")
    assert summary["artifact_sha256"] != hashlib.sha256(
        tensor_path.read_bytes()
    ).hexdigest()


def test_official_config_environment_has_only_explicit_asset_paths(tmp_path):
    args = SimpleNamespace(
        stage1_vlm_dir=tmp_path / "vlm",
        occvae=tmp_path / "occvae.pth",
        vad_infos_dir=tmp_path / "vad-infos",
        working_dir=tmp_path / "runtime",
    )

    environment = _official_config_environment(args)

    assert environment == {
        "VLM_PRETRAINED_PATH": str((tmp_path / "vlm").resolve()),
        "OCCWORLD_VAE_PATH": str((tmp_path / "occvae.pth").resolve()),
        "DATA_INFOS_ROOT": str((tmp_path / "vad-infos").resolve()),
        "PROJECT_DIR": str((tmp_path / "runtime").resolve()),
        "NUM_GPUS": "1",
    }


def test_plugin_module_name_removes_trailing_path_separator():
    assert _plugin_module_name("projects/mmdet3d_plugin/") == "projects.mmdet3d_plugin"


def test_upstream_root_is_repo_root_with_nuscenes_project_subdirectory(tmp_path):
    root = tmp_path / "upstream"
    project = root / "nuScenes"
    project.mkdir(parents=True)

    assert _resolve_upstream_layout(root) == (root.resolve(), project.resolve())
    with pytest.raises(ValueError, match="nuScenes"):
        _resolve_upstream_layout(tmp_path)


def test_official_runtime_cwd_is_the_published_nuscenes_project(tmp_path):
    project_root = tmp_path / "upstream" / "nuScenes"
    project_root.mkdir(parents=True)
    output_root = tmp_path / "parity-output"
    output_root.mkdir()

    assert _official_runtime_cwd(project_root, output_root) == project_root.resolve()
    assert _official_runtime_cwd(project_root, output_root) != output_root.resolve()


def test_actual_batch_size_validation_rejects_a_loader_batch_larger_than_one():
    assert _validate_actual_batch_size({"img": torch.zeros(1, 6, 3, 2, 2)}) == 1
    with pytest.raises(ValueError, match="actual DataLoader batch size exactly 1"):
        _validate_actual_batch_size({"img": torch.zeros(2, 6, 3, 2, 2)})


def test_mmcv_scatter_target_is_an_integer_cuda_index():
    target = _mmcv_scatter_target(torch.device("cuda:3"))

    assert type(target) is int
    assert target == 3


def test_official_config_paths_override_published_placeholder_defaults(tmp_path):
    args = SimpleNamespace(
        data_root=tmp_path / "raw",
        native_infos_dir=tmp_path / "native",
        vad_infos_dir=tmp_path / "vad",
        kmeans_root=tmp_path / "kmeans",
        working_dir=tmp_path / "work",
    )
    config = {
        "data": {
            "test": {
                "data_root": "/path/to/data",
                "eval_config": {},
                "samples_per_gpu": 4,
            },
            "samples_per_gpu": 4,
        },
        "model": {
            "planning_head": {
                "unified_decoder_cfg": {
                    "det_instance_bank": {"anchor": "/path/to/det.npy"},
                    "map_instance_bank": {"anchor": "/path/to/map.npy"},
                    "motion_anchor": "/path/to/motion.npy",
                }
            }
        },
    }

    _configure_official_paths(config, args)

    assert config["data"]["samples_per_gpu"] == 1
    assert "samples_per_gpu" not in config["data"]["test"]
    assert config["data"]["test"]["data_root"] == str(args.data_root.resolve())
    assert config["data"]["test"]["ann_file"] == str(
        (args.native_infos_dir / "nuscenes_infos_val.pkl").resolve()
    )
    assert config["data"]["test"]["vad_ann_file"] == str(
        (args.vad_infos_dir / "vad_nuscenes_infos_temporal_val.pkl").resolve()
    )
    assert config["model"]["planning_head"]["unified_decoder_cfg"]["motion_anchor"] == str(
        (args.kmeans_root / "kmeans_motion_6.npy").resolve()
    )


def test_official_config_paths_remove_loader_batch_size_from_each_list_dataset(tmp_path):
    args = SimpleNamespace(
        data_root=tmp_path / "raw",
        native_infos_dir=tmp_path / "native",
        vad_infos_dir=tmp_path / "vad",
        kmeans_root=tmp_path / "kmeans",
        working_dir=tmp_path / "work",
    )
    config = {
        "data": {
            "test": [
                {
                    "data_root": "/path/to/first",
                    "eval_config": {},
                    "samples_per_gpu": 2,
                },
                {
                    "data_root": "/path/to/second",
                    "eval_config": {},
                    "samples_per_gpu": 3,
                },
            ],
            "samples_per_gpu": 4,
        },
        "model": {
            "planning_head": {
                "unified_decoder_cfg": {
                    "det_instance_bank": {"anchor": "/path/to/det.npy"},
                    "map_instance_bank": {"anchor": "/path/to/map.npy"},
                    "motion_anchor": "/path/to/motion.npy",
                }
            }
        },
    }

    _configure_official_paths(config, args)

    assert config["data"]["samples_per_gpu"] == 1
    assert all("samples_per_gpu" not in dataset for dataset in config["data"]["test"])


def test_capture_happens_before_rng_reset_and_native_forward(monkeypatch):
    events = []
    monkeypatch.setattr(
        parity,
        "capture_native_inputs",
        lambda _batch: events.append("capture") or {"image": torch.tensor([1])},
    )
    monkeypatch.setattr(
        parity,
        "reset_rng_for_sample",
        lambda _seed, _index: events.append("seed") or 99,
    )

    captured, seed, result = run_native_forward_with_capture(
        {"img": torch.tensor([1])},
        base_seed=3,
        index=2,
        forward=lambda: events.append("forward") or "result",
    )

    assert events == ["capture", "seed", "forward"]
    assert torch.equal(captured["image"], torch.tensor([1]))
    assert seed == 99
    assert result == "result"


def test_scene_selection_skips_other_scenes_and_keeps_requested_prefix_order():
    records = [
        {"sample_token": "a", "scene_token": "other", "timestamp": 1.0, "prev_token": "", "next_token": ""},
        {"sample_token": "b", "scene_token": "wanted", "timestamp": 2.0, "prev_token": "", "next_token": "d"},
        {"sample_token": "c", "scene_token": "other", "timestamp": 2.25, "prev_token": "", "next_token": ""},
        {"sample_token": "d", "scene_token": "wanted", "timestamp": 2.5, "prev_token": "b", "next_token": ""},
    ]

    selected = list(iter_scene_prefix(records, scene_token="wanted", sample_count=2, identity_for=lambda item, _index: item))

    assert [(index, identity["sample_token"]) for index, _item, identity in selected] == [
        (1, "b"),
        (3, "d"),
    ]


def test_temporal_tokens_allow_real_nuscenes_jitter_and_fallback_is_bounded():
    validate_ordered_identities([
        {"sample_token": "a", "scene_token": "one", "timestamp": 1533201470.448696, "prev_token": "", "next_token": "b"},
        {"sample_token": "b", "scene_token": "one", "timestamp": 1533201470.948018, "prev_token": "a", "next_token": ""},
    ])
    validate_ordered_identities([
        {"sample_token": "a", "scene_token": "one", "timestamp": 1.0, "prev_token": "", "next_token": ""},
        {"sample_token": "b", "scene_token": "one", "timestamp": 1.51, "prev_token": "", "next_token": ""},
    ])
    with pytest.raises(ValueError, match="fallback window"):
        validate_ordered_identities([
            {"sample_token": "a", "scene_token": "one", "timestamp": 1.0, "prev_token": "", "next_token": ""},
            {"sample_token": "b", "scene_token": "one", "timestamp": 1.7, "prev_token": "", "next_token": ""},
        ])


def test_integrated_identity_uses_vad_temporal_record_not_native_info_links():
    reader = SimpleNamespace(records=[{
        "token": "sample-1", "scene_token": "scene-1", "timestamp": 1_500_000,
    }])
    identity = _raw_identity_for_canonical(
        {"meta": {"sample_id": ["sample-1"], "scene_id": ["scene-1"], "timestamp": [1_500_000]}},
        0,
        reader=reader,
        temporal_records={"sample-1": {"prev_idx": "", "next_idx": "sample-2"}},
    )

    assert identity == {
        "sample_token": "sample-1", "scene_token": "scene-1", "timestamp": 1.5,
        "prev_token": "", "next_token": "sample-2",
    }


def test_official_identity_uses_data_info_and_cross_checks_present_metadata():
    identity = extract_official_identity(
        {"token": "sample-1", "scene_token": "scene-1", "timestamp": 123_000_000},
        {"img_metas": [{"timestamp": 123.0}]},
    )

    assert identity == {"sample_token": "sample-1", "scene_token": "scene-1", "timestamp": 123.0, "prev_token": "", "next_token": ""}
    with pytest.raises(ValueError, match="timestamp differs"):
        extract_official_identity(
            {"token": "sample-1", "scene_token": "scene-1", "timestamp": 123_000_000},
            {"img_metas": [{"timestamp": 124.0}]},
        )


def test_official_identity_normalizes_nuscenes_microseconds_to_seconds():
    identity = extract_official_identity(
        {"token": "sample-1", "scene_token": "scene-1", "timestamp": 1_500_000},
        {"img_metas": [{"timestamp": 1.5}]},
    )

    assert identity["timestamp"] == 1.5


def test_official_identity_uses_nuscenes_temporal_record_when_native_info_omits_links():
    identity = extract_official_identity(
        {"token": "sample-1", "scene_token": "scene-1", "timestamp": 1_500_000},
        {"img_metas": [{"timestamp": 1.5}]},
        temporal_record={
            "token": "sample-1", "scene_token": "scene-1", "timestamp": 1_500_000,
            "prev": "", "next": "sample-2",
        },
    )

    assert identity["prev_token"] == ""
    assert identity["next_token"] == "sample-2"


def test_individual_identity_extractors_allow_a_noninitial_temporal_record():
    official = extract_official_identity(
        {"token": "sample-2", "scene_token": "scene-1", "timestamp": 2_000_000},
        {"img_metas": [{"timestamp": 2.0}]},
        temporal_record={
            "token": "sample-2",
            "scene_token": "scene-1",
            "timestamp": 2_000_000,
            "prev": "sample-1",
            "next": "sample-3",
        },
    )
    integrated = parity.extract_identity(
        {
            "img_metas": [{
                "sample_token": "sample-2",
                "scene_token": "scene-1",
                "timestamp": 2.0,
                "prev_token": "sample-1",
                "next_token": "sample-3",
            }]
        }
    )

    assert official["prev_token"] == "sample-1"
    assert integrated["prev_token"] == "sample-1"


def test_integrated_identity_uses_private_wrapper_identity_as_fallback():
    identity = parity.extract_identity(
        {
            "img_metas": [
                {
                    "timestamp": 2.0,
                    "_cwmdrivevla_temporal": {
                        "token": "sample-2",
                        "scene_token": "scene-1",
                        "timestamp": 2.0,
                        "prev_token": "sample-1",
                        "next_token": "sample-3",
                    },
                }
            ]
        }
    )

    assert identity == {
        "sample_token": "sample-2",
        "scene_token": "scene-1",
        "timestamp": 2.0,
        "prev_token": "sample-1",
        "next_token": "sample-3",
    }


@pytest.mark.parametrize(
    ("outer", "private", "match"),
    [
        ({"token": "outer"}, {"token": "private"}, "sample_token.*conflict"),
        (
            {"scene_token": "outer"},
            {"scene_token": "private"},
            "scene_token.*conflict",
        ),
        ({"prev_token": "outer"}, {"prev_token": "private"}, "prev_token.*conflict"),
        ({"timestamp": 2.0}, {"timestamp": 2.01}, "timestamp.*conflict"),
    ],
)
def test_integrated_identity_rejects_outer_private_conflicts(outer, private, match):
    metadata = {
        "token": "sample-2",
        "scene_token": "scene-1",
        "timestamp": 2.0,
        "prev_token": "sample-1",
        "next_token": "sample-3",
    }
    temporal = dict(metadata)
    metadata.update(outer)
    temporal.update(private)
    metadata["_cwmdrivevla_temporal"] = temporal

    with pytest.raises(ValueError, match=match):
        parity.extract_identity({"img_metas": [metadata]})


def test_native_invocation_observer_records_actual_flags_and_private_removal():
    class Native(torch.nn.Module):
        def forward(self, **kwargs):
            return kwargs["img"] + 1

    native = Native()
    batch = {
        "img": torch.tensor([1.0]),
        "img_metas": [{"timestamp": 1.0}],
    }

    result, observation = parity.observe_native_invocation(
        native,
        lambda: native(return_loss=False, rescale=True, **batch),
    )

    torch.testing.assert_close(result, torch.tensor([2.0]))
    assert observation == {
        "return_loss": False,
        "rescale": True,
        "framework_private_metadata_present": False,
    }


def test_native_invocation_observer_rejects_private_metadata_at_native_boundary():
    class Native(torch.nn.Module):
        def forward(self, **_kwargs):
            return None

    native = Native()

    with pytest.raises(CaptureError, match="private temporal metadata"):
        parity.observe_native_invocation(
            native,
            lambda: native(
                return_loss=False,
                rescale=True,
                img_metas=[{"_cwmdrivevla_temporal": {"token": "sample-1"}}],
            ),
        )


def test_strict_contract_requires_actual_native_invocation_evidence():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"][0].pop("invocation")

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "invocation" in errors[0]


def test_comparator_rejects_different_native_invocation_flags():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["samples"][0]["invocation"]["rescale"] = False

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "invocation" in result["errors"][0]


def test_official_temporal_record_prefers_nuscenes_sdk_over_native_info_without_links():
    calls = []
    dataset = SimpleNamespace(nusc=SimpleNamespace(
        get=lambda table, token: calls.append((table, token)) or {
            "token": token, "prev": "", "next": "sample-2",
        }
    ))

    record = _official_temporal_record(dataset, {"token": "sample-1"})

    assert calls == [("sample", "sample-1")]
    assert record["next"] == "sample-2"


def test_framework_canonical_identity_normalizes_collated_raw_microseconds_to_seconds():
    identity = _canonical_identity(
        {
            "meta": {
                "sample_id": ["sample-1"],
                "scene_id": np.asarray(["scene-1"]),
                "timestamp": torch.tensor([1_500_000]),
            }
        },
        0,
    )

    assert identity == {
        "sample_token": "sample-1",
        "scene_token": "scene-1",
        "timestamp": 1.5,
    }


def test_native_unix_second_timestamp_and_canonical_raw_microseconds_normalize_once():
    seconds = 1_538_985_601.234567
    microseconds = 1_538_985_601_234_567
    canonical = _canonical_identity(
        {"meta": {"sample_id": ["sample-1"], "scene_id": ["scene-1"], "timestamp": [microseconds]}},
        0,
    )
    native = parity.extract_identity({
        "img_metas": [{
            "sample_token": "sample-1", "scene_token": "scene-1", "timestamp": seconds,
        }],
    })

    assert canonical["timestamp"] == seconds
    assert native["timestamp"] == seconds


def test_raw_nuscenes_microseconds_are_normalized_only_at_raw_source_boundary():
    seconds = 1_538_985_601.234567
    microseconds = 1_538_985_601_234_567
    assert _normalized_timestamp(microseconds) == pytest.approx(seconds)

    identity = extract_official_identity(
        {"token": "sample-1", "scene_token": "scene-1", "timestamp": microseconds},
        {"img_metas": [{"timestamp": seconds}]},
    )

    assert identity["timestamp"] == pytest.approx(seconds)


def test_integrated_raw_microseconds_cross_check_normalized_canonical_seconds_once():
    seconds = 1_538_985_601.234567
    raw_microseconds = 1_538_985_601_234_567
    reader = SimpleNamespace(records=[{
        "token": "sample-1", "scene_token": "scene-1", "timestamp": raw_microseconds,
    }])

    identity = _raw_identity_for_canonical(
        {"meta": {"sample_id": ["sample-1"], "scene_id": ["scene-1"], "timestamp": [raw_microseconds]}},
        0,
        reader=reader,
        temporal_records={},
    )

    assert identity["timestamp"] == pytest.approx(seconds)


@pytest.mark.parametrize(
    "actual_timestamp",
    [1_538_985_601.244567, 1_538_985_602.234567],
)
def test_timestamp_cross_checks_use_absolute_microsecond_tolerance_only(actual_timestamp):
    seconds = 1_538_985_601.234567
    raw_microseconds = 1_538_985_601_234_567
    with pytest.raises(ValueError, match="timestamp differs"):
        extract_official_identity(
            {"token": "sample-1", "scene_token": "scene-1", "timestamp": raw_microseconds},
            {"img_metas": [{"timestamp": actual_timestamp}]},
        )
    with pytest.raises(ValueError, match="identity differs"):
        _raw_identity_for_canonical(
            {"meta": {"sample_id": ["sample-1"], "scene_id": ["scene-1"], "timestamp": [raw_microseconds]}},
            0,
            reader=SimpleNamespace(records=[{
                "token": "sample-1", "scene_token": "scene-1", "timestamp": int(actual_timestamp * 1_000_000),
            }]),
            temporal_records={},
        )


def test_comparator_rejects_mismatched_recorded_camera_order():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    for artifact in (official, integrated):
        inputs = artifact["samples"][0]["inputs"]
        inputs["image"] = torch.ones(1, 2, 3, 2, 2)
        inputs["projection_matrix"] = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1)
        inputs["image_size"] = torch.tensor([[[2.0, 2.0], [2.0, 2.0]]])
    official["samples"][0]["camera_order"] = ["CAM_FRONT", "CAM_BACK"]
    integrated["samples"][0]["camera_order"] = ["CAM_BACK", "CAM_FRONT"]

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "camera order differs" in result["errors"][0]


def test_native_input_capture_records_all_metadata_except_framework_temporal_state():
    captured = capture_native_inputs(
        {
            "img_metas": [{
                "T_global": np.eye(4, dtype=np.float32),
                "timestamp": 12,
                "sample_idx": "sample-1",
                "token": "sample-1",
                "scene_token": "scene-1",
                "_cwmdrivevla_temporal": {
                    "token": "sample-1",
                    "scene_token": "scene-1",
                },
                "box_type_3d": _MetadataBoxType,
                "box_mode_3d": _MetadataMode.LIDAR,
                "unknown_native_flag": "must-be-compared",
            }]
        }
    )

    metadata = captured["metadata_transforms"]
    assert set(metadata[0]) == {
        "T_global", "timestamp", "sample_idx", "token", "scene_token",
        "box_type_3d", "box_mode_3d", "unknown_native_flag",
    }
    assert metadata[0]["box_type_3d"] == {
        "__python_type__": f"{_MetadataBoxType.__module__}.{_MetadataBoxType.__qualname__}"
    }
    assert metadata[0]["box_mode_3d"] == {
        "__python_enum__": f"{_MetadataMode.__module__}.{_MetadataMode.__qualname__}",
        "name": "LIDAR",
        "value": "lidar",
    }
    assert "_cwmdrivevla_temporal" not in metadata[0]
    with pytest.raises(CaptureError, match=r"inputs\.metadata_transforms\[0\]\.T_global"):
        capture_native_inputs({"img_metas": [{"T_global": object()}]})


def test_comparator_rejects_unknown_img_metas_field_value_difference():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    official["samples"][0]["inputs"]["metadata_transforms"][0][
        "future_native_field"
    ] = "official"
    integrated["samples"][0]["inputs"]["metadata_transforms"][0][
        "future_native_field"
    ] = "integrated"

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert any("future_native_field" in path for path in result["fields"])


@pytest.mark.parametrize(
    ("side", "mutation", "message"),
    [
        ("official", lambda artifact: artifact.update(runner_kind="wrong"), "runner_kind"),
        ("official", lambda artifact: artifact["provenance"].update(upstream_repository_root=""), "provenance"),
        ("integrated", lambda artifact: artifact["samples"][0].update(camera_order=[]), "camera order"),
        ("integrated", lambda artifact: artifact["samples"][0]["inputs"].pop("command"), "required native input"),
        ("integrated", lambda artifact: artifact["samples"][0]["outputs"]["img_bbox"].pop("map_labels_3d"), "required output"),
        ("integrated", lambda artifact: artifact["samples"][0].update(seed=9), "seed"),
    ],
)
def test_comparator_rejects_incomplete_or_incompatible_artifact_contract(side, mutation, message):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    mutation(official if side == "official" else integrated)

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert message in result["errors"][0]


def test_comparator_gates_extended_execution_policy_schema():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["backend_flags"]["autocast_enabled"] = True

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "execution policy" in result["errors"][0]


def test_native_batch_validation_uses_native_img_not_canonical_meta_contract():
    assert _validate_native_batch_size({"img": torch.zeros(1, 6, 3, 2, 2)}) == 1
    assert _validate_native_batch_size({"img": [torch.zeros(1, 6, 3, 2, 2)]}) == 1
    with pytest.raises(ValueError, match="native img"):
        _validate_native_batch_size({"img": torch.zeros(2, 6, 3, 2, 2)})


def test_comparator_accepts_upstream_map_vectors_scores_labels_aliases():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    for artifact in (official, integrated):
        output = artifact["samples"][0]["outputs"]["img_bbox"]
        output["vectors"] = [output.pop("map_pts_3d")[0]]
        output["scores"] = output.pop("map_scores_3d")
        output["labels"] = output.pop("map_labels_3d")

    assert _compare(official, integrated)["status"] == "EXACT_PASS"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda artifact: artifact["samples"][0]["inputs"].update(command=None), "required native input"),
        (lambda artifact: artifact["samples"][0]["inputs"].update(metadata_transforms=[]), "required native input"),
        (lambda artifact: artifact["samples"][0]["outputs"]["img_bbox"].update(final_planning=None), "required output"),
        (lambda artifact: artifact["provenance"].update(upstream_repository_root=[""]), "provenance"),
        (lambda artifact: artifact["seed_policy"].update(resets=["python"]), "seed policy"),
        (lambda artifact: artifact["backend_flags"].update(autocast_enabled=True, autocast_dtype=None), "execution policy"),
        (lambda artifact: artifact["dtype_manifest"].update(sha256="bad"), "dtype manifest"),
    ],
)
def test_contract_rejects_empty_or_incomplete_required_evidence(mutate, message):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    mutate(artifact)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert message in errors[0]


def test_contract_permits_zero_length_tensors_for_present_output_family_fields():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    output = artifact["samples"][0]["outputs"]["img_bbox"]
    output.update(
        boxes_3d=torch.empty(0, 7), scores_3d=torch.empty(0), labels_3d=torch.empty(0, dtype=torch.int64),
        map_pts_3d=torch.empty(0, 2, 2), map_scores_3d=torch.empty(0), map_labels_3d=torch.empty(0, dtype=torch.int64),
        trajs_3d=torch.empty(0, 1, 6, 2), traj_scores=torch.empty(0, 1),
    )

    assert validate_artifact_contract(artifact, expected_runner_kind="official") == []


@pytest.mark.parametrize("replacement", ["vectors", "scores", "labels"])
def test_contract_rejects_mixed_map_output_alias_triplets(replacement):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    output = artifact["samples"][0]["outputs"]["img_bbox"]
    canonical = {
        "vectors": "map_pts_3d",
        "scores": "map_scores_3d",
        "labels": "map_labels_3d",
    }
    output[replacement] = output.pop(canonical[replacement])

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "coherent map output triplet" in errors[0]


def test_contract_accepts_complete_upstream_map_triplet_with_vector_tensor_list():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    output = artifact["samples"][0]["outputs"]["img_bbox"]
    output["vectors"] = [output.pop("map_pts_3d")[0]]
    output["scores"] = output.pop("map_scores_3d")
    output["labels"] = output.pop("map_labels_3d")

    assert validate_artifact_contract(artifact, expected_runner_kind="official") == []


@pytest.mark.parametrize(
    ("target", "value"),
    [
        (("inputs", "image"), "not-a-tensor"),
        (("inputs", "timestamp"), True),
        (("outputs", "final_planning"), 1.0),
        (("outputs", "scores_3d"), False),
    ],
)
def test_contract_rejects_scalar_impostors_for_required_tensor_evidence(target, value):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    section, key = target
    destination = (
        artifact["samples"][0]["inputs"]
        if section == "inputs"
        else artifact["samples"][0]["outputs"]["img_bbox"]
    )
    destination[key] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "required" in errors[0]


@pytest.mark.parametrize(
    "key",
    [
        "upstream_project_root",
        "data_root",
        "native_infos_dir",
        "vad_infos_dir",
        "working_dir",
        "kmeans_root",
        "qwen_overlay",
        "model_type",
    ],
)
def test_contract_requires_every_official_runner_provenance_field(key):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["provenance"].pop(key)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert key in errors[0]


def _dtype_manifest(entries):
    return {
        "entries": entries,
        "sha256": hashlib.sha256(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "counts": {
            "parameters": sum(entry["kind"] == "parameter" for entry in entries),
            "buffers": sum(entry["kind"] == "buffer" for entry in entries),
        },
    }


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [
            {"name": "z", "shape": [1], "dtype": "torch.float32", "kind": "parameter"},
            {"name": "a", "shape": [1], "dtype": "torch.float32", "kind": "buffer"},
        ],
        [
            {"name": "a", "shape": [1], "dtype": "torch.float32", "kind": "parameter"},
            {"name": "a", "shape": [1], "dtype": "torch.float32", "kind": "buffer"},
        ],
        [{"name": "a", "shape": [1], "dtype": "torch.float32", "kind": "buffer"}],
    ],
)
def test_contract_rejects_empty_unsorted_duplicate_or_parameterless_dtype_manifest(entries):
    artifact = _artifact(tensor=torch.tensor([1.0]), manifest=_dtype_manifest(entries))

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "dtype manifest" in errors[0]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("inputs", "image"), torch.empty(1, 1, 3, 0, 2)),
        (("inputs", "projection_matrix"), torch.empty(1, 1, 3, 4)),
        (("inputs", "image_size"), torch.empty(1, 1, 3)),
        (("inputs", "timestamp"), torch.tensor([float("nan")])),
        (("inputs", "ego_status"), torch.empty(1, 0)),
        (("inputs", "command"), torch.empty(0)),
        (("inputs", "history_trajectory"), [torch.empty(3, 2)]),
        (("outputs", "final_planning"), torch.empty(0, 2)),
    ],
)
def test_contract_rejects_empty_or_misshaped_required_input_output_evidence(path, value):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    section, key = path
    target = artifact["samples"][0]["inputs"] if section == "inputs" else artifact["samples"][0]["outputs"]["img_bbox"]
    target[key] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert key in errors[0]


def test_contract_accepts_structured_empty_upstream_map_and_motion_outputs():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    output = artifact["samples"][0]["outputs"]["img_bbox"]
    output.pop("map_pts_3d")
    output.pop("map_scores_3d")
    output.pop("map_labels_3d")
    output.update(
        vectors=[], scores=torch.empty(0), labels=torch.empty(0, dtype=torch.int64),
        boxes_3d=torch.empty(0, 7), scores_3d=torch.empty(0), labels_3d=torch.empty(0, dtype=torch.int64),
        trajs_3d=torch.empty(0, 1, 6, 2), traj_scores=torch.empty(0, 1),
    )

    assert validate_artifact_contract(artifact, expected_runner_kind="official") == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("boxes_3d", torch.empty(0, 6)),
        ("scores_3d", torch.empty(2)),
        ("map_pts_3d", torch.empty(0, 2, 3)),
        ("map_scores_3d", torch.empty(2)),
        ("trajs_3d", torch.empty(1, 1, 6, 3)),
        ("traj_scores", torch.empty(1, 2)),
    ],
)
def test_contract_rejects_inconsistent_structured_output_cardinality(key, value):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"][0]["outputs"]["img_bbox"][key] = value

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert key in errors[0]


def test_comparator_gates_identical_asset_identities_but_not_runner_source_paths():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["provenance"]["source"]["path"] = "/framework/source"
    integrated["provenance"]["assets"]["stage3_checkpoint"]["sha256"] = "x" * 64

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "asset identity" in result["errors"][0]


def test_contract_requires_checkpoint_load_manifest_and_temporal_prefix_chain():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"] = artifact["samples"][:1]
    artifact["checkpoint_load"]["manifest"]["entries"] = []

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "checkpoint" in errors[0] or "at least two" in errors[0]


def test_identity_validation_requires_first_frame_and_contiguous_token_chain():
    with pytest.raises(ValueError, match="first frame"):
        validate_ordered_identities([
            {"sample_token": "a", "scene_token": "one", "timestamp": 1.0, "prev_token": "prior", "next_token": "b"},
            {"sample_token": "b", "scene_token": "one", "timestamp": 1.5, "prev_token": "a", "next_token": ""},
        ])
    with pytest.raises(ValueError, match="token chain"):
        validate_ordered_identities([
            {"sample_token": "a", "scene_token": "one", "timestamp": 1.0, "prev_token": "", "next_token": "b"},
            {"sample_token": "b", "scene_token": "one", "timestamp": 1.5, "prev_token": "wrong", "next_token": ""},
        ])


def test_contract_rejects_incomplete_runtime_execution_and_seed_event_evidence():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"][0]["execution"]["grad_enabled"] = True
    artifact["seed_policy"]["event_order"] = ["before_sample_forward"]

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution" in errors[0] or "seed policy" in errors[0]


def test_comparator_rejects_actual_execution_or_backend_availability_mismatch():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["samples"][0]["execution"]["inference_mode_enabled"] = True

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "execution evidence" in result["errors"][0]
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    integrated["backend_flags"]["cuda_available"] = False
    errors = validate_artifact_contract(integrated, expected_runner_kind="integrated")
    assert "execution policy" in errors[0]


def test_tree_identity_ignores_runtime_cache_and_cross_checkout_mtime(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    for root in (left, right):
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "pkg" / "__pycache__").mkdir()
        (root / "pkg" / "__pycache__" / "model.cpython-311.pyc").write_bytes(b"cache")

    left_identity = parity.tree_identity(left)
    right_identity = parity.tree_identity(right)

    assert left_identity["sha256"] == right_identity["sha256"]
    assert [entry["path"] for entry in left_identity["files"]] == ["pkg/model.py"]


def _plain_live_native_batch(*, use_gt_ego_status: bool = False) -> dict[str, object]:
    return {
        "img": torch.ones(1, 1, 3, 2, 2),
        "projection_mat": torch.eye(4).reshape(1, 1, 4, 4),
        "image_wh": torch.tensor([[[2.0, 2.0]]]),
        "timestamp": torch.tensor([1.0]),
        "img_metas": [{"T_global": torch.eye(4), "timestamp": 1.0}],
        "hist_traj": torch.zeros(1, 4, 2),
        "gt_ego_fut_cmd": torch.tensor([[1.0]]),
        "num_steps": 6,
        "noise": torch.tensor([0.0]),
        "use_gt_ego_status": use_gt_ego_status,
    }


def test_native_input_capture_records_live_controls_and_ignored_gt_only_keys():
    native_batch = _plain_live_native_batch()
    native_batch["gt_bboxes_3d"] = torch.zeros(0, 7)

    captured = capture_native_inputs(native_batch)

    assert captured["num_steps"] == 6
    assert torch.equal(captured["noise"], torch.tensor([0.0]))
    assert captured["use_gt_ego_status"] is False
    assert captured["ignored_gt_only_keys"] == ["gt_bboxes_3d"]
    assert "ego_status" not in captured


def test_native_input_capture_rejects_unknown_non_none_live_key():
    native_batch = _plain_live_native_batch()
    native_batch["unrecognized_runtime_control"] = torch.tensor([1.0])

    with pytest.raises(CaptureError, match="unrecognized_runtime_control"):
        capture_native_inputs(native_batch)


def test_contract_requires_ego_status_only_when_live_control_enables_it():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    for sample in artifact["samples"]:
        sample["inputs"].pop("ego_status")
        sample["inputs"]["use_gt_ego_status"] = False

    assert validate_artifact_contract(artifact, expected_runner_kind="official") == []


def _temporal_observation(index: int, *, runner_kind: str) -> dict[str, object]:
    return _capacity_temporal_observation(index, runner_kind=runner_kind)


def _temporal_tensor_manifest(value):
    return {"kind": "tensor", **parity.tensor_metadata(torch.as_tensor(value))}


def _temporal_cache_snapshot(*, present: bool, generation: int = 0, mask=False):
    slots = {
        "cached_feature": _temporal_tensor_manifest(
            torch.tensor([[float(generation + 1)]])
        ) if present else None,
        "cached_anchor": _temporal_tensor_manifest(
            torch.tensor([[float(generation + 2)]])
        ) if present else None,
        "mask": _temporal_tensor_manifest(torch.tensor([mask])) if present else None,
        "confidence": None,
        "temp_confidence": None,
        "instance_id": None,
        "prev_id": None,
        "metas": None,
    }
    return {"present": present, "slots": slots}


def _capacity_temporal_observation(
    index: int, *, runner_kind: str
) -> dict[str, object]:
    carry = index > 0
    capacities = {"detection": 600, "map": 0, "ego": 1}
    observation: dict[str, object] = {
        "banks": {
            name: {
                "num_temp_instances": capacity,
                "pre_cache": _temporal_cache_snapshot(
                    present=carry and capacity > 0,
                    generation=max(0, index - 1),
                    mask=index > 1,
                ),
                "post_cache": _temporal_cache_snapshot(
                    present=capacity > 0,
                    generation=index,
                    mask=carry,
                ),
                "mask": carry and capacity > 0,
                "calls": {
                    "reset": int(not carry or capacity == 0),
                    "get": 1,
                    "cache": 1,
                },
            }
            for name, capacity in capacities.items()
        },
        "native": {"mask": carry, "carry": carry},
    }
    if runner_kind == "integrated":
        observation["wrapper"] = {
            "layout": [],
            "decision": "carry" if carry else "fresh",
            "reason": "wrapper_continuous" if carry else "fresh_model_no_wrapper_reset",
        }
    return observation


@pytest.mark.parametrize("runner_kind", ["official", "integrated"])
def test_contract_requires_temporal_observation_for_each_bank(runner_kind):
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind=runner_kind)
    artifact["samples"][0]["temporal_observation"] = _temporal_observation(
        0, runner_kind=runner_kind
    )
    artifact["samples"][1]["temporal_observation"] = _temporal_observation(
        1, runner_kind=runner_kind
    )
    del artifact["samples"][1]["temporal_observation"]["banks"]["map"]["calls"]["cache"]

    errors = validate_artifact_contract(artifact, expected_runner_kind=runner_kind)

    assert errors
    assert "temporal observation" in errors[0]


def test_integrated_contract_requires_wrapper_temporal_decision_and_reason():
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    for index, sample in enumerate(artifact["samples"]):
        sample["temporal_observation"] = _temporal_observation(index, runner_kind="integrated")
    del artifact["samples"][1]["temporal_observation"]["wrapper"]["reason"]

    errors = validate_artifact_contract(artifact, expected_runner_kind="integrated")

    assert errors
    assert "temporal observation" in errors[0]


def test_comparator_accepts_fresh_wrapper_without_redundant_first_frame_reset():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    integrated["samples"][0]["temporal_observation"]["wrapper"] = {
        "layout": [["scene-1", "sample-1", 1.0, "", "sample-2"]],
        "decision": "fresh",
        "reason": "fresh_model_no_wrapper_reset",
    }

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS", result["errors"]


def test_comparator_rejects_declared_carry_when_observation_reset_without_native_carry():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    for artifact in (official, integrated):
        for index, sample in enumerate(artifact["samples"]):
            sample["temporal_observation"] = _temporal_observation(
                index, runner_kind=artifact["runner_kind"]
            )
    observed = integrated["samples"][1]["temporal_observation"]
    for bank in observed["banks"].values():
        bank["calls"]["reset"] = 1
        bank["pre_cache"] = {"present": False}
    observed["native"] = {"mask": False, "carry": False}
    observed["wrapper"] = {
        "layout": [], "decision": "reset", "reason": "discontinuous"
    }

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "temporal observation" in result["errors"][0]


def test_comparator_accepts_matching_stateless_map_and_temporal_bank_carry():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    for artifact in (official, integrated):
        for index, sample in enumerate(artifact["samples"]):
            sample["temporal_observation"] = _capacity_temporal_observation(
                index, runner_kind=artifact["runner_kind"]
            )

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS", result["errors"]


@pytest.mark.parametrize(
    "case",
    [
        "first_frame_not_fresh",
        "temporal_bank_lost_cache",
        "stateless_bank_cached",
        "stateless_bank_not_reset",
        "stateless_bank_missing_get",
        "stateless_bank_missing_cache",
    ],
)
def test_comparator_rejects_behavior_incompatible_with_bank_capacity(case):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    for artifact in (official, integrated):
        for index, sample in enumerate(artifact["samples"]):
            sample["temporal_observation"] = _capacity_temporal_observation(
                index, runner_kind=artifact["runner_kind"]
            )
    first = integrated["samples"][0]["temporal_observation"]["banks"]
    second = integrated["samples"][1]["temporal_observation"]["banks"]
    if case == "first_frame_not_fresh":
        first["detection"]["pre_cache"]["present"] = True
    elif case == "temporal_bank_lost_cache":
        second["detection"]["pre_cache"]["present"] = False
    elif case == "stateless_bank_cached":
        second["map"]["post_cache"]["present"] = True
    elif case == "stateless_bank_not_reset":
        second["map"]["calls"]["reset"] = 0
    elif case == "stateless_bank_missing_get":
        second["map"]["calls"]["get"] = 0
    else:
        second["map"]["calls"]["cache"] = 0

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "temporal observation" in result["errors"][0]


@pytest.mark.parametrize("invalid_capacity", [-1, True, 0.5, None])
def test_contract_rejects_invalid_temporal_bank_capacity(invalid_capacity):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    for index, sample in enumerate(artifact["samples"]):
        sample["temporal_observation"] = _capacity_temporal_observation(
            index, runner_kind="official"
        )
    artifact["samples"][1]["temporal_observation"]["banks"]["map"][
        "num_temp_instances"
    ] = invalid_capacity

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "temporal observation" in errors[0]


def test_comparator_exactly_compares_temporal_bank_capacity():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    for artifact in (official, integrated):
        for index, sample in enumerate(artifact["samples"]):
            sample["temporal_observation"] = _capacity_temporal_observation(
                index, runner_kind=artifact["runner_kind"]
            )
    for sample in integrated["samples"]:
        sample["temporal_observation"]["banks"]["detection"][
            "num_temp_instances"
        ] = 601

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "differs between official and integrated" in result["errors"][0]


@pytest.mark.parametrize(
    "entry, needle",
    [
        (
            {"name": "planning_head.weight", "shape": [1, 1], "dtype": "torch.float32", "numel": 2},
            "numel",
        ),
        (
            {"name": "backbone.weight", "shape": [1, 1], "dtype": "torch.float32", "numel": 1},
            "planning_head",
        ),
    ],
)
def test_contract_enforces_checkpoint_manifest_entry_math_and_overlay_names(entry, needle):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    manifest = artifact["checkpoint_load"]["manifest"]
    manifest["entries"] = [entry]
    manifest["sha256"] = hashlib.sha256(
        json.dumps(manifest["entries"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert needle in errors[0]


@pytest.mark.parametrize(
    ("metadata_key", "metadata_value"),
    [
        ("timestamp", float("nan")),
        ("T_global", torch.full((4, 4), float("nan"))),
    ],
)
def test_contract_rejects_non_finite_nested_metadata_transform_evidence(metadata_key, metadata_value):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["samples"][0]["inputs"]["metadata_transforms"] = [
        {metadata_key: metadata_value}
    ]

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "metadata_transforms" in errors[0]


def test_integrated_assets_from_runtime_plan_returns_all_resolved_asset_identities(tmp_path):
    def make_file(name: str) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"asset")
        return path

    stage3 = make_file("stage3.pt")
    occvae = make_file("occvae.pth")
    native_infos = make_file("native.pkl")
    vad_infos = make_file("vad.pkl")
    det_anchor = make_file("det.npy")
    map_anchor = make_file("map.npy")
    motion_anchor = make_file("motion.npy")
    config_path = make_file("config.py")
    vlm_directory = tmp_path / "vlm"
    overlay_path = tmp_path / "overlay"
    project_root = tmp_path / "project"
    for directory, filename in (
        (vlm_directory, "config.json"),
        (overlay_path, "qwen.py"),
        (project_root / "projects" / "mmdet3d_plugin", "model.py"),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_text("x\n", encoding="utf-8")
    decoder = {
        "det_instance_bank": {"anchor": det_anchor},
        "map_instance_bank": {"anchor": map_anchor},
        "motion_anchor": motion_anchor,
    }
    config = SimpleNamespace(SOURCE={"ANN_FILE": native_infos, "CONTEXT_CACHE": vad_infos})
    plan = SimpleNamespace(
        checkpoint=stage3,
        required_assets=[occvae],
        vlm_directory=vlm_directory,
        overlay_path=overlay_path,
        config_path=config_path,
        project_root=project_root,
        official_config={"model": {"planning_head": {"unified_decoder_cfg": decoder}}},
    )

    assets = _assets_from_runtime_plan(config, plan)

    assert set(assets) == {
        "stage3_checkpoint", "occvae", "native_infos", "vad_infos", "anchors",
        "stage1_vlm", "qwen_overlay", "native_config", "native_source_tree",
    }
    assert set(assets["anchors"]) == {"detection", "map", "motion"}


def test_temporal_bank_observer_spies_on_real_reset_get_cache_and_cache_state():
    class FakeBank:
        def __init__(self):
            self.num_temp_instances = 1
            self.cached_feature = None
            self.cached_anchor = None
            self.mask = False

        def reset(self):
            self.cached_feature = None
            self.cached_anchor = None

        def get(self):
            self.mask = self.cached_feature is not None
            return self.cached_feature, self.cached_anchor

        def cache(self):
            self.cached_feature = torch.ones(1)
            self.cached_anchor = torch.ones(1)

    banks = {name: FakeBank() for name in ("detection", "map", "ego")}

    def initial_forward():
        for bank in banks.values():
            bank.reset()
            bank.get()
            bank.cache()
        return "first"

    def carried_forward():
        for bank in banks.values():
            bank.get()
            bank.cache()
        return "second"

    first_result, first = parity.observe_temporal_banks(
        banks,
        initial_forward,
    )
    second_result, second = parity.observe_temporal_banks(
        banks,
        carried_forward,
    )

    assert (first_result, second_result) == ("first", "second")
    for name in banks:
        first_bank = first["banks"][name]
        second_bank = second["banks"][name]
        assert first_bank["num_temp_instances"] == 1
        assert first_bank["pre_cache"]["present"] is False
        assert first_bank["post_cache"]["present"] is True
        assert first_bank["mask"] is False
        assert first_bank["calls"] == {"reset": 1, "get": 1, "cache": 1}
        assert first_bank["post_cache"]["slots"]["cached_feature"]["sha256"] == (
            parity.tensor_metadata(torch.ones(1))["sha256"]
        )
        assert second_bank["num_temp_instances"] == 1
        assert second_bank["pre_cache"] == first_bank["post_cache"]
        assert second_bank["post_cache"]["present"] is True
        assert second_bank["mask"] is True
        assert second_bank["calls"] == {"reset": 0, "get": 1, "cache": 1}
    assert first["native"] == {"mask": False, "carry": False}
    assert second["native"] == {"mask": True, "carry": True}


def test_temporal_bank_observer_records_capacity_and_carries_with_stateless_map():
    class FakeBank:
        def __init__(self, num_temp_instances):
            self.num_temp_instances = num_temp_instances
            self.cached_feature = (
                torch.ones(1) if num_temp_instances > 0 else None
            )
            self.cached_anchor = (
                torch.ones(1) if num_temp_instances > 0 else None
            )
            self.mask = False

        def reset(self):
            self.cached_feature = None
            self.cached_anchor = None

        def get(self):
            self.mask = (
                self.num_temp_instances > 0 and self.cached_feature is not None
            )
            return self.cached_feature, self.cached_anchor

        def cache(self):
            if self.num_temp_instances > 0:
                self.cached_feature = torch.ones(1)
                self.cached_anchor = torch.ones(1)

    banks = {
        "detection": FakeBank(600),
        "map": FakeBank(0),
        "ego": FakeBank(1),
    }

    def forward():
        for bank in banks.values():
            if bank.num_temp_instances == 0:
                bank.reset()
            bank.get()
            bank.cache()

    _result, observation = parity.observe_temporal_banks(banks, forward)

    assert {
        name: record["num_temp_instances"]
        for name, record in observation["banks"].items()
    } == {"detection": 600, "map": 0, "ego": 1}
    map_record = observation["banks"]["map"]
    assert map_record["num_temp_instances"] == 0
    assert map_record["pre_cache"]["present"] is False
    assert map_record["post_cache"]["present"] is False
    assert map_record["pre_cache"]["slots"]["cached_feature"] is None
    assert map_record["post_cache"]["slots"]["cached_anchor"] is None
    assert map_record["mask"] is False
    assert map_record["calls"] == {"reset": 1, "get": 1, "cache": 1}
    assert observation["native"] == {"mask": True, "carry": True}


@pytest.mark.parametrize("reported_mask, expected_carry", [(False, False), (True, True)])
def test_temporal_bank_observer_uses_actual_get_mask_not_pre_cache_claim(reported_mask, expected_carry):
    class FakeBank:
        def __init__(self):
            self.num_temp_instances = 1
            self.cached_feature = torch.ones(1)
            self.cached_anchor = torch.ones(1)
            self.mask = None

        def get(self):
            self.mask = reported_mask
            return self.cached_feature, self.cached_anchor

        def cache(self):
            return None

    banks = {name: FakeBank() for name in ("detection", "map", "ego")}

    def forward():
        for bank in banks.values():
            bank.get()
            bank.cache()

    _result, observation = parity.observe_temporal_banks(
        banks,
        forward,
    )

    assert all(record["pre_cache"]["present"] for record in observation["banks"].values())
    assert all(record["mask"] is reported_mask for record in observation["banks"].values())
    assert observation["native"] == {"mask": expected_carry, "carry": expected_carry}


def _refresh_checkpoint_manifest(artifact):
    manifest = artifact["checkpoint_load"]["manifest"]
    entries = sorted(manifest["entries"], key=lambda entry: entry["name"])
    manifest["entries"] = entries
    manifest["counts"] = {
        "entries": len(entries), "numel": sum(entry["numel"] for entry in entries),
    }
    manifest["sha256"] = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    artifact["checkpoint_load"]["matched"] = len(entries)


@pytest.mark.parametrize(
    ("name", "shape", "numel"),
    [
        ("planning_head.unified_decoder.det_instance_bank.anchor", [900, 11], 9900),
        ("planning_head.unified_decoder.map_instance_bank.anchor", [100, 40], 4000),
        ("planning_head.unified_decoder.motion_anchor", [10, 6, 12, 2], 1440),
    ],
)
def test_contract_requires_exact_released_stage3_anchor_manifest_entries(name, shape, numel):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    entries = artifact["checkpoint_load"]["manifest"]["entries"]
    artifact["checkpoint_load"]["manifest"]["entries"] = [
        entry for entry in entries if entry["name"] != name
    ]
    _refresh_checkpoint_manifest(artifact)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert name in errors[0]


def test_contract_rejects_wrong_released_stage3_anchor_shape_even_when_numel_matches():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    entry = next(
        entry for entry in artifact["checkpoint_load"]["manifest"]["entries"]
        if entry["name"] == "planning_head.unified_decoder.det_instance_bank.anchor"
    )
    entry["shape"] = [9900]
    entry["numel"] = 9900
    _refresh_checkpoint_manifest(artifact)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "det_instance_bank.anchor" in errors[0]


@pytest.mark.parametrize(
    "partial_after_forward",
    [False, True],
)
def test_temporal_bank_observer_requires_complete_pre_and_post_cache_pairs(partial_after_forward):
    class FakeBank:
        def __init__(self):
            self.num_temp_instances = 1
            self.cached_feature = torch.ones(1)
            self.cached_anchor = None if not partial_after_forward else torch.ones(1)
            self.mask = True

        def get(self):
            self.mask = True
            return self.cached_feature, self.cached_anchor

        def cache(self):
            if partial_after_forward:
                self.cached_anchor = None
            else:
                self.cached_anchor = torch.ones(1)

    banks = {name: FakeBank() for name in ("detection", "map", "ego")}

    def forward():
        for bank in banks.values():
            bank.get()
            bank.cache()

    _result, observation = parity.observe_temporal_banks(
        banks,
        forward,
    )

    assert observation["native"] == {"mask": False, "carry": False}


@pytest.mark.parametrize(
    "version_key",
    [
        "flash_attn_version", "torchvision_version", "mmsegmentation_version",
        "nuscenes_devkit_version",
    ],
)
def test_contract_requires_extended_nullable_dependency_version_evidence(version_key):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["backend_flags"].pop(version_key)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution policy" in errors[0]


def test_python_source_tree_identity_excludes_non_python_and_runtime_cache(tmp_path):
    root = tmp_path / "mmdet3d"
    (root / "pkg" / "__pycache__").mkdir(parents=True)
    (root / "__init__.py").write_text("VERSION = 'x'\n", encoding="utf-8")
    (root / "pkg" / "model.py").write_text("MODEL = 1\n", encoding="utf-8")
    (root / "pkg" / "notes.txt").write_text("not source\n", encoding="utf-8")
    (root / "pkg" / "__pycache__" / "model.pyc").write_bytes(b"cache")

    identity = parity.python_source_tree_identity(root)

    assert [entry["path"] for entry in identity["files"]] == ["__init__.py", "pkg/model.py"]


def test_contract_requires_active_mmdet3d_module_and_python_tree_evidence():
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    artifact["provenance"]["source"].pop("active_mmdet3d")

    errors = validate_artifact_contract(artifact, expected_runner_kind="integrated")

    assert errors
    assert "active mmdet3d" in errors[0]


def test_contract_requires_exact_active_mmdet3d_forward_runtime_allowlist():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    allowlist = artifact["provenance"]["source"]["active_mmdet3d"]["forward_runtime_allowlist"]
    allowlist["pairs"][0]["official_sha256"] = "f" * 64

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "allowlist" in errors[0]


def test_comparator_allows_only_pinned_mmdet3d_forward_runtime_adapter_pairs():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS"


def test_comparator_requires_both_pinned_mmdet3d_adapter_paths_to_be_present():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    for artifact in (official, integrated):
        tree = artifact["provenance"]["source"]["active_mmdet3d"]["python_tree"]
        tree["files"] = [
            entry for entry in tree["files"]
            if entry["path"] not in {
                "datasets/custom_3d.py", "datasets/nuscenes_dataset.py",
            }
        ]

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "active mmdet3d" in result["errors"][0]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda artifact: next(
            entry for entry in artifact["provenance"]["source"]["active_mmdet3d"]["python_tree"]["files"]
            if entry["path"] == "datasets/custom_3d.py"
        ).update(sha256="e" * 64),
        lambda artifact: next(
            entry for entry in artifact["provenance"]["source"]["active_mmdet3d"]["python_tree"]["files"]
            if entry["path"] == "__init__.py"
        ).update(sha256="e" * 64),
    ],
)
def test_comparator_rejects_non_pinned_active_mmdet3d_source_difference(mutate):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    active = integrated["provenance"]["source"]["active_mmdet3d"]
    for pair in active["forward_runtime_allowlist"]["pairs"]:
        for entry in active["python_tree"]["files"]:
            if entry["path"] == pair["path"]:
                entry["sha256"] = pair["integrated_sha256"]
    mutate(integrated)

    result = _compare(official, integrated, normalize_active_mmdet3d=False)

    assert result["status"] == "FAIL"
    assert "active mmdet3d" in result["errors"][0]


def test_audited_native_plugin_fixture_pins_the_exact_upstream_and_integrated_surfaces():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)

    official_files = {
        entry["path"]: entry
        for entry in official["provenance"]["assets"]["native_source_tree"]["files"]
    }
    integrated_files = {
        entry["path"]: entry
        for entry in integrated["provenance"]["assets"]["native_source_tree"]["files"]
    }
    official_python = {path for path in official_files if path.endswith(".py")}
    integrated_python = {path for path in integrated_files if path.endswith(".py")}

    assert len(official_python) == 104
    assert len(integrated_python) == 68
    assert official_python & integrated_python == _UNIDRIVEVLA_SHARED_NATIVE_PYTHON_PATHS
    assert official_python - integrated_python == (
        _UNIDRIVEVLA_INPUT_ONLY_UPSTREAM_PYTHON_PATHS
        | {_UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["official_path"]}
    )
    assert integrated_python - official_python == {
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["integrated_path"]
    }
    assert {
        path for path in official_files if not path.endswith(".py")
    } == (
        set(_UNIDRIVEVLA_NATIVE_OP_FILES)
        | set(_UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS)
    )
    assert {
        path for path in integrated_files if not path.endswith(".py")
    } == set(_UNIDRIVEVLA_NATIVE_OP_FILES)
    for path, pair in _UNIDRIVEVLA_ALLOWED_NATIVE_SOURCE_PAIRS.items():
        assert official_files[path]["sha256"] == pair["official_sha256"]
        assert integrated_files[path]["sha256"] == pair["integrated_sha256"]
    assert official_files["datasets/utils.py"]["sha256"] == (
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["sha256"]
    )
    assert integrated_files["models/box_geometry.py"]["sha256"] == (
        _UNIDRIVEVLA_RELOCATED_NATIVE_SOURCE["sha256"]
    )


def test_comparator_accepts_exact_audited_complete_native_plugin_surface():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS", result["errors"]


def test_comparator_accepts_the_exact_real_official_generated_native_op_inventory():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    _install_real_official_generated_native_op_inventory(official)

    result = _compare(official, integrated)

    assert result["status"] == "EXACT_PASS", result["errors"]


@pytest.mark.parametrize("missing_path", _UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS)
def test_official_contract_requires_every_fixed_generated_native_op_path(missing_path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    _install_real_official_generated_native_op_inventory(official)
    tree = official["provenance"]["assets"]["native_source_tree"]
    official["provenance"]["assets"]["native_source_tree"] = _native_source_tree(
        tree["path"],
        [entry for entry in tree["files"] if entry["path"] != missing_path],
    )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native source tree" in result["errors"][0]


def test_integrated_contract_requires_zero_generated_native_op_paths():
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    tree = artifact["provenance"]["assets"]["native_source_tree"]
    artifact["provenance"]["assets"]["native_source_tree"] = _native_source_tree(
        tree["path"],
        [
            *tree["files"],
            _native_source_entry(_UNIDRIVEVLA_OFFICIAL_GENERATED_NATIVE_OP_PATHS[0]),
        ],
    )

    errors = validate_artifact_contract(artifact, expected_runner_kind="integrated")

    assert errors
    assert "native source tree" in errors[0]


@pytest.mark.parametrize(
    ("side", "path"),
    [
        ("official", "ops/build/temp.linux-x86_64-cpython-39/rogue.o"),
        ("integrated", "ops/deformable_aggregation_extra.cpython-310-x86_64-linux-gnu.so"),
    ],
)
def test_comparator_rejects_unlisted_generated_or_extension_native_op_file(side, path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    _install_real_official_generated_native_op_inventory(official)
    artifact = official if side == "official" else integrated
    tree = artifact["provenance"]["assets"]["native_source_tree"]
    artifact["provenance"]["assets"]["native_source_tree"] = _native_source_tree(
        tree["path"], [*tree["files"], _native_source_entry(path)]
    )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native source" in result["errors"][0]


def test_contract_requires_the_actual_loaded_deformable_extension_identity():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    del artifact["provenance"]["source"]["content"]["deformable_aggregation_ext"]

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "deformable" in errors[0]


def test_contract_rejects_non_extension_deformable_module_identity():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["provenance"]["source"]["content"]["deformable_aggregation_ext"][
        "path"
    ] = "/source/deformable_aggregation_ext.py"

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "deformable" in errors[0]


def test_contract_rejects_loaded_deformable_binary_not_present_in_native_source_tree():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["provenance"]["source"]["content"]["deformable_aggregation_ext"][
        "sha256"
    ] = "f" * 64

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "deformable" in errors[0]


def test_comparator_rejects_different_loaded_deformable_extension_binary():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated["provenance"]["source"]["content"]["deformable_aggregation_ext"].update(
        size_bytes=423_729,
        sha256="f" * 64,
    )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "deformable" in result["errors"][0]


def test_active_native_extension_identity_selects_the_package_qualified_plugin_binary(
    tmp_path,
):
    plugin_root = tmp_path / "projects" / "mmdet3d_plugin"
    ops_root = plugin_root / "ops"
    ops_root.mkdir(parents=True)
    native_path = ops_root / "deformable_aggregation_ext.test.so"
    native_path.write_bytes(b"native-extension-bytes")
    qualified_name = "projects.mmdet3d_plugin.ops.deformable_aggregation_ext"
    native_module = ModuleType(qualified_name)
    native_module.__file__ = str(native_path)
    decoy = ModuleType("deformable_aggregation_ext")
    decoy.__file__ = str(tmp_path / "deformable_aggregation_ext.decoy.so")

    identity = parity.active_native_extension_identity(
        plugin_root,
        modules={qualified_name: native_module, "deformable_aggregation_ext": decoy},
    )

    assert identity["size_bytes"] == len(b"native-extension-bytes")
    assert identity["sha256"] == hashlib.sha256(b"native-extension-bytes").hexdigest()


def test_active_native_extension_identity_rejects_top_level_or_out_of_tree_module(
    tmp_path,
):
    plugin_root = tmp_path / "projects" / "mmdet3d_plugin"
    (plugin_root / "ops").mkdir(parents=True)
    outside = tmp_path / "deformable_aggregation_ext.test.so"
    outside.write_bytes(b"outside")
    top_level = ModuleType("deformable_aggregation_ext")
    top_level.__file__ = str(outside)
    qualified_name = "projects.mmdet3d_plugin.ops.deformable_aggregation_ext"
    qualified = ModuleType(qualified_name)
    qualified.__file__ = str(outside)

    with pytest.raises(ValueError, match="package-qualified"):
        parity.active_native_extension_identity(
            plugin_root, modules={"deformable_aggregation_ext": top_level}
        )
    with pytest.raises(ValueError, match="plugin.*ops"):
        parity.active_native_extension_identity(
            plugin_root, modules={qualified_name: qualified}
        )


def test_both_runner_source_summaries_capture_the_actually_imported_extension(
    tmp_path, monkeypatch
):
    plugin_root = tmp_path / "projects" / "mmdet3d_plugin"
    ops_root = plugin_root / "ops"
    ops_root.mkdir(parents=True)
    (plugin_root / "__init__.py").write_text("# plugin\n", encoding="utf-8")
    native_path = ops_root / "deformable_aggregation_ext.test.so"
    native_path.write_bytes(b"runner-native-extension")
    qualified_name = "projects.mmdet3d_plugin.ops.deformable_aggregation_ext"
    native_module = ModuleType(qualified_name)
    native_module.__file__ = str(native_path)
    monkeypatch.setitem(
        sys.modules,
        qualified_name,
        native_module,
    )
    dummy_identity = {
        "path": "/source/dummy.py",
        "size_bytes": 1,
        "mtime_ns": 1,
        "sha256": "d" * 64,
    }
    monkeypatch.setattr(
        official_runner_module, "file_identity", lambda _path: dict(dummy_identity)
    )
    monkeypatch.setattr(
        integrated_runner_module, "file_identity", lambda _path: dict(dummy_identity)
    )

    official = _official_runner_source_summary(tmp_path, {})
    integrated = _integrated_runner_source_summary(
        SimpleNamespace(project_root=tmp_path), {}
    )

    expected = hashlib.sha256(b"runner-native-extension").hexdigest()
    assert official["content"]["deformable_aggregation_ext"]["sha256"] == expected
    assert integrated["content"]["deformable_aggregation_ext"]["sha256"] == expected


@pytest.mark.parametrize(
    ("side", "path"),
    [
        ("official", "models/blocks.py"),
        ("integrated", "losses/planning_loss.py"),
    ],
)
def test_comparator_rejects_missing_shared_forward_native_source(side, path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    artifact = official if side == "official" else integrated
    tree = artifact["provenance"]["assets"]["native_source_tree"]
    tree["files"] = [entry for entry in tree["files"] if entry["path"] != path]

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native_source_tree" in result["errors"][0]


@pytest.mark.parametrize("side", ["official", "integrated"])
def test_comparator_rejects_extra_forward_native_source(side):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    artifact = official if side == "official" else integrated
    artifact["provenance"]["assets"]["native_source_tree"]["files"].append(
        _native_source_entry("models/forward_extra.py")
    )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native_source_tree" in result["errors"][0]


@pytest.mark.parametrize(
    ("mutation", "path"),
    [
        ("missing", "apis/test.py"),
        ("unexpected", "datasets/new_input_reader.py"),
    ],
)
def test_comparator_requires_the_exact_36_file_input_only_upstream_surface(mutation, path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    tree = official["provenance"]["assets"]["native_source_tree"]
    if mutation == "missing":
        tree["files"] = [entry for entry in tree["files"] if entry["path"] != path]
    else:
        tree["files"].append(_native_source_entry(path))

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native_source_tree" in result["errors"][0]


@pytest.mark.parametrize("path", sorted(_UNIDRIVEVLA_ALLOWED_NATIVE_SOURCE_PAIRS))
def test_comparator_rejects_non_pinned_native_source_pair_content(path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    entry = next(
        entry
        for entry in integrated["provenance"]["assets"]["native_source_tree"]["files"]
        if entry["path"] == path
    )
    entry["sha256"] = "f" * 64

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native_source_tree" in result["errors"][0]


@pytest.mark.parametrize(
    ("side", "path"),
    [
        ("official", "datasets/utils.py"),
        ("integrated", "models/box_geometry.py"),
    ],
)
def test_comparator_rejects_non_pinned_box_geometry_relocation(side, path):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _install_audited_native_plugin_trees(official, integrated)
    artifact = official if side == "official" else integrated
    entry = next(
        entry
        for entry in artifact["provenance"]["assets"]["native_source_tree"]["files"]
        if entry["path"] == path
    )
    entry["sha256"] = "f" * 64

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native_source_tree" in result["errors"][0]


@pytest.mark.parametrize("asset_key", ["native_config", "qwen_overlay"])
def test_comparator_rejects_wrong_but_self_consistent_authoritative_code_asset(asset_key):
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    for artifact in (official, integrated):
        asset = artifact["provenance"]["assets"][asset_key]
        if asset_key == "native_config":
            asset.update(size_bytes=1, sha256="f" * 64)
        else:
            asset["files"][0].update(size_bytes=1, sha256="f" * 64)
            artifact["provenance"]["assets"][asset_key] = _native_source_tree(
                asset["path"], asset["files"]
            )

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "authoritative" in result["errors"][0]


def test_normalized_effective_config_digest_is_order_stable_and_path_dtype_safe(tmp_path):
    first = parity.normalized_effective_config_sha256({
        "b": [Path(tmp_path / "overlay.yaml"), torch.float16],
        "a": {"enabled": True, "steps": 6},
    })
    second = parity.normalized_effective_config_sha256({
        "a": {"steps": 6, "enabled": True},
        "b": [Path(tmp_path / "overlay.yaml"), torch.float16],
    })
    changed = parity.normalized_effective_config_sha256({
        "a": {"steps": 7, "enabled": True},
        "b": [Path(tmp_path / "overlay.yaml"), torch.float16],
    })

    assert first == second
    assert first != changed


@pytest.mark.parametrize("field", ["config_paths", "effective_config_sha256", "wrapper_model_type"])
def test_integrated_contract_requires_config_content_and_runtime_class_provenance(field):
    artifact = _artifact(tensor=torch.tensor([1.0]), runner_kind="integrated")
    artifact["provenance"].pop(field)

    errors = validate_artifact_contract(artifact, expected_runner_kind="integrated")

    assert errors
    assert field in errors[0]


@pytest.mark.parametrize(
    "backend_key",
    [
        "cuda_device_name", "cuda_compute_capability", "cuda_total_memory_bytes",
        "cuda_uuid", "deterministic_algorithms_enabled", "cublas_workspace_config",
        "pythonhashseed",
    ],
)
def test_contract_requires_hardware_and_determinism_execution_evidence(backend_key):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["backend_flags"].pop(backend_key)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution policy" in errors[0]


def test_comparator_rejects_different_visible_gpu_identity():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _refresh_checkpoint_manifest(official)
    _refresh_checkpoint_manifest(integrated)
    integrated["backend_flags"]["cuda_device_name"] = "NVIDIA H100"

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "execution policy" in result["errors"][0]


def test_comparator_requires_official_model_and_integrated_native_model_identity_match():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    _refresh_checkpoint_manifest(official)
    _refresh_checkpoint_manifest(integrated)
    integrated["provenance"]["native_model_type"] = "unidrive.OtherNativeModel"

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native model type" in result["errors"][0]


def test_comparator_rejects_different_active_mmdet3d_python_source_content():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    active = integrated["provenance"]["source"]["active_mmdet3d"]
    active["module"]["sha256"] = "f" * 64
    active["python_tree"]["files"][0]["sha256"] = "f" * 64
    active["python_tree"]["sha256"] = "e" * 64

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "active mmdet3d" in result["errors"][0]


def test_integrated_wrapper_observer_calls_layout_and_discontinuity_predicate():
    class FakeWrapper:
        def __init__(self):
            self.calls = []
            self._previous_temporal_layout = (("scene-0", "sample-0", 0.5, "", "sample-1"),)

        def _layout(self, native_batch):
            self.calls.append(("layout", native_batch))
            return (("scene-1", 1.0),)

        def _is_discontinuous(self, layout):
            self.calls.append(("discontinuous", layout))
            return True

    wrapper = FakeWrapper()
    native_batch = {"img_metas": [{"scene_token": "scene-1", "timestamp": 1.0}]}

    observation = parity.observe_integrated_wrapper_decision(wrapper, native_batch)

    assert wrapper.calls == [
        ("layout", native_batch),
        ("discontinuous", (("scene-1", 1.0),)),
    ]
    assert observation == {
        "layout": [["scene-1", 1.0]],
        "decision": "reset",
        "reason": "wrapper_is_discontinuous",
    }


def test_integrated_wrapper_observer_reports_fresh_without_discontinuity_reset():
    class FakeWrapper:
        _previous_temporal_layout = None

        def _layout(self, _native_batch):
            return (("scene-1", "sample-1", 1.0, "", "sample-2"),)

        def _is_discontinuous(self, _layout):
            raise AssertionError("a fresh wrapper must not request a reset")

    observation = parity.observe_integrated_wrapper_decision(
        FakeWrapper(),
        {"img_metas": [{"scene_token": "scene-1", "timestamp": 1.0}]},
    )

    assert observation == {
        "layout": [["scene-1", "sample-1", 1.0, "", "sample-2"]],
        "decision": "fresh",
        "reason": "fresh_model_no_wrapper_reset",
    }


def test_integrated_wrapper_observer_reports_dirty_native_state_reset():
    class FakeWrapper:
        _previous_temporal_layout = None
        _native_temporal_state_dirty = True

        def _layout(self, _native_batch):
            return (("scene-1", "sample-1", 1.0, "", "sample-2"),)

        def _is_discontinuous(self, _layout):
            raise AssertionError("dirty native state must reset independently of layout")

    observation = parity.observe_integrated_wrapper_decision(
        FakeWrapper(),
        {"img_metas": [{"scene_token": "scene-1", "timestamp": 1.0}]},
    )

    assert observation == {
        "layout": [["scene-1", "sample-1", 1.0, "", "sample-2"]],
        "decision": "reset",
        "reason": "wrapper_native_state_dirty",
    }


def test_strict_cli_keeps_numeric_tolerance_as_nonzero_diagnostic_only(tmp_path):
    official_path = tmp_path / "official.pt"
    integrated_path = tmp_path / "integrated.pt"
    output_path = tmp_path / "comparison.json"
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.001]))
    _compare(official, integrated, atol=0.01, rtol=0.0)
    torch.save(official, official_path)
    torch.save(integrated, integrated_path)

    exit_code = parity.main([
        "--official", str(official_path),
        "--integrated", str(integrated_path),
        "--output", str(output_path),
        "--atol", "0.01",
        "--rtol", "0",
    ])

    assert json.loads(output_path.read_text(encoding="utf-8"))["status"] == "NUMERIC_PASS"
    assert exit_code != 0


@pytest.mark.parametrize(
    "mutation",
    [
        lambda backend: backend.update(
            device_type="cpu",
            cuda_available=False,
            cuda_device_name=None,
            cuda_compute_capability=None,
            cuda_total_memory_bytes=None,
            cuda_uuid=None,
        ),
        lambda backend: backend.update(cuda_uuid=None),
        lambda backend: backend.update(cuda_uuid=""),
    ],
)
def test_strict_contract_requires_cuda_with_nonempty_stable_uuid(mutation):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    mutation(artifact["backend_flags"])
    if artifact["backend_flags"]["device_type"] == "cpu":
        for sample in artifact["samples"]:
            sample["execution"]["device_type"] = "cpu"

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution policy" in errors[0]


def test_runtime_hardware_evidence_fails_when_cuda_uuid_is_unavailable(monkeypatch):
    properties = SimpleNamespace(
        name="GPU", major=8, minor=0, total_memory=80_000_000_000, uuid=None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: properties)

    with pytest.raises(RuntimeError, match="UUID"):
        parity.runtime_hardware_evidence(torch.device("cuda:0"))


def test_runtime_hardware_evidence_rejects_non_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with pytest.raises(RuntimeError, match="CUDA"):
        parity.runtime_hardware_evidence(torch.device("cpu"))


def test_native_input_capture_records_gt_only_tensor_bytes_not_just_names():
    native_batch = _plain_live_native_batch()
    native_batch["gt_bboxes_3d"] = torch.tensor([[1.0, -0.0]], dtype=torch.float32)

    captured = capture_native_inputs(native_batch)

    assert torch.equal(
        captured["gt_only_inputs"]["gt_bboxes_3d"],
        native_batch["gt_bboxes_3d"],
    )
    assert captured["gt_only_inputs"]["gt_bboxes_3d"].numpy().tobytes() == (
        native_batch["gt_bboxes_3d"].numpy().tobytes()
    )


def test_native_input_capture_rejects_multiple_nonempty_aliases_for_one_canonical_field():
    native_batch = _plain_live_native_batch()
    native_batch["command"] = torch.tensor([[1.0]])

    with pytest.raises(CaptureError, match="multiple non-null aliases.*command"):
        capture_native_inputs(native_batch)


def test_native_input_capture_excludes_only_framework_temporal_metadata():
    native_batch = _plain_live_native_batch()
    native_batch["img_metas"][0]["_cwmdrivevla_identity"] = {
        "sample_token": "sample-1",
        "scene_token": "scene-1",
    }
    native_batch["img_metas"][0]["_cwmdrivevla_temporal"] = {
        "sample_token": "different-private-value",
    }

    captured = capture_native_inputs(native_batch)

    assert captured["metadata_transforms"][0]["_cwmdrivevla_identity"] == {
        "sample_token": "sample-1",
        "scene_token": "scene-1",
    }
    assert "_cwmdrivevla_temporal" not in captured["metadata_transforms"][0]


def test_temporal_observer_hashes_actual_pre_and_post_cache_tensor_bytes():
    class FakeBank:
        def __init__(self):
            self.num_temp_instances = 1
            self.cached_feature = None
            self.cached_anchor = None
            self.mask = None

        def get(self):
            self.mask = torch.tensor([self.cached_feature is not None])
            return self.cached_feature, self.cached_anchor

        def cache(self):
            self.cached_feature = torch.tensor([[1.0, -0.0]])
            self.cached_anchor = torch.tensor([[2.0]])

    banks = {name: FakeBank() for name in ("detection", "map", "ego")}

    def forward():
        for bank in banks.values():
            bank.get()
            bank.cache()

    _result, first = parity.observe_temporal_banks(banks, forward)
    _result, second = parity.observe_temporal_banks(banks, forward)

    for name in banks:
        first_bank = first["banks"][name]
        second_bank = second["banks"][name]
        assert first_bank["pre_cache"]["slots"]["cached_feature"] is None
        feature = first_bank["post_cache"]["slots"]["cached_feature"]
        assert feature["shape"] == [1, 2]
        assert feature["dtype"] == "torch.float32"
        assert feature["sha256"] == parity.tensor_metadata(
            torch.tensor([[1.0, -0.0]])
        )["sha256"]
        assert second_bank["pre_cache"] == first_bank["post_cache"]


def test_comparator_rejects_self_consistent_cross_runner_temporal_cache_chain_break():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    for artifact in (official, integrated):
        artifact["samples"][1]["temporal_observation"]["banks"]["detection"][
            "pre_cache"
        ]["slots"]["cached_feature"]["sha256"] = "f" * 64

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "preceding post-cache" in result["errors"][0]


def _fake_native_model_state_manifest(value=1.0):
    entry = {
        "name": "planning_head.weight",
        "kind": "parameter",
        "shape": [1],
        "dtype": "torch.float32",
        "numel": 1,
        "sha256": hashlib.sha256(str(value).encode("utf-8")).hexdigest(),
    }
    return {
        "entries": [entry],
        "counts": {"parameters": 1, "buffers": 0, "entries": 1, "numel": 1},
        "sha256": hashlib.sha256(
            json.dumps([entry], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def test_loaded_native_model_state_manifest_hashes_parameter_and_buffer_bytes():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    model.register_buffer("runtime_scale", torch.tensor([2.0]))

    first = parity.model_state_manifest(model)
    with torch.no_grad():
        model[0].weight[0, 0] += 1
    second = parity.model_state_manifest(model)

    assert {entry["kind"] for entry in first["entries"]} == {"parameter", "buffer"}
    assert first["sha256"] != second["sha256"]
    assert first["entries"][0]["sha256"] != second["entries"][0]["sha256"]


def test_comparator_rejects_loaded_native_state_mapping_difference_even_when_shapes_match():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    official["native_model_state"] = _fake_native_model_state_manifest(1.0)
    integrated["native_model_state"] = _fake_native_model_state_manifest(2.0)

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native model state" in result["errors"][0]


def test_comparator_rejects_loaded_native_state_name_mapping_difference():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    integrated_entry = integrated["native_model_state"]["entries"][0]
    integrated_entry["name"] = "planning_head.other_weight"
    integrated["native_model_state"]["sha256"] = hashlib.sha256(
        json.dumps(
            integrated["native_model_state"]["entries"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "native model state" in result["errors"][0]


def test_contract_recomputes_loaded_native_state_digest_from_entries():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["native_model_state"]["sha256"] = "f" * 64

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "native model state" in errors[0]


def test_contract_recomputes_tree_digest_from_entries_instead_of_trusting_claim():
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["provenance"]["assets"]["stage1_vlm"]["sha256"] = "f" * 64

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "tree" in errors[0]


@pytest.mark.parametrize(
    "backend_key",
    [
        "platform_system",
        "platform_release",
        "platform_machine",
        "python_implementation",
        "cuda_driver_version",
    ],
)
def test_strict_contract_requires_platform_and_cuda_driver_evidence(backend_key):
    artifact = _artifact(tensor=torch.tensor([1.0]))
    artifact["backend_flags"].update({
        "platform_system": "Linux",
        "platform_release": "test",
        "platform_machine": "x86_64",
        "python_implementation": "CPython",
        "cuda_driver_version": "12080",
    })
    artifact["backend_flags"].pop(backend_key)

    errors = validate_artifact_contract(artifact, expected_runner_kind="official")

    assert errors
    assert "execution policy" in errors[0]


def test_breaking_strict_evidence_schema_rejects_legacy_v1_artifacts():
    official = _artifact(tensor=torch.tensor([1.0]))
    integrated = _artifact(tensor=torch.tensor([1.0]))
    official["schema_version"] = "unidrivevla-strict-parity/v1"
    integrated["schema_version"] = "unidrivevla-strict-parity/v1"

    result = _compare(official, integrated)

    assert result["status"] == "FAIL"
    assert "schema_version is incompatible" in result["errors"][0]
