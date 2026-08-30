from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
import tools.unidrivevla_strict_parity as parity

import numpy as np
import pytest
import torch

from tools.unidrivevla_strict_parity import (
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
from tools.verify_unidrivevla_official_weight import (
    _configure_official_paths,
    _official_temporal_record,
    _official_config_environment,
    _plugin_module_name,
    _resolve_upstream_layout,
    _validate_actual_batch_size,
)
from tools.verify_unidrivevla_integrated_weight import (
    _canonical_identity,
    _raw_identity_for_canonical,
    _validate_native_batch_size,
)


class _Box:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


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
        "stage3_checkpoint": {"path": "/assets/stage3.pt", "size_bytes": 1, "mtime_ns": 1, "sha256": "a" * 64},
        "occvae": {"path": "/assets/occvae.pt", "size_bytes": 1, "mtime_ns": 1, "sha256": "b" * 64},
        "native_infos": {"path": "/assets/native.pkl", "size_bytes": 1, "mtime_ns": 1, "sha256": "c" * 64},
        "vad_infos": {"path": "/assets/vad.pkl", "size_bytes": 1, "mtime_ns": 1, "sha256": "d" * 64},
        "anchors": {
            "detection": {"path": "/assets/det.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "e" * 64},
            "map": {"path": "/assets/map.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "f" * 64},
            "motion": {"path": "/assets/motion.npy", "size_bytes": 1, "mtime_ns": 1, "sha256": "0" * 64},
        },
        "stage1_vlm": {"path": "/assets/stage1", "files": [{"path": "config.json", "size_bytes": 1, "mtime_ns": 1, "sha256": "1" * 64}], "sha256": "2" * 64},
        "qwen_overlay": {"path": "/assets/qwen.py", "files": [{"path": "qwen.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "3" * 64}], "sha256": "4" * 64},
        "native_config": {"path": "/assets/native.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "5" * 64},
        "native_source_tree": {"path": "/assets/source", "files": [{"path": "model.py", "size_bytes": 1, "mtime_ns": 1, "sha256": "6" * 64}], "sha256": "7" * 64},
    }
    checkpoint_entries = [
        {"name": "weight", "shape": [1, 1], "dtype": "torch.float32", "numel": 1}
    ]
    def sample(index, identity):
        timestamp = torch.tensor([identity["timestamp"]], dtype=torch.float64)
        return {
            "identity": identity,
            "seed": index,
            "camera_order": ["CAM_FRONT"],
            "temporal_state": "reset" if index == 0 else "carry",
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
            },
            "outputs": {"img_bbox": {
                "final_planning": torch.full((6, 2), value),
                "boxes_3d": torch.zeros(1, 7), "scores_3d": torch.tensor([value]),
                "labels_3d": torch.tensor([0]), "map_pts_3d": torch.zeros(1, 2, 2),
                "map_scores_3d": torch.tensor([value]), "map_labels_3d": torch.tensor([0]),
                "trajs_3d": torch.zeros(1, 1, 6, 2), "traj_scores": torch.zeros(1, 1),
            }},
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "runner_kind": runner_kind,
        "provenance": {
            "upstream_repository_root": "official" if runner_kind == "official" else None,
            "upstream_project_root": "official-project" if runner_kind == "official" else None,
            "config_paths": ["integrated"] if runner_kind == "integrated" else None,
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
            "model_type": "model",
            "native_model_type": "native",
            "assets": assets,
            "source": {"path": "/source", "git_commit": "a" * 40, "git_dirty": False, "tree_sha256": "8" * 64},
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
        },
        "dtype_manifest": manifest or build_dtype_manifest(torch.nn.Linear(1, 1, bias=False)),
        "checkpoint_load": {
            "role": "released_stage3_overlay", "source": assets["stage3_checkpoint"], "matched": 1, "missing": 0,
            "unexpected": 0, "mismatched_shape": 0,
            "manifest": {"entries": checkpoint_entries, "sha256": hashlib.sha256(json.dumps(checkpoint_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(), "counts": {"entries": 1, "numel": 1}},
        },
        "temporal_policy": {"initial_state": "fresh_model_before_first_forward", "first_frame": "reset", "subsequent_frames": "carry", "interval_seconds": 0.5},
        "samples": [sample(index, identity) for index, identity in enumerate(identities)],
    }


def _compare(official, integrated, **kwargs):
    integrated["runner_kind"] = "integrated"
    integrated["provenance"]["config_paths"] = ["integrated"]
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


def test_actual_batch_size_validation_rejects_a_loader_batch_larger_than_one():
    assert _validate_actual_batch_size({"img": torch.zeros(1, 6, 3, 2, 2)}) == 1
    with pytest.raises(ValueError, match="actual DataLoader batch size exactly 1"):
        _validate_actual_batch_size({"img": torch.zeros(2, 6, 3, 2, 2)})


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
            "test": {"data_root": "/path/to/data", "eval_config": {}},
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
        {"meta": {"sample_id": ["sample-1"], "scene_id": ["scene-1"], "timestamp": [1.5]}},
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
        {"token": "sample-1", "scene_token": "scene-1", "timestamp": 123},
        {"img_metas": [{"timestamp": 123}]},
    )

    assert identity == {"sample_token": "sample-1", "scene_token": "scene-1", "timestamp": 123, "prev_token": "", "next_token": ""}
    with pytest.raises(ValueError, match="timestamp differs"):
        extract_official_identity(
            {"token": "sample-1", "scene_token": "scene-1", "timestamp": 123},
            {"img_metas": [{"timestamp": 124}]},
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


def test_framework_canonical_identity_normalizes_collated_microseconds_to_seconds():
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


def test_native_input_capture_prunes_metadata_to_comparable_transform_fields():
    captured = capture_native_inputs(
        {
            "img_metas": [{
                "T_global": np.eye(4, dtype=np.float32),
                "timestamp": 12,
                "random_runtime_class": object(),
            }]
        }
    )

    metadata = captured["metadata_transforms"]
    assert set(metadata[0]) == {"T_global", "timestamp"}
    with pytest.raises(CaptureError, match=r"inputs\.metadata_transforms\[0\]\.T_global"):
        capture_native_inputs({"img_metas": [{"T_global": object()}]})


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
