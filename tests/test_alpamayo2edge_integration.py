from pathlib import Path

"""CPU contract checks only: these tests do not load weights or report model scores."""
import json

import numpy as np
import pytest
import torch

from gwmdrivevla.datasets import build_dataset, canonical_collate
from gwmdrivevla.engine.batch import move_to_device
from gwmdrivevla.models.alpamayo2edge.alpamayo2edge import planning_prediction, validate_config
from gwmdrivevla.models.alpamayo2edge.processor import CAMERA_COUNTS, Processor, native_sample


def raw_sample():
    return {
        "image_frames": torch.zeros((22, 1, 3, 4, 4), dtype=torch.uint8),
        "camera_indices": torch.tensor([g for g, n in CAMERA_COUNTS.items() for _ in range(n)]),
        "absolute_timestamps": torch.arange(22, dtype=torch.int64),
        "ego_history_xyz": torch.zeros(1, 20, 3),
        "ego_history_rot": torch.eye(3).expand(1, 20, 3, 3).clone(),
        "nav_text": ["Keep straight"],
    }


def test_output_uses_rotation_yaw_not_height():
    xyz = np.zeros((64, 3), dtype=np.float32)
    xyz[:, 2] = 42
    rotation = np.tile([[0, -1, 0], [1, 0, 0], [0, 0, 1]], (64, 1, 1))
    output = planning_prediction(xyz, rotation)
    assert output["planning"]["trajectory"][0][2] == pytest.approx(np.pi / 2)
    assert output["alpamayo2edge"]["xyz"][0][2] == 42
    assert len(output["planning"]["trajectory"]) == 64
    assert output["planning"]["interval_seconds"] == 0.1


@pytest.mark.parametrize("bad", ["shape", "nonfinite"])
def test_invalid_output_rejected(bad):
    xyz = np.zeros((64, 3))
    if bad == "shape":
        xyz = xyz[:63]
    else:
        xyz[2, 0] = np.nan
    with pytest.raises(ValueError):
        planning_prediction(xyz, np.tile(np.eye(3), (64, 1, 1)))


@pytest.mark.parametrize("bad", ["history", "images", "cameras", "navigation", "coordinate_origin"])
def test_missing_native_information_is_not_fabricated(bad):
    sample = raw_sample()
    if bad == "history":
        sample["ego_history_xyz"] = sample["ego_history_xyz"][:, :19]
    elif bad == "images":
        sample["image_frames"] = sample["image_frames"].float()
    elif bad == "cameras":
        sample["camera_indices"][0] = 6
    elif bad == "navigation":
        sample["nav_text"] = [""]
    else:
        sample["ego_history_xyz"][0, -1, 0] = 10
    with pytest.raises(ValueError):
        native_sample(sample)


def test_future_labels_never_enter_model_inputs_and_raw_images_remain_cpu():
    sample = raw_sample()
    sample["future_trajectory"] = torch.ones(64, 3)
    sample["score"] = 100
    wrapped = native_sample(sample)
    assert "future_trajectory" not in wrapped.data and "score" not in wrapped.data
    moved = move_to_device({"samples": [wrapped]}, torch.device("meta"))
    assert moved["samples"][0].data["image_frames"].device.type == "cpu"


def test_offline_reader_framework_collation_and_processor(tmp_path):
    data = raw_sample()
    np.savez(tmp_path / "raw.npz", **{k: v.numpy() for k, v in data.items() if isinstance(v, torch.Tensor)})
    manifest = tmp_path / "manifest.jsonl"
    row = {"clip_id": "contract-test-not-benchmark", "t0_us": 4000000,
           "nav_text": "Keep straight", "native_npz": "raw.npz",
           "planning_annotation": {"trajectory": [[999, 999]]}}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = build_dataset({"DATA": {"NAME": "physicalai", "SPLIT": "test", "SOURCE": {"PATH": str(manifest)}, "INPUTS": ["physicalai"], "TASKS": {}}})
    batch = canonical_collate([dataset[0], dataset[0]])
    prepared = Processor().prepare(batch, training=False)
    assert len(prepared["samples"]) == 2
    assert prepared["samples"][0].data["image_frames"].shape == (22, 1, 3, 4, 4)
    assert not dataset[0]["targets"]
    assert "planning_annotation" not in prepared["samples"][0].data


def test_incompatible_old_cache_is_not_silently_accepted():
    with pytest.raises(ValueError, match="native raw inputs"):
        native_sample(None)


def test_no_training_or_best_of_six_disguised_as_single_sample():
    with pytest.raises(ValueError, match="inference-only"):
        validate_config({"RUN": {"MODE": "train"}, "MODEL": {"NAME": "Alpamayo2Edge"}})
    with pytest.raises(ValueError, match="minADE_6"):
        validate_config({"MODEL": {"NAME": "Alpamayo2Edge", "CONFIG": {"NUM_TRAJ_SAMPLES": 6}}})


def test_lazy_discovery_without_loading_official_backbone():
    from gwmdrivevla.models import available_models, resolve_model_components
    assert "alpamayo2edge" in available_models()
    parts = resolve_model_components("Alpamayo2Edge")
    assert parts.processor_class is Processor


def test_official_training_route_preserves_recipe(tmp_path, monkeypatch):
    from tools import train
    from gwmdrivevla.models.alpamayo2edge import training

    repo = Path(__file__).resolve().parents[1]
    data = tmp_path / "physical ai"
    model = tmp_path / "edge"
    data.mkdir()
    model.mkdir()
    local = tmp_path / "local.yaml"
    local.write_text(
        f"DATA:\n  SOURCE:\n    ROOT: {str(data.as_posix())!r}\n"
        f"MODEL:\n  ASSET_ROOT: {str(model.as_posix())!r}\n",
        encoding="utf-8",
    )
    launched = []
    monkeypatch.setattr(training, "validate_environment", lambda **kwargs: None)
    monkeypatch.setattr(training, "launch", lambda command: launched.append(command) or 0)
    output = tmp_path / "output"
    args = [
        "--config", str(repo / "cfgs/alpamayo2edge/physicalai_sft.yaml"),
        "--config", str(local), "--output-dir", str(output),
    ]

    assert train.main([*args, "--print-config"]) == 0
    assert not output.exists()
    assert launched[-1][-3:] == ["--cfg", "job", "--resolve"]

    assert train.main(args) == 0
    assert output.is_dir()
    command = launched[-1]
    assert command[2:7] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "8"]
    assert "alpamayo2edge_sft.train_hf" in command
    assert command[command.index("--config-name") + 1] == "sft_joint"
    assert f'data.train_dataset.local_dir="{data.as_posix()}"' in command
    assert f'data.val_dataset.local_dir="{data.as_posix()}"' in command
    assert not any(arg.startswith("trainer.") or arg.startswith("seed=") for arg in command)
