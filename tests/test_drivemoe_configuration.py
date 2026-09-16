from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from cwmdrivevla.models.drivemoe.configuration import compile_drivemoe_config


ROOT = Path(__file__).resolve().parents[1]


def test_compile_drivemoe_config_builds_inline_graph_and_resolves_assets(tmp_path):
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    config = {
        "RUN": {"MODE": "eval"},
        "MODEL": {
            "NAME": "DriveMoE",
            "ASSET_ROOT": str(asset_root),
            "CHECKPOINT": "checkpoints/stage2.pt",
            "STATISTICS_PATH": "statistics/b2d.json",
            "CONFIG": {
                "STAGE": 2,
                "PRETRAINED_MODEL_PATH": "paligemma-3b-pt-224",
                "QUANTIZE": False,
                "LORA": False,
                "COND_STEPS": 5,
                "HORIZON_STEPS": 10,
                "NUM_INFERENCE_STEPS": 10,
                "NUM_CAMERA_VIEWS_SELECTED": 5,
                "NUM_SCENARIO_SELECTED": 7,
                "CRITERION": {
                    "_TARGET_": "src.model.DriveMoE.loss.CombinedLoss",
                    "CAMERA_ROUTER_WEIGHT": 5.0,
                },
                "VISION": {
                    "_TARGET_": "src.model.paligemma.siglip.SiglipVisionModel",
                    "CONFIG": {"HIDDEN_SIZE": 1152, "NUM_IMAGE_TOKENS": 768},
                },
                "JOINT": {
                    "_TARGET_": "src.model.DriveMoE.joint_model.JointModel",
                    "CONFIG": {"NUM_SKILL_EXPERTS": "${num_scenario_selected}"},
                },
                "ACTION_LR": 5.0e-6,
                "VLM_LR": 5.0e-6,
            },
        },
    }
    original = deepcopy(config)

    native, compiled = compile_drivemoe_config(config)

    assert config == original
    assert native["CHECKPOINT"] == str(asset_root / "checkpoints" / "stage2.pt")
    assert native["STATISTICS_PATH"] == str(asset_root / "statistics" / "b2d.json")
    assert compiled.stage == 2
    assert compiled.pretrained_model_path == str(asset_root / "paligemma-3b-pt-224")
    assert compiled.criterion._target_ == (
        "cwmdrivevla.models.drivemoe.model.DriveMoE.loss.CombinedLoss"
    )
    assert compiled.vision._target_ == (
        "cwmdrivevla.models.drivemoe.model.paligemma.siglip.SiglipVisionModel"
    )
    assert compiled.joint.config.num_skill_experts == 7
    assert compiled.action_lr == 5.0e-6
    assert compiled.vlm_lr == 5.0e-6


@pytest.mark.parametrize("field", ["OFFICIAL_CONFIG_FILE", "WORKING_DIRECTORY"])
def test_compile_drivemoe_config_rejects_removed_path_fields(tmp_path, field):
    config = {
        "MODEL": {
            "NAME": "DriveMoE",
            "ASSET_ROOT": str(tmp_path),
            "CONFIG": {"STAGE": 2},
            field: "legacy-value",
        }
    }

    with pytest.raises(ValueError, match=field):
        compile_drivemoe_config(config)


@pytest.mark.parametrize(
    "name",
    ["bench2drive_stage1_train.yaml", "bench2drive_stage2_train.yaml"],
)
def test_training_recipe_declares_official_target_without_fixed_accumulation(name):
    config = yaml.safe_load((ROOT / "cfgs" / "drivemoe" / name).read_text())

    assert config["MODEL"]["CONFIG"]["global_batch_size"] == 128
    assert config["MODEL"]["CONFIG"]["per_device_batch_size"] == 8
    assert "GRADIENT_ACCUMULATION_STEPS" not in config["TRAINER"]
