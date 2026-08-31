from copy import deepcopy
from pathlib import Path

from cwmdrivevla.models.autovla.configuration import compile_autovla_config


def test_compile_autovla_config_projects_common_sections_without_mutating_input(tmp_path):
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    config = {
        "DATA": {
            "NAME": "navsim",
            "SPLIT": "train",
            "SOURCE": {
                "TYPE": "autovla_json",
                "PATH": "data/navsim/trainval",
                "SENSOR_ROOT": "data/navsim/sensor_blobs/trainval",
            },
            "ASSETS": {
                "TRAIN_METRIC_CACHE": "data/navsim/trainval_metric_cache",
                "VAL_METRIC_CACHE": "data/navsim/navtest_metric_cache",
            },
        },
        "DATALOADER": {"BATCH_SIZE": 2, "NUM_WORKERS": 3},
        "OPTIMIZATION": {"LR": 3.0e-5, "WEIGHT_DECAY": 0.01},
        "TRAINER": {"EPOCHS": 4, "GRADIENT_ACCUMULATION_STEPS": 5},
        "MODEL": {
            "NAME": "AutoVLA",
            "STAGE": "grpo",
            "ASSET_ROOT": str(asset_root),
            "CONFIG": {
                "MODEL": {
                    "USE_COT": True,
                    "PRETRAINED_MODEL_PATH": "Qwen2.5-VL-3B-Instruct",
                    "SFT_MODEL_PATH": "checkpoints/sft.ckpt",
                    "CODEBOOK_CACHE_PATH": "codebook/agent_vocab.pkl",
                    "TRAIN_VISION_BACKBONE": False,
                    "TRAIN_LM_BACKBONE": True,
                    "TRAJECTORY": {
                        "NUM_POSES": 10,
                        "INTERVAL_LENGTH": 0.5,
                        "TIME_HORIZON": 5.0,
                    },
                    "TOKENS": {
                        "ACTION_START_ID": 151665,
                        "IGNORE_INDEX": -100,
                        "ASSISTANT_ID": [151644, 77091],
                    },
                    "VIDEO": {"MIN_PIXELS": 109760, "MAX_PIXELS": 109760},
                },
                "TRAINING": {
                    "SAMPLE": {
                        "MAX_LENGTH": 2048,
                        "TEMPERATURE": 0.9,
                        "TOP_K": 0.0,
                        "TOP_P": 1.0,
                    }
                },
                "RL": {"KL_BETA": 0.04},
                "INFERENCE": {
                    "SAMPLE": {
                        "MAX_LENGTH": 2048,
                        "TEMPERATURE": 0.01,
                        "TOP_K": 0.0,
                        "TOP_P": 1.0,
                    }
                },
            },
        },
    }
    original = deepcopy(config)

    compiled = compile_autovla_config(config)

    assert config == original
    assert compiled["model"]["use_cot"] is True
    assert compiled["model"]["pretrained_model_path"] == str(
        asset_root / "Qwen2.5-VL-3B-Instruct"
    )
    assert compiled["model"]["sft_model_path"] == str(
        asset_root / "checkpoints" / "sft.ckpt"
    )
    assert compiled["model"]["codebook_cache_path"] == str(
        asset_root / "codebook" / "agent_vocab.pkl"
    )
    assert compiled["training"] == {
        "sample": {
            "max_length": 2048,
            "temperature": 0.9,
            "top_k": 0.0,
            "top_p": 1.0,
        },
        "batch_size": 2,
        "num_workers": 3,
        "learning_rate": 3.0e-5,
        "weight_decay": 0.01,
        "epochs": 4,
        "accumulate_grad_batches": 5,
    }
    assert compiled["data"] == {
        "train": {
            "json_dataset_path": "data/navsim/trainval",
            "sensor_data_path": "data/navsim/sensor_blobs/trainval",
            "metric_cache_path": "data/navsim/trainval_metric_cache",
        },
        "val": {"metric_cache_path": "data/navsim/navtest_metric_cache"},
    }
    assert compiled["rl"] == {"kl_beta": 0.04}
    assert compiled["inference"]["sample"]["temperature"] == 0.01


def test_compile_autovla_config_rejects_removed_raw_config_fields(tmp_path):
    config = {
        "MODEL": {
            "NAME": "AutoVLA",
            "ASSET_ROOT": str(tmp_path),
            "CONFIG": {"MODEL": {}, "INFERENCE": {}},
            "OFFICIAL_CONFIG_FILE": "hidden.yaml",
        }
    }

    try:
        compile_autovla_config(config)
    except ValueError as exc:
        assert "OFFICIAL_CONFIG_FILE" in str(exc)
        assert "MODEL.CONFIG" in str(exc)
    else:
        raise AssertionError("removed AutoVLA config-path field was accepted")


def test_compile_autovla_config_requires_existing_asset_root(tmp_path):
    missing = tmp_path / "missing"

    try:
        compile_autovla_config(
            {
                "MODEL": {
                    "NAME": "AutoVLA",
                    "ASSET_ROOT": str(missing),
                    "CONFIG": {"MODEL": {}, "INFERENCE": {}},
                }
            }
        )
    except ValueError as exc:
        assert str(Path(missing)) in str(exc)
    else:
        raise AssertionError("missing AutoVLA asset root was accepted")

