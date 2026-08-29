from __future__ import annotations

from pathlib import Path

import pytest

from cwmdrivevla.models.opendrivevla.official_runtime import vision_tower_test_mode
from cwmdrivevla.utils.config import load_config


@pytest.mark.parametrize("mode", ["inference", "evaluation", "eval", "predict", "test"])
def test_inference_modes_use_official_vision_test_path(mode):
    assert vision_tower_test_mode({"RUN": {"MODE": mode}})


@pytest.mark.parametrize("config", [{}, {"RUN": {"MODE": "train"}}])
def test_training_modes_keep_official_vision_train_path(config):
    assert not vision_tower_test_mode(config)


def test_tracked_inference_config_locks_the_measured_parity_gate():
    config = load_config(
        Path(__file__).parents[1] / "cfgs/opendrivevla/nuscenes_inference.yaml"
    )

    assert config["DATALOADER"] == {
        "BATCH_SIZE": 1,
        "NUM_WORKERS": 0,
        "MAX_SAMPLES": 100,
        "SHUFFLE": False,
        "EVAL_SAMPLER": "scene_contiguous",
    }
    assert config["MODEL"]["ATTN_IMPLEMENTATION"] == "sdpa"
    assert config["MODEL"]["AUTOCAST_DTYPE"] == "bfloat16"
    assert config["TRAINER"]["AMP_DTYPE"] == "bfloat16"
    assert config["TRAINER"]["MODEL_DTYPE"] == "bfloat16"
    assert config["TRAINER"]["BROADCAST_MODEL_ON_INIT"] is False
