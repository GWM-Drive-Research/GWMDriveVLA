from pathlib import Path
from unittest.mock import patch

import yaml

from cwmdrivevla.datasets import DATASETS, build_dataset
from cwmdrivevla.utils import config as config_module


REPOSITORY = Path(__file__).resolve().parents[1]
BANNED_PUBLIC_MODEL_KEYS = {
    "OFFICIAL_CONFIG_FILE",
    "WORKING_DIRECTORY",
    "NATIVE_CONFIG_STAGE",
    "CHECKPOINT_ROLE",
    "CONFIG_ENV",
}
LEGACY_FLAT_DATA_KEYS = {
    "DATASET",
    "ROOT",
    "SOURCE",
    "SPLIT",
    "INPUTS",
    "TASKS",
    "TRANSFORMS",
}


class _Dataset:
    def __init__(self, config):
        self.config = config


def test_nested_data_is_the_dataset_configuration_without_loader_leakage():
    config = {
        "DATA": {
            "NAME": "ContractDataset",
            "ROOT": "data/example",
            "SOURCE": {"TYPE": "raw"},
        },
        "DATALOADER": {"BATCH_SIZE": 8},
        "MODEL": {"NAME": "ExampleVLA"},
    }

    with patch.dict(DATASETS, {"contract": _Dataset}):
        dataset = build_dataset(config)

    assert dataset.config == {
        "NAME": "ContractDataset",
        "ROOT": "data/example",
        "SOURCE": {"TYPE": "raw"},
    }


def test_legacy_flat_dataset_configuration_remains_supported():
    config = {
        "DATASET": "ContractDataset",
        "ROOT": "legacy/data",
        "DATALOADER": {"BATCH_SIZE": 4},
    }

    with patch.dict(DATASETS, {"contract": _Dataset}):
        dataset = build_dataset(config)

    assert dataset.config["DATASET"] == "ContractDataset"
    assert dataset.config["ROOT"] == "legacy/data"


def test_shared_experiment_data_selector_returns_a_copy():
    source = {"DATA": {"NAME": "nuscenes", "SOURCE": {"TYPE": "raw"}}}

    selected = config_module.experiment_data_config(source)
    selected["SOURCE"]["TYPE"] = "cache"

    assert source["DATA"]["SOURCE"]["TYPE"] == "raw"


def test_maintained_model_experiments_have_one_public_schema_and_no_internal_paths():
    experiment_paths = sorted(
        path
        for model in ("autovla", "drivemoe", "opendrivevla", "unidrivevla")
        for path in (REPOSITORY / "cfgs" / model).glob("*.yaml")
    )
    assert experiment_paths

    failures = []
    for path in experiment_paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = config.get("DATA")
        model = config.get("MODEL")
        if not isinstance(data, dict) or not data.get("NAME"):
            failures.append(f"{path}: missing DATA.NAME")
        exposed_data = sorted(LEGACY_FLAT_DATA_KEYS & set(config))
        if exposed_data:
            failures.append(f"{path}: uses legacy flat dataset keys {exposed_data}")
        if not isinstance(model, dict) or not model.get("NAME"):
            failures.append(f"{path}: missing MODEL.NAME")
            continue
        exposed = sorted(BANNED_PUBLIC_MODEL_KEYS & set(model))
        if exposed:
            failures.append(f"{path}: exposes internal MODEL keys {exposed}")
        text = path.read_text(encoding="utf-8")
        if "/path/to" in text or "/file_system/" in text:
            failures.append(f"{path}: contains a machine-specific placeholder/path")

    assert failures == []


def test_no_tracked_framework_yaml_contains_machine_specific_paths():
    config_root = REPOSITORY / "cfgs"
    config_paths = sorted(
        path
        for path in config_root.rglob("*.yaml")
        if "local" not in path.relative_to(config_root).parts
    )
    assert config_paths

    failures = []
    for path in config_paths:
        text = path.read_text(encoding="utf-8")
        if "/path/to" in text or "/file_system/" in text:
            failures.append(str(path))

    assert failures == []
    assert not (REPOSITORY / "cfgs" / "cluster").exists()


def test_nuscenes_perception_protocols_do_not_require_framework_gt_cache():
    for name in ("map_official_v1.yaml", "motion_official_v1.yaml"):
        path = REPOSITORY / "cfgs" / "evaluation" / "nuscenes" / name
        config = yaml.safe_load(path.read_text(encoding="utf-8"))

        assert "GROUND_TRUTH" not in config["DATA"]
        assert config["DATA"]["GROUND_TRUTH_SOURCE"] == "dataset"
        assert "perception_ground_truth.pkl" not in path.read_text(encoding="utf-8")
