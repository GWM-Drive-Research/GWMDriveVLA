from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from cwmdrivevla.utils.config import ModelConfigError


@pytest.mark.parametrize(
    ("name", "flavor", "config_suffix", "published", "native", "role"),
    [
        (
            "nuscenes_stage1_2b",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage1_2b_no_cotraining.py",
            "stage2",
            "stage1",
            "none",
        ),
        (
            "nuscenes_stage1_8b",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage1_8b_no_cotraining.py",
            "stage2",
            "stage1",
            "none",
        ),
        (
            "nuscenes_stage2_2b",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
            "stage3",
            "stage2",
            "released_stage2_initializer",
        ),
        (
            "nuscenes_stage2_8b",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_8b.py",
            "stage3",
            "stage2",
            "released_stage2_initializer",
        ),
        (
            "nuscenes_stage3_2b_inference",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
            "stage3",
            "stage2",
            "released_stage3_overlay",
        ),
        (
            "nuscenes_stage3_8b_inference",
            "nuscenes",
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_8b.py",
            "stage3",
            "stage2",
            "released_stage3_overlay",
        ),
        (
            "bench2drive_stage1_2b",
            "bench2drive",
            "bench2drive/projects/configs/unidrivevla_b2d_stage1_unified_2b_no_cotraining.py",
            "stage2",
            "stage1",
            "none",
        ),
        (
            "bench2drive_stage2_2b",
            "bench2drive",
            "bench2drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
            "stage3",
            "stage2",
            "released_stage2_initializer",
        ),
        (
            "bench2drive_stage3_2b_inference",
            "bench2drive",
            "bench2drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
            "stage3",
            "stage2",
            "released_full_checkpoint",
        ),
    ],
)
def test_recipe_table_resolves_internal_identity_without_mutation(
    tmp_path, name, flavor, config_suffix, published, native, role
):
    from cwmdrivevla.models.unidrivevla.configuration import resolve_recipe

    asset_root = tmp_path / "assets"
    package_root = tmp_path / "package"
    config = {
        "RECIPE": name,
        "ASSET_ROOT": str(asset_root),
        "ASSETS": {"VLM": "vlm"},
        "CHECKPOINT": "model.pt",
        "NATIVE_OVERRIDES": {"optimizer": {"lr": 1e-5}},
    }
    before = deepcopy(config)

    resolved = resolve_recipe(config, world_size=4, package_root=package_root)

    assert config == before
    assert resolved.recipe.name == name
    assert resolved.recipe.flavor == flavor
    assert resolved.recipe.published_stage == published
    assert resolved.recipe.native_stage == native
    assert resolved.recipe.checkpoint_role == role
    assert resolved.config_path == package_root / config_suffix
    assert resolved.asset_root == asset_root.resolve()
    assert resolved.working_directory == asset_root.resolve()
    assert resolved.runtime_num_gpus == 4
    assert resolved.config_environment["NUM_GPUS"] == "4"
    assert resolved.config_environment["VLM_PRETRAINED_PATH"] == str(
        (asset_root / "vlm").resolve()
    )
    assert len(resolved.source_identity) == 64
    with pytest.raises(TypeError):
        resolved.native_overrides["new"] = True


def test_recipe_derives_single_process_gpu_count_and_bench_project_root(tmp_path):
    from cwmdrivevla.models.unidrivevla.configuration import resolve_recipe

    resolved = resolve_recipe(
        {
            "RECIPE": "bench2drive_stage1_2b",
            "ASSET_ROOT": str(tmp_path),
            "ASSETS": {"PROJECT_ROOT": "Bench2Drive", "VLM": "Qwen"},
        },
        world_size=1,
        package_root=tmp_path / "package",
    )

    project = (tmp_path / "Bench2Drive").resolve()
    assert resolved.working_directory == project
    assert resolved.config_environment["PROJECT_DIR"] == str(project)
    assert resolved.config_environment["NUM_GPUS"] == "1"


@pytest.mark.parametrize(
    "field",
    [
        "FLAVOR",
        "PUBLISHED_STAGE",
        "NATIVE_CONFIG_STAGE",
        "CHECKPOINT_ROLE",
        "OFFICIAL_CONFIG_FILE",
        "WORKING_DIRECTORY",
        "CONFIG_ENV",
        "NUM_GPUS",
    ],
)
def test_recipe_rejects_removed_internal_fields(tmp_path, field):
    from cwmdrivevla.models.unidrivevla.configuration import resolve_recipe

    config = {
        "RECIPE": "nuscenes_stage3_2b_inference",
        "ASSET_ROOT": str(tmp_path),
        field: "legacy",
    }
    with pytest.raises(ModelConfigError, match=field):
        resolve_recipe(config, world_size=2)


def test_recipe_rejects_unknown_name_and_invalid_world_size(tmp_path):
    from cwmdrivevla.models.unidrivevla.configuration import resolve_recipe

    with pytest.raises(ModelConfigError, match="Unknown UniDriveVLA recipe"):
        resolve_recipe(
            {"RECIPE": "unknown", "ASSET_ROOT": str(tmp_path)}, world_size=1
        )
    with pytest.raises(ModelConfigError, match="world size"):
        resolve_recipe(
            {
                "RECIPE": "nuscenes_stage1_2b",
                "ASSET_ROOT": str(tmp_path),
            },
            world_size=0,
        )
