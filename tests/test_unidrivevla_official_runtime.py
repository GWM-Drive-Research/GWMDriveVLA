from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from cwmdrivevla.engine import DistributedContext
from cwmdrivevla.utils.config import ModelConfigError


def _runtime():
    try:
        return importlib.import_module("cwmdrivevla.models.unidrivevla.official_runtime")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Task7 official runtime is missing: {exc}")


def _single():
    return DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)


def _make_runtime_tree(tmp_path: Path, *, flavor: str = "nuscenes"):
    from cwmdrivevla.models.unidrivevla.configuration import RECIPES

    package_root = tmp_path / "unidrivevla"
    project_root = package_root / flavor
    config_files = [
        package_root / recipe.config_file
        for recipe in RECIPES.values()
        if recipe.flavor == flavor
    ]
    config_file = config_files[0]
    overlay = package_root / "qwenvl3" / "transformers_replace" / "models" / "qwen3_vl" / "modeling_qwen3_vl.py"
    for source in config_files:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# fake config\n", encoding="utf-8")
    overlay.parent.mkdir(parents=True)
    overlay.write_text("VALUE = 1\n", encoding="utf-8")
    work = tmp_path / "artifacts"
    work.mkdir()
    return package_root, project_root, config_file, overlay, work


def _public_model(
    work: Path,
    recipe: str,
    *,
    assets: dict[str, str | Path] | None = None,
    checkpoint: str | Path | None = None,
    overrides: dict | None = None,
):
    model = {
        "NAME": "UniDriveVLA",
        "RECIPE": recipe,
        "ASSET_ROOT": str(work),
        "ASSETS": {name: str(value) for name, value in (assets or {}).items()},
    }
    if checkpoint is not None:
        model["CHECKPOINT"] = str(checkpoint)
    if overrides is not None:
        model["NATIVE_OVERRIDES"] = overrides
    return model


def _touch(path: Path, *, directory: bool = False):
    if directory:
        path.mkdir(parents=True, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"asset")
    return path


def test_snapshot_package_namespaces_uses_a_stable_modules_snapshot(monkeypatch):
    runtime = _runtime()
    package = ModuleType("transformers")
    package.__path__ = []
    ordinary = ModuleType("ordinary")

    class ModulesMutatedDuringIteration(dict):
        def items(self):
            iterator = iter(super().items())
            first = next(iterator)
            self["late_import"] = ModuleType("late_import")
            yield first
            yield from iterator

        def copy(self):
            snapshot = super().copy()
            self["late_import"] = ModuleType("late_import")
            return snapshot

    modules = ModulesMutatedDuringIteration(
        {"transformers": package, "ordinary": ordinary}
    )
    monkeypatch.setattr(runtime, "sys", SimpleNamespace(modules=modules))

    snapshots = runtime._snapshot_package_namespaces()

    assert [module for module, _namespace in snapshots] == [package]
    assert "late_import" in modules


def test_restore_import_state_keeps_new_native_ecosystem_but_removes_python_side_effects(
    monkeypatch,
):
    runtime = _runtime()
    native_root_name = "unidrive_native_fixture"
    native_child_name = f"{native_root_name}._native"
    python_child_name = f"{native_root_name}.helpers"
    side_effect_name = "unidrive_python_side_effect"
    native_root = ModuleType(native_root_name)
    native_root.__path__ = []
    monkeypatch.setitem(sys.modules, native_root_name, native_root)
    modules = dict(sys.modules)
    package_namespaces = ((native_root, dict(native_root.__dict__)),)
    paths = list(sys.path)

    native_child = ModuleType(native_child_name)
    native_child.__file__ = "fixture" + importlib.machinery.EXTENSION_SUFFIXES[0]
    python_child = ModuleType(python_child_name)
    side_effect = ModuleType(side_effect_name)
    monkeypatch.setitem(sys.modules, native_child_name, native_child)
    monkeypatch.setitem(sys.modules, python_child_name, python_child)
    monkeypatch.setitem(sys.modules, side_effect_name, side_effect)
    native_root._native = native_child
    native_root.helpers = python_child

    runtime._restore_import_state(modules, package_namespaces, paths)

    assert sys.modules[native_child_name] is native_child
    assert sys.modules[python_child_name] is python_child
    assert native_root._native is native_child
    assert native_root.helpers is python_child
    assert side_effect_name not in sys.modules


def test_restore_import_state_keeps_bootstrap_package_with_unregistered_native_binary(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    root_name = "unidrive_native_bootstrap_fixture"
    child_name = f"{root_name}.generated"
    package_directory = tmp_path / root_name
    package_directory.mkdir()
    (package_directory / ("bootstrap" + importlib.machinery.EXTENSION_SUFFIXES[0])).touch()
    modules = dict(sys.modules)
    paths = list(sys.path)

    root = ModuleType(root_name)
    root.__path__ = [str(package_directory)]
    root.__file__ = str(package_directory / "__init__.py")
    generated = ModuleType(child_name)
    monkeypatch.setitem(sys.modules, root_name, root)
    monkeypatch.setitem(sys.modules, child_name, generated)
    root.generated = generated

    runtime._restore_import_state(modules, (), paths)

    assert sys.modules[root_name] is root
    assert sys.modules[child_name] is generated
    assert root.generated is generated


def test_restore_import_state_tolerates_broken_partial_namespace_path(monkeypatch):
    runtime = _runtime()
    modules = dict(sys.modules)
    paths = list(sys.path)

    class BrokenNamespacePath:
        def __iter__(self):
            raise KeyError("partially imported parent package")

    partial = ModuleType("unidrive_partial_namespace_fixture")
    partial.__path__ = BrokenNamespacePath()
    monkeypatch.setitem(sys.modules, partial.__name__, partial)

    runtime._restore_import_state(modules, (), paths)

    assert partial.__name__ not in sys.modules


def test_preflight_resolves_selected_nuscenes_assets_without_process_mutation(tmp_path):
    runtime = _runtime()
    package_root, _project_root, _config_file, _overlay, work = _make_runtime_tree(tmp_path)
    vlm = _touch(work / "Qwen3-VL-2B", directory=True)
    _touch(vlm / "model-00001-of-00001.safetensors")
    _touch(vlm / "config.json")
    _touch(vlm / "preprocessor_config.json")
    _touch(vlm / "tokenizer_config.json")
    _touch(vlm / "tokenizer.json")
    occ = _touch(work / "occvae.pth")
    initializer = _touch(work / "stage2.pth")
    det = _touch(work / "data" / "kmeans" / "det.npy")
    map_anchor = _touch(work / "data" / "kmeans" / "map.npy")
    motion = _touch(work / "data" / "kmeans" / "motion.npy")
    official = {
        "model": {
            "planning_head": {
                "pretrained_path": "Qwen3-VL-2B",
                "occworld_vae_path": "occvae.pth",
                "unified_decoder_cfg": {
                    "det_instance_bank": {"anchor": "data/kmeans/det.npy"},
                    "map_instance_bank": {"anchor": "data/kmeans/map.npy"},
                    "motion_anchor": "data/kmeans/motion.npy",
                    "task_select": ["det", "map", "ego", "motion"],
                },
            }
        },
        "load_from": "stage2.pth",
        "runner": {"max_iters": 10},
    }
    original = deepcopy(official)
    before = (Path.cwd(), os.environ.copy(), tuple(sys.path), dict(sys.modules))
    plan = runtime.preflight_runtime(
        {
            "RUN": {"MODE": "train"},
            "MODEL": _public_model(
                work,
                "nuscenes_stage2_2b",
                assets={
                    "VLM": vlm,
                    "OCCVAE": occ,
                    "STAGE1_CHECKPOINT": initializer,
                    "DEEPSPEED": _touch(work / "zero.json"),
                },
            ),
        },
        distributed=_single(),
        package_root=package_root,
        config_loader=lambda _path: official,
    )

    assert official == original
    assert plan.config_path.is_absolute()
    assert plan.working_directory == work.resolve()
    assert plan.vlm_directory == vlm.resolve()
    assert plan.checkpoint == initializer.resolve()
    assert set(plan.required_assets) == {
        occ.resolve(), det.resolve(), map_anchor.resolve(), motion.resolve()
    }
    assert (Path.cwd(), os.environ.copy(), tuple(sys.path), dict(sys.modules)) == before


def test_preflight_bench2drive_does_not_require_occvae_or_unused_plan_assets(tmp_path):
    runtime = _runtime()
    package_root, _project_root, _config_file, _overlay, work = _make_runtime_tree(
        tmp_path, flavor="bench2drive"
    )
    vlm = _touch(work / "vlm", directory=True)
    _touch(vlm / "weights.safetensors")
    _touch(vlm / "config.json")
    _touch(vlm / "preprocessor_config.json")
    _touch(vlm / "tokenizer_config.json")
    _touch(vlm / "tokenizer.json")
    det = _touch(work / "det.npy")
    map_anchor = _touch(work / "map.npy")
    official = {
        "model": {
            "planning_head": {
                "pretrained_path": "vlm",
                "unified_decoder_cfg": {
                    "det_instance_bank": {"anchor": "det.npy"},
                    "map_instance_bank": {"anchor": "map.npy"},
                    "task_select": ["det", "map", "ego"],
                },
            }
        },
        "load_from": None,
    }
    plan = runtime.preflight_runtime(
        {
            "RUN": {"MODE": "train"},
            "MODEL": _public_model(
                work,
                "bench2drive_stage1_2b",
                assets={"VLM": vlm},
            ),
        },
        distributed=_single(),
        package_root=package_root,
        config_loader=lambda _path: official,
    )
    assert set(plan.required_assets) == {det.resolve(), map_anchor.resolve()}


def test_preflight_bench2drive_inference_enables_closed_loop_and_full_checkpoint(
    tmp_path,
):
    runtime = _runtime()
    package_root, _project_root, _config_file, _overlay, work = _make_runtime_tree(
        tmp_path, flavor="bench2drive"
    )
    vlm = _touch(work / "vlm", directory=True)
    for name in (
        "weights.safetensors",
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        _touch(vlm / name)
    checkpoint = _touch(work / "UniDriveVLA_Stage3_Bench2Drive_2B.pt")
    det = _touch(work / "det.npy")
    map_anchor = _touch(work / "map.npy")
    official = {
        "model": {
            "planning_head": {
                "pretrained_path": "vlm",
                "unified_decoder_cfg": {
                    "det_instance_bank": {"anchor": "det.npy"},
                    "map_instance_bank": {"anchor": "map.npy"},
                    "task_select": ["det", "map", "ego"],
                    "with_close_loop": False,
                },
            }
        }
    }

    plan = runtime.preflight_runtime(
        {
            "RUN": {"MODE": "inference"},
            "MODEL": _public_model(
                work,
                "bench2drive_stage3_2b_inference",
                assets={"VLM": vlm},
                checkpoint=checkpoint,
            ),
        },
        distributed=_single(),
        package_root=package_root,
        config_loader=lambda _path: official,
    )

    assert plan.role == "released_full_checkpoint"
    assert plan.checkpoint == checkpoint.resolve()
    assert plan.official_config["model"]["planning_head"]["dataset_type"] == "bench2drive"
    assert plan.official_config["model"]["planning_head"]["unified_decoder_cfg"]["with_close_loop"] is True
    assert set(plan.required_assets) == {det.resolve(), map_anchor.resolve()}


def test_removed_num_gpus_override_fails_before_config_load(tmp_path):
    runtime = _runtime()
    package_root, *_ = _make_runtime_tree(tmp_path)
    called = False

    def loader(_path):
        nonlocal called
        called = True
        return {}

    with pytest.raises(ModelConfigError, match="NUM_GPUS"):
        runtime.preflight_runtime(
            {
                "RUN": {"MODE": "inference"},
                "MODEL": {
                    **_public_model(
                        tmp_path / "artifacts",
                        "nuscenes_stage3_2b_inference",
                    ),
                    "NUM_GPUS": 8,
                },
            },
            distributed=DistributedContext(
                True, 0, 2, 0, torch.device("cpu"), "gloo"
            ),
            package_root=package_root,
            config_loader=loader,
        )
    assert called is False


@pytest.mark.parametrize(
    ("mode", "recipe"),
    [
        ("inference", "nuscenes_stage1_2b"),
        ("train", "nuscenes_stage3_2b_inference"),
    ],
)
def test_recipe_mode_mismatch_is_rejected_before_config_execution(
    tmp_path, mode, recipe
):
    runtime = _runtime()
    package_root, *_ = _make_runtime_tree(tmp_path)
    called = False

    def loader(_path):
        nonlocal called
        called = True
        return {}

    with pytest.raises(ModelConfigError, match="training-only|inference-only"):
        runtime.preflight_runtime(
            {
                "RUN": {"MODE": mode},
                "MODEL": _public_model(tmp_path / "artifacts", recipe),
            },
            distributed=_single(),
            package_root=package_root,
            config_loader=loader,
        )
    assert called is False


def test_transaction_restores_all_mutations_on_overlay_or_body_failure(monkeypatch):
    runtime = _runtime()
    baseline_path = list(sys.path)
    baseline_backend = torch.backends.cudnn.benchmark
    missing = object()
    baseline_projects = sys.modules.get("projects", missing)
    parent = ModuleType("transformers.models.qwen3_vl")
    previous_overlay = ModuleType("prior.overlay")
    parent.modeling_qwen3_vl = previous_overlay
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_vl", parent)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_vl.modeling_qwen3_vl", previous_overlay)
    plan = SimpleNamespace(flavor="nuscenes")

    def mutate_then_fail():
        sys.path.insert(0, "task7-mutated")
        sys.modules["projects"] = ModuleType("projects")
        replacement = ModuleType("replacement")
        sys.modules["transformers.models.qwen3_vl.modeling_qwen3_vl"] = replacement
        parent.modeling_qwen3_vl = replacement
        torch.backends.cudnn.benchmark = not baseline_backend
        raise RuntimeError("overlay failed")

    with pytest.raises(RuntimeError, match="overlay failed"):
        with runtime.transactional_activation(plan, activate=mutate_then_fail):
            pass
    assert sys.path == baseline_path
    if baseline_projects is missing:
        assert "projects" not in sys.modules
    else:
        assert sys.modules["projects"] is baseline_projects
    assert sys.modules["transformers.models.qwen3_vl.modeling_qwen3_vl"] is previous_overlay
    assert parent.modeling_qwen3_vl is previous_overlay
    assert torch.backends.cudnn.benchmark is baseline_backend


@pytest.mark.parametrize(
    ("official_config", "expected_benchmark"),
    [
        ({}, False),
        ({"cudnn_benchmark": False}, False),
        ({"cudnn_benchmark": True}, True),
    ],
)
def test_activate_runtime_normalizes_official_backend_flags_from_opposite_state(
    monkeypatch, tmp_path, official_config, expected_benchmark
):
    runtime = _runtime()
    projects_name = f"{runtime.__package__}.nuscenes.projects"
    bundled_projects = ModuleType(projects_name)
    plugin = ModuleType("projects.mmdet3d_plugin")
    activation = importlib.import_module(
        "cwmdrivevla.vendor.mmdetection3d_1_0_0rc6.activate"
    )
    real_import_module = runtime.importlib.import_module

    def import_module(name):
        if name == projects_name:
            return bundled_projects
        if name == "projects.mmdet3d_plugin":
            return plugin
        return real_import_module(name)

    monkeypatch.setattr(runtime, "_preflight_aliases", lambda *_args: None)
    monkeypatch.setattr(activation, "activate_mmdetection3d", lambda: None)
    monkeypatch.setattr(runtime, "_install_qwen_overlay", lambda _path: None)
    monkeypatch.setattr(runtime, "_install_mmcv_shim", lambda: None)
    monkeypatch.setattr(runtime.importlib, "import_module", import_module)
    monkeypatch.delitem(sys.modules, "projects", raising=False)
    original = (
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
    )
    try:
        torch.backends.cudnn.benchmark = not expected_benchmark
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = True
        plan = SimpleNamespace(
            project_root=tmp_path / "project",
            vendor_root=tmp_path / "vendor",
            flavor="nuscenes",
            overlay_path=tmp_path / "overlay.py",
            official_config=official_config,
        )

        runtime._activate_runtime(plan)

        assert (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
        ) == (expected_benchmark, True, False)
    finally:
        (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
        ) = original


def test_transaction_removes_new_child_module_attribute_from_existing_parent(monkeypatch):
    runtime = _runtime()
    transformers = ModuleType("transformers")
    models = ModuleType("transformers.models")
    transformers.models = models
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.models", models)
    monkeypatch.delitem(sys.modules, "transformers.models.qwen3_vl", raising=False)
    assert not hasattr(models, "qwen3_vl")

    def partial_import():
        child = ModuleType("transformers.models.qwen3_vl")
        sys.modules[child.__name__] = child
        models.qwen3_vl = child
        raise RuntimeError("partial child import")

    with pytest.raises(RuntimeError, match="partial child import"):
        with runtime.transactional_activation(
            SimpleNamespace(flavor="nuscenes"), activate=partial_import
        ):
            pass
    assert "transformers.models.qwen3_vl" not in sys.modules
    assert not hasattr(models, "qwen3_vl")


def test_successful_activation_is_same_flavor_idempotent_and_switch_rejected(monkeypatch):
    runtime = _runtime()
    monkeypatch.setattr(runtime, "_ACTIVE_FLAVOR", None)
    monkeypatch.setattr(runtime, "_ACTIVE_BINDINGS", None)
    calls = []
    plan = SimpleNamespace(flavor="nuscenes")
    with runtime.transactional_activation(plan, activate=lambda: calls.append("activate")):
        pass
    with runtime.transactional_activation(plan, activate=lambda: calls.append("again")):
        pass
    assert calls == ["activate"]
    with pytest.raises(ModelConfigError, match="separate processes"):
        with runtime.transactional_activation(
            SimpleNamespace(flavor="bench2drive"),
            activate=lambda: calls.append("foreign"),
        ):
            pass
    assert calls == ["activate"]


def test_same_flavor_activation_rejects_replaced_runtime_binding(monkeypatch):
    runtime = _runtime()
    monkeypatch.setattr(runtime, "_ACTIVE_FLAVOR", None)
    monkeypatch.setattr(runtime, "_ACTIVE_BINDINGS", None, raising=False)
    owned_projects = ModuleType("projects")
    monkeypatch.setitem(sys.modules, "projects", owned_projects)
    plan = SimpleNamespace(flavor="nuscenes")

    with runtime.transactional_activation(plan, activate=lambda: None):
        pass
    monkeypatch.setitem(sys.modules, "projects", ModuleType("projects"))
    called = False

    def should_not_activate():
        nonlocal called
        called = True

    with pytest.raises(ModelConfigError, match="binding.*replaced"):
        with runtime.transactional_activation(plan, activate=should_not_activate):
            pass
    assert called is False


def test_default_config_loader_leaves_no_new_modules_after_success(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    package_root, _project_root, _config_file, _overlay, work = _make_runtime_tree(
        tmp_path
    )
    vlm = _touch(work / "vlm", directory=True)
    _touch(vlm / "weights.safetensors")
    _touch(vlm / "config.json")
    _touch(vlm / "preprocessor_config.json")
    _touch(vlm / "tokenizer_config.json")
    _touch(vlm / "tokenizer.json")
    occ = _touch(work / "occ.pth")
    det = _touch(work / "det.npy")
    map_anchor = _touch(work / "map.npy")
    fake_root = tmp_path / "fake-python"
    mmcv = fake_root / "mmcv"
    mmcv.mkdir(parents=True)
    (mmcv / "__init__.py").write_text(
        "import sys, types\n"
        "class Config:\n"
        "    @staticmethod\n"
        "    def fromfile(path):\n"
        "        sys.modules['unidrive_preflight_side_effect'] = "
        "types.ModuleType('unidrive_preflight_side_effect')\n"
        "        return {'model': {'planning_head': {"
        f"'pretrained_path': r'{vlm}', 'occworld_vae_path': r'{occ}', "
        "'unified_decoder_cfg': {"
        f"'det_instance_bank': {{'anchor': r'{det}'}}, "
        f"'map_instance_bank': {{'anchor': r'{map_anchor}'}}, "
        "'task_select': ['det', 'map', 'ego']}}}, "
        "'load_from': None}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(fake_root))
    for name in ("mmcv", "unidrive_preflight_side_effect"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    runtime.preflight_runtime(
        {
            "RUN": {"MODE": "train"},
            "MODEL": _public_model(
                work,
                "nuscenes_stage1_2b",
                assets={"VLM": vlm, "OCCVAE": occ},
            ),
        },
        distributed=_single(),
        package_root=package_root,
    )
    assert "mmcv" not in sys.modules
    assert "unidrive_preflight_side_effect" not in sys.modules


def test_real_config_preflight_keeps_mmcv_cv2_importable_in_fresh_process(tmp_path):
    work = _touch(tmp_path / "artifacts", directory=True)
    vlm = _touch(work / "vlm", directory=True)
    for name in (
        "weights.safetensors",
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        _touch(vlm / name)
    occ = _touch(work / "occvae.pth")
    checkpoint = _touch(work / "stage3.pt")
    infos = _touch(work / "data" / "infos", directory=True)
    for name in (
        "kmeans_det_900.npy",
        "kmeans_map_100.npy",
        "kmeans_motion_6.npy",
    ):
        _touch(work / "data" / "kmeans" / name)

    code = r"""
import importlib
from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

if importlib.util.find_spec("mmcv") is None or importlib.util.find_spec("cv2") is None:
    raise SystemExit(77)
try:
    if metadata.version("transformers") != "4.57.1":
        raise SystemExit(77)
except metadata.PackageNotFoundError:
    raise SystemExit(77)

from cwmdrivevla.models.unidrivevla import official_runtime as runtime

work, vlm, occ, checkpoint, infos = map(Path, sys.argv[1:])
runtime.preflight_runtime(
    {
        "RUN": {"MODE": "inference"},
        "MODEL": {
            "NAME": "UniDriveVLA",
            "RECIPE": "nuscenes_stage3_2b_inference",
            "ASSET_ROOT": str(work),
            "ASSETS": {
                "VLM": str(vlm),
                "OCCVAE": str(occ),
                "DATA_INFOS": str(infos),
            },
            "CHECKPOINT": str(checkpoint),
        },
    },
    distributed=SimpleNamespace(enabled=False, world_size=1),
)

parallel = importlib.import_module("mmcv.parallel")
cv2 = importlib.import_module("cv2")
assert parallel.__name__ == "mmcv.parallel"
assert hasattr(cv2.gapi.wip.draw, "Text")
"""
    result = subprocess.run(
        [
            os.environ.get("UNIDRIVEVLA_TEST_PYTHON", sys.executable),
            "-c",
            code,
            str(work),
            str(vlm),
            str(occ),
            str(checkpoint),
            str(infos),
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("requires the pinned UniDriveVLA MMCV/OpenCV environment")
    assert result.returncode == 0, result.stderr


def test_preflight_rejects_incomplete_stage1_tokenizer_assets(tmp_path):
    runtime = _runtime()
    package_root, _project_root, _config_file, _overlay, work = _make_runtime_tree(
        tmp_path
    )
    vlm = _touch(work / "vlm", directory=True)
    _touch(vlm / "weights.safetensors")
    _touch(vlm / "config.json")
    _touch(vlm / "preprocessor_config.json")
    _touch(vlm / "tokenizer_config.json")
    occ = _touch(work / "occ.pth")
    official = {
        "model": {
            "planning_head": {
                "pretrained_path": str(vlm),
                "occworld_vae_path": str(occ),
                "unified_decoder_cfg": {"task_select": ["ego"]},
            }
        }
    }
    with pytest.raises(ModelConfigError, match="tokenizer.json|vocab.*merges"):
        runtime.preflight_runtime(
            {
                "RUN": {"MODE": "train"},
                "MODEL": _public_model(
                    work,
                    "nuscenes_stage1_2b",
                    assets={"VLM": vlm, "OCCVAE": occ},
                ),
            },
            distributed=_single(),
            package_root=package_root,
            config_loader=lambda _path: official,
        )


def test_default_config_loader_leaves_no_new_modules_after_failure(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    package_root, *_ = _make_runtime_tree(tmp_path)
    side_effect = "unidrive_failed_preflight_side_effect"
    monkeypatch.delitem(sys.modules, side_effect, raising=False)

    def failing_loader(_path):
        sys.modules[side_effect] = ModuleType(side_effect)
        raise RuntimeError("config execution failed")

    monkeypatch.setattr(runtime, "_default_config_loader", failing_loader)
    with pytest.raises(RuntimeError, match="config execution failed"):
        runtime.preflight_runtime(
            {
                "RUN": {"MODE": "train"},
                "MODEL": _public_model(
                    tmp_path / "artifacts", "nuscenes_stage1_2b"
                ),
            },
            distributed=_single(),
            package_root=package_root,
        )
    assert side_effect not in sys.modules


class _Built(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.planning_head = torch.nn.Linear(2, 2)
        self.events = []

    def init_weights(self):
        self.events.append("init")


@pytest.mark.parametrize(
    ("role", "expected_checkpoint"),
    [
        ("none", None),
        ("released_stage2_initializer", "initializer.pt"),
        ("released_stage3_overlay", "final.pt"),
    ],
)
def test_construction_initializes_then_loads_exactly_one_role(role, expected_checkpoint):
    runtime = _runtime()
    native = _Built()
    calls = []
    plan = SimpleNamespace(
        role=role,
        checkpoint=None if expected_checkpoint is None else Path(expected_checkpoint),
        official_config={"model": {"type": "UniDriveVLA"}, "train_cfg": None, "test_cfg": None},
    )
    result = runtime.build_native_model(
        plan,
        build_detector=lambda *args, **kwargs: native,
        checkpoint_loader=lambda model, path, **kwargs: calls.append((model, Path(path), kwargs)),
    )
    assert result is native
    assert native.events == ["init"]
    if expected_checkpoint is None:
        assert calls == []
    else:
        assert calls == [(native, Path(expected_checkpoint), {"role": role, "strict": False})]


def test_official_overlay_is_atomic_and_requires_meaningful_shape_compatible_match(tmp_path):
    runtime = _runtime()
    native = _Built()
    before = deepcopy(native.state_dict())
    bad = tmp_path / "bad.pt"
    torch.save({"module": {"planning_head.weight": torch.ones(3, 3)}}, bad)
    with pytest.raises(ModelConfigError, match="shape"):
        runtime.load_official_checkpoint(
            native, bad, role="released_stage3_overlay", strict=False
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)

    zero = tmp_path / "zero.pt"
    torch.save({"module": {"planning_head.unrelated": torch.ones(1)}}, zero)
    with pytest.raises(ModelConfigError, match="zero meaningful"):
        runtime.load_official_checkpoint(
            native, zero, role="released_stage3_overlay", strict=False
        )

    good = tmp_path / "good.pt"
    target = torch.full_like(native.planning_head.weight, 7.0)
    torch.save({"module": {"module.planning_head.weight": target}}, good)
    incompatible = runtime.load_official_checkpoint(
        native, good, role="released_stage3_overlay", strict=False
    )
    torch.testing.assert_close(native.planning_head.weight, target)
    assert "planning_head.bias" in incompatible.missing_keys


def test_official_checkpoint_load_retains_one_pass_structural_report(tmp_path, monkeypatch):
    """Parity evidence must reuse the one checkpoint load, not read it again."""

    runtime = _runtime()
    native = _Built()
    checkpoint = tmp_path / "overlay.pt"
    state = {"module.planning_head.weight": torch.full_like(native.planning_head.weight, 3.0)}
    calls = []

    def load_once(path, *, map_location, **kwargs):
        calls.append((Path(path), map_location, kwargs))
        return {"module": state}

    monkeypatch.setattr(runtime.torch, "load", load_once)

    incompatible = runtime.load_official_checkpoint(
        native, checkpoint, role="released_stage3_overlay", strict=False
    )

    assert len(calls) == 1
    assert incompatible.missing_keys == ["planning_head.bias"]
    report = native._cwmdrivevla_checkpoint_load_report
    entries = [
        {
            "name": "planning_head.weight", "shape": [2, 2],
            "dtype": "torch.float32", "numel": 4,
        }
    ]
    assert dict(report) == {
        "role": "released_stage3_overlay", "matched": 1, "missing": 1,
        "unexpected": 0, "mismatched_shape": 0,
        "manifest": report["manifest"],
    }
    assert [dict(entry) for entry in report["manifest"]["entries"]] == [
        {**entries[0], "shape": (2, 2)}
    ]
    assert report["manifest"]["sha256"] == hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert dict(report["manifest"]["counts"]) == {"entries": 1, "numel": 4}


def test_stage3_loader_allowlists_builtin_set_while_remaining_weights_only(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    native = _Built()
    checkpoint = tmp_path / "stage3-with-set.pt"
    torch.save(
        {
            "module": {
                "planning_head.weight": torch.full_like(
                    native.planning_head.weight, 5.0
                )
            },
            "meta": {"classes": {"car", "bus"}},
        },
        checkpoint,
    )
    real_load = runtime.torch.load
    baseline_safe_globals = list(runtime.torch.serialization.get_safe_globals())
    calls = []

    def observed_load(*args, **kwargs):
        active = list(runtime.torch.serialization.get_safe_globals())
        calls.append((dict(kwargs), active))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(runtime.torch, "load", observed_load)

    runtime.load_official_checkpoint(
        native,
        checkpoint,
        role="released_stage3_overlay",
        strict=False,
    )

    assert len(calls) == 1
    kwargs, active_safe_globals = calls[0]
    assert kwargs == {"map_location": "cpu", "weights_only": True}
    assert [
        value for value in active_safe_globals if value not in baseline_safe_globals
    ] == [set]
    assert set(runtime.torch.serialization.get_safe_globals()) == set(
        baseline_safe_globals
    )
    torch.testing.assert_close(
        native.planning_head.weight,
        torch.full_like(native.planning_head.weight, 5.0),
    )


def test_official_loader_rejects_framework_resume_envelope_before_mutation(tmp_path):
    runtime = _runtime()
    native = _Built()
    before = deepcopy(native.state_dict())
    checkpoint = tmp_path / "framework.pt"
    torch.save(
        {"model": native.state_dict(), "optimizers": [], "schedulers": [], "scaler": {}, "global_step": 1},
        checkpoint,
    )
    with pytest.raises(ModelConfigError, match="framework.*resume"):
        runtime.load_official_checkpoint(
            native, checkpoint, role="released_stage3_overlay", strict=False
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)


def test_mmcv_initializer_state_dict_normalizes_prefix_and_strict_mode(tmp_path):
    runtime = _runtime()
    native = _Built()
    checkpoint = tmp_path / "initializer.pth"
    target = torch.full_like(native.planning_head.weight, 4.0)
    torch.save(
        {"state_dict": {"_orig_mod.planning_head.weight": target}}, checkpoint
    )
    incompatible = runtime.load_official_checkpoint(
        native, checkpoint, role="released_stage2_initializer", strict=False
    )
    torch.testing.assert_close(native.planning_head.weight, target)
    assert incompatible.missing_keys == ["planning_head.bias"]

    native = _Built()
    before = deepcopy(native.state_dict())
    with pytest.raises(RuntimeError, match="Missing key"):
        runtime.load_official_checkpoint(
            native, checkpoint, role="released_stage2_initializer", strict=True
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)


def test_checkpoint_prefix_collision_is_rejected_before_any_write(tmp_path):
    runtime = _runtime()
    native = _Built()
    before = deepcopy(native.state_dict())
    checkpoint = tmp_path / "collision.pt"
    torch.save(
        {
            "module": {
                "planning_head.weight": torch.ones_like(native.planning_head.weight),
                "module.planning_head.weight": torch.zeros_like(native.planning_head.weight),
            }
        },
        checkpoint,
    )
    with pytest.raises(ModelConfigError, match="collision"):
        runtime.load_official_checkpoint(
            native, checkpoint, role="released_stage3_overlay", strict=False
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)


def test_stage3_overlay_rejects_matching_non_planning_keys_before_any_write(tmp_path):
    runtime = _runtime()
    native = _Built()
    native.backbone = torch.nn.Linear(2, 2)
    before = deepcopy(native.state_dict())
    checkpoint = tmp_path / "overbroad.pt"
    torch.save(
        {
            "module": {
                "planning_head.weight": torch.full_like(
                    native.planning_head.weight, 4.0
                ),
                "backbone.weight": torch.full_like(native.backbone.weight, 9.0),
            }
        },
        checkpoint,
    )
    with pytest.raises(ModelConfigError, match="planning_head-only"):
        runtime.load_official_checkpoint(
            native, checkpoint, role="released_stage3_overlay", strict=False
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)


def test_stage3_overlay_rejects_foreign_non_planning_keys_before_any_write(tmp_path):
    runtime = _runtime()
    native = _Built()
    before = deepcopy(native.state_dict())
    checkpoint = tmp_path / "foreign-key.pt"
    torch.save(
        {
            "module": {
                "planning_head.weight": torch.full_like(
                    native.planning_head.weight, 4.0
                ),
                "totally_foreign.weight": torch.ones(1),
            }
        },
        checkpoint,
    )
    with pytest.raises(ModelConfigError, match="planning_head-only"):
        runtime.load_official_checkpoint(
            native, checkpoint, role="released_stage3_overlay", strict=False
        )
    for name, value in before.items():
        torch.testing.assert_close(native.state_dict()[name], value)
