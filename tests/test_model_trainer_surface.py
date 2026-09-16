from __future__ import annotations

import ast
from pathlib import Path

from cwmdrivevla.engine.trainer import BaseTrainer, Trainer
from cwmdrivevla.models import resolve_model_components


ROOT = Path(__file__).parents[1]
OBSOLETE_BASE_METHODS = {
    "forward_native",
    "compute_loss",
    "decode_predictions",
    "_forward_native",
    "_compute_loss",
    "_decode_predictions",
    "_method_is_overridden",
    "_live_legacy_trainer_types",
    "_is_legacy_trainer",
    "_build_optimizers",
    "_build_schedulers",
    "configure_optimizer",
    "configure_optimizers",
    "configure_schedulers",
}


def _tree(relative_path: str) -> ast.Module:
    path = ROOT / relative_path
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name
    )


def test_public_model_surface_has_no_legacy_trainer_tables_or_dispatch():
    tree = _tree("cwmdrivevla/models/__init__.py")
    assigned_names = {
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (
            node.targets if isinstance(node, ast.Assign) else (node.target,)
        )
        if isinstance(target, ast.Name)
    }
    assert assigned_names.isdisjoint({"LEGACY_TRAINER_SPECS", "TRAINER_SPECS"})

    for function_name in ("trainer_class", "build_trainer"):
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        names = {
            node.id for node in ast.walk(function) if isinstance(node, ast.Name)
        }
        assert "resolve_model_components" in names
        assert names.isdisjoint(
            {"LEGACY_TRAINER_SPECS", "TRAINER_SPECS", "_load_symbol"}
        )


def test_base_trainer_exposes_only_the_stable_model_and_optimizer_contracts():
    tree = _tree("cwmdrivevla/engine/trainer.py")
    trainer = _class(tree, "BaseTrainer")
    methods = {
        node.name
        for node in trainer.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert methods.isdisjoint(OBSOLETE_BASE_METHODS)
    assert {"build_optimizer", "build_scheduler"}.issubset(methods)
    assert Trainer is BaseTrainer


def test_model_trainers_extend_hooks_without_replacing_shared_training_lifecycle():
    # Model-specific prediction setup is allowed. What must stay unified is
    # the loop and checkpoint lifecycle, not the count of subclass methods.
    for model_name in ("AutoVLA", "OpenDriveVLA", "DriveMoE", "UniDriveVLA"):
        trainer_class = resolve_model_components(model_name).trainer_class
        assert issubclass(trainer_class, BaseTrainer)
        for method in ("train", "save_checkpoint", "load_checkpoint"):
            assert getattr(trainer_class, method) is getattr(BaseTrainer, method), model_name


def test_opendrivevla_has_no_dedicated_trainer():
    components = resolve_model_components("OpenDriveVLA")
    assert components.trainer_class is BaseTrainer
