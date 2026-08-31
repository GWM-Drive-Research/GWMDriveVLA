from __future__ import annotations

from collections import OrderedDict
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.utils.config import ModelConfigError


def _entry():
    return importlib.import_module("cwmdrivevla.models.drivemoe.drivemoe")


@pytest.fixture
def isolated_eval_resolver_ownership():
    ownership = _entry()._OWN_EVAL_RESOLVERS
    snapshot = ownership.copy()
    try:
        yield
    finally:
        ownership.clear()
        ownership.update(snapshot)
        assert ownership == snapshot


def _single_context() -> DistributedContext:
    return DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)


def _statistics() -> dict[str, tuple[float, float]]:
    return {
        "speed": (0.0, 10.0),
        "acceleration": (-10.0, 10.0),
        "angular_velocity": (-1.0, 1.0),
        "theta": (-3.2, 3.2),
        "fur_x": (-10.0, 10.0),
        "fur_y": (-20.0, 20.0),
        "command_far_x": (0.0, 100.0),
        "command_far_y": (-10.0, 10.0),
    }


def _config(mode: str = "train", **model_values: Any) -> dict[str, Any]:
    return {
        "RUN": {"MODE": mode},
        "MODEL": {
            "NAME": "DriveMoE",
            "INTERVAL_SECONDS": 0.2,
            "STATISTICS": _statistics(),
            "USE_8BIT_OPTIMIZER": False,
            **model_values,
        },
        "TRAINER": {"AMP": False, "MODEL_DTYPE": "float32"},
    }


class _Leaf(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([value, value + 0.5]))


class _Mixtures(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action = _Leaf(4.0)
        self.proprio = _Leaf(5.0)
        self.vlm = _Leaf(6.0)

    def __getitem__(self, name: str):
        return getattr(self, name)


class _Joint(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mixtures = _Mixtures()
        self.action_router = _Leaf(7.0)


class _RecordingNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = _Leaf(0.0)
        self.vision_tower = _Leaf(1.0)
        self.multi_modal_projector = _Leaf(2.0)
        self.camera_router = _Leaf(3.0)
        self.view_embeddings = _Leaf(3.5)
        self.action_encoder = _Leaf(8.0)
        self.action_decoder = _Leaf(9.0)
        self.proprio_encoder = _Leaf(10.0)
        self.joint_model = _Joint()
        self.events: list[Any] = []
        self.forward_calls: list[dict[str, Any]] = []
        self.infer_calls: list[dict[str, Any]] = []

    @property
    def trainable_gemma_parameters(self):
        return list(self.joint_model.mixtures.vlm.parameters())

    def forward(self, **batch):
        self.forward_calls.append(batch)
        return (
            torch.tensor(7.0, requires_grad=True),
            torch.tensor(2.0, requires_grad=True),
            torch.tensor(3.0, requires_grad=True),
            torch.tensor(4.0, requires_grad=True),
        )

    def infer_action(self, **batch):
        self.infer_calls.append(batch)
        return (
            torch.zeros((1, 2, 2), dtype=torch.bfloat16),
            torch.tensor([[0.0, 3.0, 1.0]]),
            [torch.tensor([[5.0, 1.0]]), torch.tensor([[0.0, 7.0]])],
        )

    def tie_action_proprio_weights(self):
        self.events.append("tie")

    def freeze_unused_weights(self):
        self.events.append("freeze_unused")

    def freeze_all_weights(self):
        self.events.append("freeze_all")


def _official(stage: int = 2, **values: Any) -> dict[str, Any]:
    return {
        "stage": stage,
        "horizon_steps": 2,
        "cond_steps": 5,
        "train_vlm": True,
        "lora": False,
        "quantize": False,
        "n_updates": 23,
        "max_grad_norm": 1.25,
        **values,
    }


def _injected_model(
    *,
    stage: int = 2,
    mode: str = "train",
    native: _RecordingNative | None = None,
    **model_values: Any,
):
    entry = _entry()
    return entry.DriveMoEModel(
        _config(mode, **model_values),
        native_model=native or _RecordingNative(),
        model_processor=object(),
        official_config=_official(stage),
        statistics=_statistics(),
    )


def test_entry_is_dependency_light_and_resolves_convention_components():
    code = r"""
import json, sys
from cwmdrivevla.models import resolve_model_components
components = resolve_model_components('DriveMoE')
heavy_prefixes = (
    'hydra', 'omegaconf', 'transformers', 'einops', 'bitsandbytes',
    'cwmdrivevla.models.drivemoe.model.',
)
print(json.dumps({
    'model': components.model_class.__name__,
    'processor': components.processor_class.__name__,
    'trainer': components.trainer_class.__name__,
    'heavy': sorted(name for name in sys.modules if name.startswith(heavy_prefixes)),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "model": "DriveMoEModel",
        "processor": "DriveMoEProcessor",
        "trainer": "DriveMoETrainer",
        "heavy": [],
    }


def test_target_rewrite_is_narrow_and_preserves_unresolved_values():
    entry = _entry()

    class PlainOmega:
        @staticmethod
        def to_container(value, *, resolve):
            assert resolve is False
            return value

        @staticmethod
        def create(value):
            return value

    source = {
        "nested": [
            {"_target_": "src.model.foo.Bar"},
            "src.agent.foo.Bar",
            "prefix src.model.foo.Bar",
            "${eval:'2 * 3'}",
        ]
    }
    rewritten = entry._rewrite_official_targets(source, PlainOmega)

    assert rewritten == {
        "nested": [
            {"_target_": "cwmdrivevla.models.drivemoe.model.foo.Bar"},
            "src.agent.foo.Bar",
            "prefix src.model.foo.Bar",
            "${eval:'2 * 3'}",
        ]
    }


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("9 - 4 / 2", 7.0),
        ("9 // 2", 4),
        ("9 % 4", 1),
        ("-(+3)", -3),
    ],
)
def test_safe_eval_allows_only_numeric_arithmetic(expression, expected):
    assert _entry()._safe_arithmetic(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["name", "f()", "x.y", "2 ** 3", "True", "False", "1 < 2"],
)
def test_safe_eval_rejects_non_arithmetic(expression):
    with pytest.raises(ValueError, match="numeric arithmetic"):
        _entry()._safe_arithmetic(expression)


def test_scoped_config_loader_rejects_foreign_eval_resolver_and_restores_cwd(
    monkeypatch, tmp_path, isolated_eval_resolver_ownership
):
    entry = _entry()
    config_file = tmp_path / "official.yaml"
    config_file.write_text("stage: 1\n", encoding="utf-8")
    foreign = lambda value: value  # noqa: E731

    class FakeOmega:
        resolver = foreign

        @staticmethod
        def has_resolver(name):
            assert name == "eval"
            return True

        @classmethod
        def _get_resolver(cls, name):
            assert name == "eval"
            return cls.resolver

        @staticmethod
        def load(path):
            raise AssertionError("foreign resolver must fail before load")

    previous = Path.cwd()
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=FakeOmega))
    with pytest.raises(ModelConfigError, match="foreign.*eval resolver"):
        entry._load_official_configuration(
            {"OFFICIAL_CONFIG_FILE": str(config_file), "WORKING_DIRECTORY": str(tmp_path)}
        )
    assert Path.cwd() == previous
    assert FakeOmega.resolver is foreign


def test_scoped_config_loader_restores_cwd_and_resolves_all_asset_paths(
    monkeypatch, tmp_path, isolated_eval_resolver_ownership
):
    entry = _entry()
    root = tmp_path / "official-root"
    root.mkdir()
    config_file = root / "official.yaml"
    checkpoint = root / "weights.pt"
    pretrained = root / "paligemma"
    statistics = root / "statistics.json"
    config_file.write_text("ignored", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    pretrained.mkdir()
    statistics.write_text("{}", encoding="utf-8")
    events: list[Any] = []

    class FakeOmega:
        resolver = None

        @classmethod
        def has_resolver(cls, name):
            return cls.resolver is not None

        @classmethod
        def register_new_resolver(cls, name, resolver):
            cls.resolver = lambda *args, **kwargs: resolver(*args, **kwargs)

        @classmethod
        def _get_resolver(cls, name):
            return cls.resolver

        @staticmethod
        def load(path):
            events.append(("load", Path.cwd(), Path(path)))
            return {
                "stage": 2,
                "horizon_steps": 2,
                "cond_steps": 5,
                "pretrained_model_path": "paligemma",
                "checkpoint_path": "weights.pt",
                "ckpt_path": "weights.pt",
            }

        @staticmethod
        def to_container(value, *, resolve):
            return dict(value)

        @staticmethod
        def create(value):
            return value

    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=FakeOmega))
    previous = Path.cwd()
    native_config, official = entry._load_official_configuration(
        {
            "OFFICIAL_CONFIG_FILE": "official.yaml",
            "WORKING_DIRECTORY": str(root),
            "CHECKPOINT": "weights.pt",
            "STATISTICS_PATH": "statistics.json",
        }
    )

    assert Path.cwd() == previous
    assert events == [("load", root.resolve(), config_file.resolve())]
    assert native_config["OFFICIAL_CONFIG_FILE"] == str(config_file.resolve())
    assert native_config["CHECKPOINT"] == str(checkpoint.resolve())
    assert native_config["STATISTICS_PATH"] == str(statistics.resolve())
    assert official["pretrained_model_path"] == str(pretrained.resolve())
    assert official["checkpoint_path"] == str(checkpoint.resolve())
    assert official["ckpt_path"] == str(checkpoint.resolve())


def test_scoped_config_loader_restores_cwd_when_omegacon_load_raises(
    monkeypatch, tmp_path, isolated_eval_resolver_ownership
):
    entry = _entry()
    config_file = tmp_path / "official.yaml"
    config_file.write_text("broken", encoding="utf-8")

    class FakeOmega:
        resolver = None

        @classmethod
        def has_resolver(cls, name):
            return cls.resolver is not None

        @classmethod
        def register_new_resolver(cls, name, resolver):
            cls.resolver = lambda *args, **kwargs: resolver(*args, **kwargs)

        @classmethod
        def _get_resolver(cls, name):
            return cls.resolver

        @staticmethod
        def load(path):
            assert Path.cwd() == tmp_path
            raise RuntimeError("parse failed")

    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=FakeOmega))
    previous = Path.cwd()
    with pytest.raises(RuntimeError, match="parse failed"):
        entry._load_official_configuration(
            {
                "OFFICIAL_CONFIG_FILE": str(config_file),
                "WORKING_DIRECTORY": str(tmp_path),
            }
        )
    assert Path.cwd() == previous


def test_owned_eval_resolver_replacement_is_rejected_without_overwriting_foreign(
    monkeypatch, tmp_path, isolated_eval_resolver_ownership
):
    entry = _entry()
    config_file = tmp_path / "official.yaml"
    config_file.write_text("ignored", encoding="utf-8")

    class FakeOmega:
        resolver = None

        @classmethod
        def has_resolver(cls, name):
            return cls.resolver is not None

        @classmethod
        def register_new_resolver(cls, name, resolver):
            cls.resolver = lambda *args, **kwargs: resolver(*args, **kwargs)

        @classmethod
        def _get_resolver(cls, name):
            return cls.resolver

        @staticmethod
        def load(path):
            return {"stage": 1, "horizon_steps": 2, "cond_steps": 5}

        @staticmethod
        def to_container(value, *, resolve):
            return dict(value)

        @staticmethod
        def create(value):
            return value

    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=FakeOmega))
    config = {
        "OFFICIAL_CONFIG_FILE": str(config_file),
        "WORKING_DIRECTORY": str(tmp_path),
    }

    entry._load_official_configuration(config)
    owned = FakeOmega.resolver
    entry._load_official_configuration(config)
    assert FakeOmega.resolver is owned

    foreign = lambda value: value  # noqa: E731
    FakeOmega.resolver = foreign
    with pytest.raises(ModelConfigError, match="foreign.*eval resolver"):
        entry._load_official_configuration(config)
    assert FakeOmega.resolver is foreign


@pytest.mark.parametrize(
    ("mode", "stage", "explicit", "official_field", "expected"),
    [
        ("train", 1, True, None, ["construct", "load:initializer", "tie", "freeze_unused"]),
        ("train", 1, False, "pretrained_model_path", ["construct", "paligemma", "tie", "freeze_unused"]),
        ("train", 2, True, "ckpt_path", ["construct", "load:initializer", "tie", "freeze_unused"]),
        ("train", 2, False, "ckpt_path", ["construct", "load:initializer", "tie", "freeze_unused"]),
        ("inference", 2, True, "checkpoint_path", ["construct", "load:evaluation", "freeze_all"]),
        ("inference", 2, False, "checkpoint_path", ["construct", "load:evaluation", "freeze_all"]),
    ],
)
def test_mode_sensitive_loader_tie_and_freeze_sequence(
    monkeypatch, tmp_path, mode, stage, explicit, official_field, expected
):
    entry = _entry()
    events: list[str] = []
    selected_paths: list[Path] = []
    native = _RecordingNative()
    native.events = events
    explicit_path = tmp_path / "explicit.pt"
    official_path = tmp_path / "official.pt"
    pretrained = tmp_path / "paligemma"
    explicit_path.write_bytes(b"x")
    official_path.write_bytes(b"x")
    pretrained.mkdir()
    official = _official(stage)
    if official_field:
        official[official_field] = str(
            pretrained if official_field == "pretrained_model_path" else official_path
        )
    if stage == 1:
        official["load_pretrained_weights"] = not explicit

    config = _config(mode, CHECKPOINT=str(explicit_path) if explicit else "")
    monkeypatch.setattr(
        entry, "_load_official_configuration", lambda native: (dict(native), official)
    )

    def build_native(value):
        assert value is official
        events.append("construct")
        return native

    monkeypatch.setattr(entry, "_build_native_model", build_native)
    monkeypatch.setattr(entry, "_build_model_processor", lambda official: object())
    monkeypatch.setattr(entry, "load_statistics", lambda value: _statistics())
    monkeypatch.setattr(
        entry.DriveMoEModel,
        "load_official_checkpoint",
        lambda self, path, *, context: (
            selected_paths.append(Path(path)),
            events.append(f"load:{context}"),
        )[-1],
    )
    monkeypatch.setattr(
        entry.DriveMoEModel,
        "load_paligemma_initializer",
        lambda self, path: events.append("paligemma"),
    )

    entry.DriveMoEModel.from_config(
        config, device=torch.device("cpu"), distributed=_single_context()
    )

    assert events == expected
    if "load:initializer" in expected or "load:evaluation" in expected:
        assert selected_paths == [explicit_path if explicit else official_path]


@pytest.mark.parametrize(
    ("mode", "stage"), [("train", 1), ("train", 2), ("inference", 2)]
)
def test_construction_requires_exactly_one_valid_initializer_before_mode_mutation(
    monkeypatch, mode, stage
):
    entry = _entry()
    native = _RecordingNative()
    constructed: list[Any] = []
    official = _official(
        stage,
        load_pretrained_weights=False,
        pretrained_model_path="",
        ckpt_path="",
        checkpoint_path="",
    )
    monkeypatch.setattr(
        entry, "_load_official_configuration", lambda native: (dict(native), official)
    )
    monkeypatch.setattr(
        entry,
        "_build_native_model",
        lambda value: (constructed.append(value), native)[1],
    )
    monkeypatch.setattr(entry, "_build_model_processor", lambda official: object())
    monkeypatch.setattr(entry, "load_statistics", lambda value: _statistics())

    with pytest.raises(ModelConfigError, match="initializer|checkpoint"):
        entry.DriveMoEModel.from_config(
            _config(mode, CHECKPOINT=""),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
    assert native.events == []
    assert constructed == []


def test_loader_failure_occurs_before_tie_or_freeze(monkeypatch, tmp_path):
    entry = _entry()
    native = _RecordingNative()
    checkpoint = tmp_path / "stage1.pt"
    checkpoint.write_bytes(b"bad")
    official = _official(2, ckpt_path=str(checkpoint))
    monkeypatch.setattr(
        entry, "_load_official_configuration", lambda native: (dict(native), official)
    )
    monkeypatch.setattr(entry, "_build_native_model", lambda value: native)
    monkeypatch.setattr(entry, "_build_model_processor", lambda official: object())
    monkeypatch.setattr(entry, "load_statistics", lambda value: _statistics())

    def fail(self, path, *, context):
        raise ModelConfigError("invalid initializer")

    monkeypatch.setattr(entry.DriveMoEModel, "load_official_checkpoint", fail)
    with pytest.raises(ModelConfigError, match="invalid initializer"):
        entry.DriveMoEModel.from_config(
            _config("train"),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
    assert native.events == []


@pytest.mark.parametrize("setting", ["LORA", "QUANTIZE"])
def test_unsupported_model_features_fail_before_native_import(monkeypatch, setting):
    entry = _entry()
    imported: list[str] = []
    monkeypatch.setattr(
        entry,
        "_load_official_configuration",
        lambda native: (dict(native), _official(1)),
    )
    monkeypatch.setattr(
        entry,
        "_build_native_model",
        lambda official: imported.append("native"),
    )

    with pytest.raises(ModelConfigError, match=setting.lower()):
        entry.DriveMoEModel.from_config(
            _config("train", **{setting: True}),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
    assert imported == []
    assert "bitsandbytes" not in sys.modules


@pytest.mark.parametrize(
    "relative_config",
    [
        "official_configs/train/DriveMoE/stage1_closed_loop.yaml",
        "official_configs/train/DriveMoE/stage2_closed_loop.yaml",
        "official_configs/eval/DriveMoE/open_loop.yaml",
    ],
)
@pytest.mark.parametrize("setting", ["LORA", "QUANTIZE"])
def test_released_configs_reject_unsupported_effective_model_features_before_native(
    monkeypatch, relative_config, setting
):
    entry = _entry()
    source = Path(entry.__file__).parent / relative_config
    assert source.is_file()
    imported: list[str] = []

    def load_released(native):
        official = yaml.safe_load(source.read_text(encoding="utf-8"))
        return dict(native), official

    monkeypatch.setattr(entry, "_load_official_configuration", load_released)
    monkeypatch.setattr(
        entry, "_build_native_model", lambda official: imported.append("native")
    )
    with pytest.raises(ModelConfigError, match=setting.lower()):
        entry.DriveMoEModel.from_config(
            _config(
                "inference" if "/eval/" in relative_config else "train",
                OFFICIAL_CONFIG_FILE=str(source),
                **{setting: True},
            ),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
    assert imported == []


@pytest.mark.parametrize(
    ("context", "metadata", "matches"),
    [
        (
            "framework",
            {
                "schema_version": 1,
                "model": "drivemoe",
                "stage": 2,
                "horizon_steps": 2,
                "cond_steps": 5,
            },
            True,
        ),
        ("initializer", {"stage": 1, "horizon_steps": 999, "cond_steps": 999}, True),
        ("evaluation", {"stage": 2, "horizon_steps": 2, "cond_steps": 5}, True),
        ("initializer", {"stage": 2, "horizon_steps": 2, "cond_steps": 5}, False),
        ("evaluation", {"stage": 2, "horizon_steps": 3, "cond_steps": 5}, False),
    ],
)
def test_checkpoint_metadata_context_contract(context, metadata, matches):
    model = _injected_model(stage=2)
    call = lambda: model.validate_checkpoint_metadata(metadata, context=context)
    if matches:
        call()
    else:
        with pytest.raises(ModelConfigError):
            call()


def test_framework_context_rejects_official_three_field_schema():
    with pytest.raises(ModelConfigError, match="framework metadata"):
        _injected_model(stage=2).validate_checkpoint_metadata(
            {"stage": 2, "horizon_steps": 2, "cond_steps": 5},
            context="framework",
        )


def test_metadata_free_framework_checkpoint_is_default_off_and_explicitly_gated():
    with pytest.raises(ModelConfigError, match="metadata-free"):
        _injected_model(stage=2).validate_checkpoint_metadata(
            None, context="framework"
        )

    compatible = _injected_model(
        stage=2,
        ALLOW_LEGACY_METADATA_FREE_FRAMEWORK_CHECKPOINT=True,
    )
    compatible.validate_checkpoint_metadata(None, context="framework")


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"schema_version": 2, "model": "drivemoe", "stage": 2, "horizon_steps": 2, "cond_steps": 5},
        {"schema_version": 1, "model": "other", "stage": 2, "horizon_steps": 2, "cond_steps": 5},
        {"schema_version": 1, "model": "drivemoe", "stage": True, "horizon_steps": 2, "cond_steps": 5},
        {"schema_version": 1, "model": "drivemoe", "stage": 2, "horizon_steps": 2.0, "cond_steps": 5},
    ],
)
def test_framework_metadata_rejects_missing_unknown_and_non_integer_values(metadata):
    with pytest.raises(ModelConfigError):
        _injected_model(stage=2).validate_checkpoint_metadata(
            metadata, context="framework"
        )


def test_official_and_framework_metadata_must_agree_before_loading(tmp_path):
    model = _injected_model(stage=2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    path = tmp_path / "conflict.pt"
    torch.save(
        {
            "model": {name: torch.zeros_like(value) for name, value in before.items()},
            "stage": 1,
            "horizon_steps": 99,
            "cond_steps": 99,
            "model_metadata": {
                "schema_version": 1,
                "model": "drivemoe",
                "stage": 2,
                "horizon_steps": 2,
                "cond_steps": 5,
            },
        },
        path,
    )

    with pytest.raises(ModelConfigError, match="conflict"):
        model.load_official_checkpoint(path, context="evaluation")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_agreeing_official_and_framework_metadata_loads_one_native_state(tmp_path):
    model = _injected_model(stage=2)
    state = {name: torch.zeros_like(value) for name, value in model.state_dict().items()}
    metadata = {
        "schema_version": 1,
        "model": "drivemoe",
        "stage": 2,
        "horizon_steps": 2,
        "cond_steps": 5,
    }
    path = tmp_path / "agree.pt"
    torch.save(
        {
            "model": state,
            "stage": 2,
            "horizon_steps": 2,
            "cond_steps": 5,
            "model_metadata": metadata,
        },
        path,
    )

    result = model.load_official_checkpoint(path, context="evaluation")

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert all(not torch.count_nonzero(value) for value in model.state_dict().values())


def test_checkpoint_shape_error_is_atomic_and_orig_mod_prefix_is_stripped(tmp_path):
    model = _injected_model(stage=2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    bad = {f"_orig_mod.{name}": value.clone() for name, value in before.items()}
    first = next(iter(bad))
    bad[first] = torch.zeros(99)
    path = tmp_path / "bad.pt"
    torch.save(
        {"model": bad, "stage": 2, "horizon_steps": 2, "cond_steps": 5},
        path,
    )

    with pytest.raises(ModelConfigError, match="shape"):
        model.load_official_checkpoint(path, context="evaluation")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])

    good = tmp_path / "good.pt"
    torch.save(
        {
            "model": {f"_orig_mod.{name}": torch.zeros_like(value) for name, value in before.items()},
            "stage": 2,
            "horizon_steps": 2,
            "cond_steps": 5,
        },
        good,
    )
    result = model.load_official_checkpoint(good, context="evaluation")
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert all(not torch.count_nonzero(value) for value in model.state_dict().values())


def test_orig_mod_is_stripped_only_at_key_start_and_collision_is_atomic(tmp_path):
    model = _injected_model(stage=2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    first = next(iter(before))
    nested = dict(before)
    nested.pop(first)
    nested[first.replace(".", "._orig_mod.", 1)] = torch.zeros_like(before[first])
    nested_path = tmp_path / "nested.pt"
    torch.save(
        {
            "model": nested,
            "stage": 2,
            "horizon_steps": 2,
            "cond_steps": 5,
        },
        nested_path,
    )
    with pytest.raises(ModelConfigError, match="key mismatch"):
        model.load_official_checkpoint(nested_path, context="evaluation")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])

    colliding = dict(before)
    colliding[f"_orig_mod.{first}"] = torch.zeros_like(before[first])
    collision_path = tmp_path / "collision.pt"
    torch.save(
        {
            "model": colliding,
            "stage": 2,
            "horizon_steps": 2,
            "cond_steps": 5,
        },
        collision_path,
    )
    with pytest.raises(ModelConfigError, match="duplicate|collision"):
        model.load_official_checkpoint(collision_path, context="evaluation")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_paligemma_preflight_requires_complete_shape_compatible_target_coverage(
    monkeypatch, tmp_path
):
    model = _injected_model(stage=1)
    model.native_model.joint_model.mixtures.vlm.register_parameter(
        "lora_adapter", torch.nn.Parameter(torch.tensor([99.0, 100.0]))
    )
    expected = {
        "language_model.model.embed_tokens.weight": torch.full((2,), 10.0),
        "vision_tower.weight": torch.full((2,), 11.0),
        "multi_modal_projector.weight": torch.full((2,), 12.0),
        "language_model.model.weight": torch.full((2,), 13.0),
        # Extra HF keys are legal and must not be mistaken for local targets.
        "language_model.model.norm.weight": torch.full((2,), 77.0),
        "language_model.model.lora_adapter": torch.full((2,), 88.0),
    }
    before = {name: value.clone() for name, value in model.state_dict().items()}
    monkeypatch.setattr(_entry(), "_read_safetensors_directory", lambda path: dict(expected))

    missing = dict(expected)
    missing.pop("vision_tower.weight")
    monkeypatch.setattr(_entry(), "_read_safetensors_directory", lambda path: missing)
    with pytest.raises(ModelConfigError, match="complete.*vision"):
        model.load_paligemma_initializer(tmp_path)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])

    wrong_shape = dict(expected)
    wrong_shape["multi_modal_projector.weight"] = torch.zeros(3)
    monkeypatch.setattr(_entry(), "_read_safetensors_directory", lambda path: wrong_shape)
    with pytest.raises(ModelConfigError, match="shape"):
        model.load_paligemma_initializer(tmp_path)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])

    monkeypatch.setattr(_entry(), "_read_safetensors_directory", lambda path: expected)
    model.load_paligemma_initializer(tmp_path)
    assert model.native_model.embed_tokens.weight.tolist() == [10.0, 10.0]
    assert model.native_model.vision_tower.weight.tolist() == [11.0, 11.0]
    assert model.native_model.multi_modal_projector.weight.tolist() == [12.0, 12.0]
    assert model.native_model.joint_model.mixtures.vlm.weight.tolist() == [13.0, 13.0]
    assert model.native_model.joint_model.mixtures.vlm.lora_adapter.tolist() == [99.0, 100.0]


def test_paligemma_dynamic_target_surface_matches_pinned_602_key_formula(
    monkeypatch, tmp_path
):
    entry = _entry()

    class Surface(torch.nn.Module):
        def __init__(self, names):
            super().__init__()
            self.values = OrderedDict((name, torch.zeros(1)) for name in names)
            self.loaded: list[tuple[list[str], bool]] = []

        def state_dict(self, *args, **kwargs):
            return OrderedDict((name, value.clone()) for name, value in self.values.items())

        def load_state_dict(self, state, strict=True, assign=False):
            del assign
            self.loaded.append((list(state), strict))
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    native = torch.nn.Module()
    native.embed_tokens = Surface(["weight"])
    native.vision_tower = Surface([f"layer{index}.weight" for index in range(437)])
    native.multi_modal_projector = Surface(["linear.weight", "linear.bias"])
    vlm_names = [f"layers.{index}.weight" for index in range(162)]
    vlm_names.append("layers.0.lora_adapter")
    vlm = Surface(vlm_names)
    class MixtureLookup(SimpleNamespace):
        def __getitem__(self, name):
            return getattr(self, name)

    mixtures = MixtureLookup(vlm=vlm)
    native.joint_model = SimpleNamespace(mixtures=mixtures)
    model = entry.DriveMoEModel(
        _config(),
        native_model=native,
        model_processor=object(),
        official_config=_official(1),
        statistics=_statistics(),
    )
    tensors = {
        "language_model.model.embed_tokens.weight": torch.ones(1),
        **{
            f"vision_tower.layer{index}.weight": torch.ones(1)
            for index in range(437)
        },
        "multi_modal_projector.linear.weight": torch.ones(1),
        "multi_modal_projector.linear.bias": torch.ones(1),
        **{
            f"language_model.model.layers.{index}.weight": torch.ones(1)
            for index in range(162)
        },
    }
    assert len(tensors) == 602
    monkeypatch.setattr(entry, "_read_safetensors_directory", lambda path: tensors)

    model.load_paligemma_initializer(tmp_path)

    assert [len(surface.loaded[0][0]) for surface in (
        native.embed_tokens,
        native.vision_tower,
        native.multi_modal_projector,
        vlm,
    )] == [1, 437, 2, 162]
    assert "layers.0.lora_adapter" not in vlm.loaded[0][0]


def test_train_and_eval_delegate_to_exact_native_methods_and_loss_contract():
    native = _RecordingNative()
    model = _injected_model(native=native)
    batch = {"signal": torch.tensor([1.0])}
    model.train()
    output = model(batch)
    result = model.get_loss(output, batch)
    assert native.forward_calls == [batch]
    assert native.infer_calls == []
    assert result.loss is output[0]
    assert result.metrics == {
        "action_loss": output[1],
        "camera_router_loss": output[2],
        "scenario_router_loss": output[3],
    }
    assert all(not value.requires_grad for value in result.metrics.values())

    model.eval()
    prediction_output = model(batch)
    assert native.infer_calls == [batch]
    assert prediction_output[0].dtype == torch.bfloat16

    direct = model.infer_action(**batch)
    assert native.infer_calls == [batch, batch]
    assert direct[0].dtype == torch.bfloat16


def test_loss_rejects_wrong_tuple_and_omits_none_router_metrics():
    model = _injected_model()
    with pytest.raises(TypeError, match="four"):
        model.get_loss((torch.tensor(1.0),), {})
    result = model.get_loss(
        (torch.tensor(1.0), torch.tensor(2.0), None, None), {}
    )
    assert result.metrics == {"action_loss": torch.tensor(2.0)}


def test_predictions_are_processor_independent_float32_and_include_final_routes():
    model = _injected_model()
    del model.model_processor
    output = (
        torch.tensor([[[0.0, -1.0], [1.0, 0.5]]], dtype=torch.bfloat16),
        torch.tensor([[0.0, 4.0, 2.0]]),
        [torch.tensor([[9.0, 0.0]]), torch.tensor([[0.0, 7.0]])],
    )

    records = model.get_predictions(output, {}, {})

    action = records[0]["action_prediction"]["action"]
    trajectory = records[0]["planning"]["trajectory"]
    assert action.dtype == np.float32
    assert trajectory.dtype == np.float32
    np.testing.assert_array_equal(
        trajectory, np.asarray([[0.0, -20.0], [10.0, 10.0]], dtype=np.float32)
    )
    assert records[0]["camera_routing"] == {"class_id": 1}
    assert records[0]["scenario_routing"] == {"class_id": 1}
    assert records[0]["planning"] | {"trajectory": None} == {
        "trajectory": None,
        "representation": "absolute",
        "coordinate_system": "x_forward_y_left_z_up",
        "interval_seconds": 0.2,
    }


def test_predictions_recover_in_bfloat16_before_float32_export():
    model = _injected_model()
    model.statistics["fur_x"] = (0.0, 3.0)
    model.statistics["fur_y"] = (-2.0, 1.0)
    output = (
        torch.tensor([[[0.1, -0.3]]], dtype=torch.bfloat16),
        torch.tensor([[1.0, 0.0]]),
        [torch.tensor([[1.0, 0.0]])],
    )

    records = model.get_predictions(output, {}, {})

    trajectory = records[0]["planning"]["trajectory"]
    assert trajectory.dtype == np.float32
    np.testing.assert_array_equal(
        trajectory,
        np.asarray([[1.65625, -0.953125]], dtype=np.float32),
    )


def test_state_proxy_preserves_native_keys_signatures_identity_and_diagnostics():
    native = _RecordingNative()
    model = _injected_model(native=native)
    assert next(model.parameters()) is next(native.parameters())
    state = model.state_dict()
    assert state
    assert not any(name.startswith("native_model.") for name in state)
    destination: OrderedDict[str, torch.Tensor] = OrderedDict()
    returned = model.state_dict(
        destination=destination, prefix="official.", keep_vars=True
    )
    assert returned is destination
    assert all(name.startswith("official.") for name in destination)
    assert next(iter(destination.values())).requires_grad

    partial = dict(state)
    removed = next(iter(partial))
    partial.pop(removed)
    partial["unexpected"] = torch.tensor(1.0)
    result = model.load_state_dict(partial, strict=False, assign=False)
    assert result.missing_keys == [removed]
    assert result.unexpected_keys == ["unexpected"]


def test_framework_metadata_and_trainer_defaults_are_exact_lowercase_schema():
    model = _injected_model(stage=2)
    assert model.get_checkpoint_metadata() == {
        "schema_version": 1,
        "model": "drivemoe",
        "stage": 2,
        "horizon_steps": 2,
        "cond_steps": 5,
    }
    assert model.get_trainer_defaults() == {
        "MAX_STEPS": 23,
        "MAX_GRAD_NORM": 1.25,
    }
