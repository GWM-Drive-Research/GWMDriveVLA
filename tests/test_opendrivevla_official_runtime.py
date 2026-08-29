from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from cwmdrivevla.engine import DistributedContext
from cwmdrivevla.utils.config import ModelConfigError


def _entry():
    from cwmdrivevla.models.opendrivevla import opendrivevla

    return opendrivevla


def _runtime():
    from cwmdrivevla.models.opendrivevla import official_runtime

    return official_runtime


class _Native(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))


class _Conversation:
    system = "official system"
    roles = ("user", "assistant")

    def copy(self):
        return type(self)()

    def clear_conversation(self):
        return None

    def append_message(self, role, value):
        del role, value

    def get_prompt(self):
        return "prompt"


def _config(path: str, *, device_map: str = "auto") -> dict[str, object]:
    return {
        "RUN": {"MODE": "inference"},
        "MODEL": {
            "NAME": "OpenDriveVLA",
            "MODEL_PATH": path,
            "MODEL_NAME": "llava_qwen",
            "DEVICE_MAP": device_map,
            "ATTN_IMPLEMENTATION": "sdpa",
            "AUTOCAST_DTYPE": "bfloat16",
        },
    }


def _patch_official_loader(monkeypatch, calls):
    runtime = _runtime()

    def load(path, native_config, load_kwargs):
        calls.append((path, dict(native_config), dict(load_kwargs)))
        return (
            object(),
            _Native(),
            SimpleNamespace(tokenizer_uniad_token=lambda *args, **kwargs: torch.tensor([1])),
            _Conversation(),
        )

    monkeypatch.setattr(runtime, "load_official_model", load)


def test_from_config_resolves_local_path_and_applies_distributed_auto_device_map(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[object, dict[str, object], dict[str, object]]] = []
    _patch_official_loader(monkeypatch, calls)
    distributed = DistributedContext(
        True, 3, 8, 3, torch.device("cuda", 3), "nccl"
    )

    model = _entry().OpenDriveVLAModel.from_config(
        _config("checkpoint"),
        device=torch.device("cuda", 3),
        distributed=distributed,
    )

    assert isinstance(model, _entry().OpenDriveVLAModel)
    assert len(calls) == 1
    path, native_config, load_kwargs = calls[0]
    assert Path(path) == checkpoint.resolve()
    assert native_config["DEVICE_MAP"] == 3
    assert load_kwargs == {
        "multimodal": True,
        "overwrite_config": {
            "image_aspect_ratio": "pad",
            "vision_tower_test_mode": True,
        },
        "attn_implementation": "sdpa",
    }


@pytest.mark.parametrize(
    ("path", "device_map"),
    [
        ("organization/remote-checkpoint", "auto"),
        ("organization/remote-checkpoint", "balanced"),
    ],
)
def test_from_config_preserves_remote_id_and_nondistributed_device_map(
    path, device_map, monkeypatch
):
    calls: list[tuple[object, dict[str, object], dict[str, object]]] = []
    _patch_official_loader(monkeypatch, calls)
    distributed = DistributedContext(
        False, 0, 1, 0, torch.device("cpu"), None
    )

    _entry().OpenDriveVLAModel.from_config(
        _config(path, device_map=device_map),
        device=torch.device("cpu"),
        distributed=distributed,
    )

    loaded_path, native_config, _load_kwargs = calls[0]
    assert loaded_path == path
    assert native_config["DEVICE_MAP"] == device_map


def test_official_loader_scopes_package_cwd_and_local_huggingface_flags(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    previous_cwd = Path.cwd()
    hub_constants = ModuleType("huggingface_hub.constants")
    hub_constants.HF_HUB_OFFLINE = False
    transformers_hub = ModuleType("transformers.utils.hub")
    transformers_hub._is_offline_mode = False
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hub_constants)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", transformers_hub)
    monkeypatch.setenv("HF_HUB_OFFLINE", "prior-hf")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    observed: dict[str, object] = {}

    class Builder:
        @staticmethod
        def load_pretrained_model(path, **kwargs):
            observed.update(
                path=path,
                kwargs=kwargs,
                cwd=Path.cwd(),
                hf=os.environ.get("HF_HUB_OFFLINE"),
                transformers=os.environ.get("TRANSFORMERS_OFFLINE"),
                cached_hf=hub_constants.HF_HUB_OFFLINE,
                cached_transformers=transformers_hub._is_offline_mode,
            )
            return object(), _Native(), object(), 2048

    modules = {
        "llava.model.builder": Builder,
        "llava.mm_utils": SimpleNamespace(),
        "llava.conversation": SimpleNamespace(
            conv_templates={"qwen_planning_oriented_vlm": _Conversation()}
        ),
    }
    monkeypatch.setattr(runtime, "activate_official_packages", lambda **kwargs: None)
    monkeypatch.setattr(runtime, "import_module", modules.__getitem__)

    runtime.load_official_model(
        checkpoint,
        {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "balanced"},
        {"multimodal": True},
    )

    assert observed == {
        "path": str(checkpoint),
        "kwargs": {
            "model_base": None,
            "model_name": "llava_qwen",
            "device_map": "balanced",
            "multimodal": True,
        },
        "cwd": Path(runtime.__file__).parent,
        "hf": "1",
        "transformers": "1",
        "cached_hf": True,
        "cached_transformers": True,
    }
    assert Path.cwd() == previous_cwd
    assert os.environ["HF_HUB_OFFLINE"] == "prior-hf"
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert hub_constants.HF_HUB_OFFLINE is False
    assert transformers_hub._is_offline_mode is False


def test_official_loader_restores_temporary_state_when_builder_raises(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    previous_cwd = Path.cwd()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "prior-transformers")

    class Builder:
        @staticmethod
        def load_pretrained_model(*args, **kwargs):
            del args, kwargs
            assert Path.cwd() == Path(runtime.__file__).parent
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            raise RuntimeError("builder failed")

    modules = {
        "llava.model.builder": Builder,
        "llava.mm_utils": SimpleNamespace(),
        "llava.conversation": SimpleNamespace(
            conv_templates={"qwen_planning_oriented_vlm": _Conversation()}
        ),
    }
    monkeypatch.setattr(runtime, "activate_official_packages", lambda **kwargs: None)
    monkeypatch.setattr(runtime, "import_module", modules.__getitem__)

    with pytest.raises(RuntimeError, match="builder failed"):
        runtime.load_official_model(
            checkpoint,
            {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
            {"multimodal": True},
        )

    assert Path.cwd() == previous_cwd
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["TRANSFORMERS_OFFLINE"] == "prior-transformers"


_OFFLINE_MODULES = (
    "transformers.utils.hub",
    "transformers.utils",
    "transformers",
    "huggingface_hub.constants",
    "huggingface_hub",
)
_PRIOR_OFFLINE_CASES = (
    (None, "yes", True, True),
    ("0", "yes", False, True),
    ("TRUE", "0", True, False),
)


def _write_import_boundary_packages(tmp_path, monkeypatch):
    hub_package = tmp_path / "huggingface_hub"
    transformers_utils = tmp_path / "transformers" / "utils"
    hub_package.mkdir()
    transformers_utils.mkdir(parents=True)
    (hub_package / "__init__.py").write_text(
        "from . import constants\n",
        encoding="utf-8",
    )
    (hub_package / "constants.py").write_text(
        "import os\n"
        "_TRUE = {'1', 'ON', 'YES', 'TRUE'}\n"
        "_raw = os.environ.get('HF_HUB_OFFLINE') or "
        "os.environ.get('TRANSFORMERS_OFFLINE')\n"
        "HF_HUB_OFFLINE = _raw is not None and _raw.upper() in _TRUE\n",
        encoding="utf-8",
    )
    (tmp_path / "transformers" / "__init__.py").write_text(
        "from . import utils\n",
        encoding="utf-8",
    )
    (transformers_utils / "__init__.py").write_text(
        "from . import hub\n",
        encoding="utf-8",
    )
    (transformers_utils / "hub.py").write_text(
        "import os\n"
        "_TRUE = {'1', 'ON', 'YES', 'TRUE'}\n"
        "_raw = os.environ.get('TRANSFORMERS_OFFLINE')\n"
        "_is_offline_mode = _raw is not None and _raw.upper() in _TRUE\n",
        encoding="utf-8",
    )
    for module_name in _OFFLINE_MODULES:
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()


def _set_prior_offline_environment(monkeypatch, prior_hf, prior_transformers):
    for name, value in (
        ("HF_HUB_OFFLINE", prior_hf),
        ("TRANSFORMERS_OFFLINE", prior_transformers),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _patch_builder_with_real_offline_imports(
    runtime,
    monkeypatch,
    *,
    error: str | None = None,
    import_hub: bool = True,
):
    class Builder:
        @staticmethod
        def load_pretrained_model(*args, **kwargs):
            del args, kwargs
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
            if import_hub:
                importlib.import_module("huggingface_hub.constants")
            importlib.import_module("transformers.utils.hub")
            if error is not None:
                raise RuntimeError(error)
            return object(), _Native(), object(), 2048

    modules = {
        "llava.model.builder": Builder,
        "llava.mm_utils": SimpleNamespace(),
        "llava.conversation": SimpleNamespace(
            conv_templates={"qwen_planning_oriented_vlm": _Conversation()}
        ),
    }
    monkeypatch.setattr(runtime, "activate_official_packages", lambda **kwargs: None)
    monkeypatch.setattr(runtime, "import_module", modules.__getitem__)


def _assert_real_offline_import_state(expected_hub, expected_transformers):
    hub_package = sys.modules["huggingface_hub"]
    hub_constants = sys.modules["huggingface_hub.constants"]
    transformers_package = sys.modules["transformers"]
    transformers_utils = sys.modules["transformers.utils"]
    transformers_hub = sys.modules["transformers.utils.hub"]
    assert hub_package.constants is hub_constants
    assert transformers_package.utils is transformers_utils
    assert transformers_utils.hub is transformers_hub
    assert hub_constants.HF_HUB_OFFLINE is expected_hub
    assert transformers_hub._is_offline_mode is expected_transformers


@pytest.mark.parametrize(
    ("prior_hf", "prior_transformers", "expected_hub", "expected_transformers"),
    _PRIOR_OFFLINE_CASES,
)
def test_real_cold_imports_restore_pinned_offline_semantics_after_success(
    tmp_path,
    monkeypatch,
    prior_hf,
    prior_transformers,
    expected_hub,
    expected_transformers,
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_import_boundary_packages(tmp_path, monkeypatch)
    _set_prior_offline_environment(monkeypatch, prior_hf, prior_transformers)
    _patch_builder_with_real_offline_imports(runtime, monkeypatch)

    runtime.load_official_model(
        checkpoint,
        {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
        {"multimodal": True},
    )

    assert os.environ.get("HF_HUB_OFFLINE") == prior_hf
    assert os.environ.get("TRANSFORMERS_OFFLINE") == prior_transformers
    _assert_real_offline_import_state(expected_hub, expected_transformers)


@pytest.mark.parametrize(
    ("prior_hf", "prior_transformers", "expected_hub", "expected_transformers"),
    _PRIOR_OFFLINE_CASES,
)
def test_real_cold_imports_restore_pinned_offline_semantics_after_builder_error(
    tmp_path,
    monkeypatch,
    prior_hf,
    prior_transformers,
    expected_hub,
    expected_transformers,
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_import_boundary_packages(tmp_path, monkeypatch)
    _set_prior_offline_environment(monkeypatch, prior_hf, prior_transformers)
    _patch_builder_with_real_offline_imports(
        runtime,
        monkeypatch,
        error="real cold builder failed",
    )

    with pytest.raises(RuntimeError, match="real cold builder failed"):
        runtime.load_official_model(
            checkpoint,
            {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
            {"multimodal": True},
        )

    assert os.environ.get("HF_HUB_OFFLINE") == prior_hf
    assert os.environ.get("TRANSFORMERS_OFFLINE") == prior_transformers
    _assert_real_offline_import_state(expected_hub, expected_transformers)


def test_hot_hub_and_cold_transformers_restore_transformers_env_semantics(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_import_boundary_packages(tmp_path, monkeypatch)
    _set_prior_offline_environment(monkeypatch, "0", "yes")
    hub_constants = importlib.import_module("huggingface_hub.constants")
    assert hub_constants.HF_HUB_OFFLINE is False
    for module_name in ("transformers.utils.hub", "transformers.utils", "transformers"):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    _patch_builder_with_real_offline_imports(
        runtime,
        monkeypatch,
        import_hub=False,
    )

    runtime.load_official_model(
        checkpoint,
        {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
        {"multimodal": True},
    )

    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "yes"
    assert hub_constants.HF_HUB_OFFLINE is False
    _assert_real_offline_import_state(False, True)


def test_cold_hub_and_hot_transformers_restore_each_pinned_semantics(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_import_boundary_packages(tmp_path, monkeypatch)
    _set_prior_offline_environment(monkeypatch, "TRUE", "0")
    transformers_hub = importlib.import_module("transformers.utils.hub")
    assert transformers_hub._is_offline_mode is False
    assert "huggingface_hub.constants" not in sys.modules
    _patch_builder_with_real_offline_imports(runtime, monkeypatch)

    runtime.load_official_model(
        checkpoint,
        {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
        {"multimodal": True},
    )

    assert os.environ["HF_HUB_OFFLINE"] == "TRUE"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
    _assert_real_offline_import_state(True, False)


def test_both_hot_caches_restore_exact_values_when_builder_raises(
    tmp_path, monkeypatch
):
    runtime = _runtime()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_import_boundary_packages(tmp_path, monkeypatch)
    _set_prior_offline_environment(monkeypatch, "TRUE", "0")
    hub_constants = importlib.import_module("huggingface_hub.constants")
    transformers_hub = importlib.import_module("transformers.utils.hub")
    hub_constants.HF_HUB_OFFLINE = False
    transformers_hub._is_offline_mode = True
    _patch_builder_with_real_offline_imports(
        runtime,
        monkeypatch,
        error="hot builder failed",
    )

    with pytest.raises(RuntimeError, match="hot builder failed"):
        runtime.load_official_model(
            checkpoint,
            {"MODEL_NAME": "llava_qwen", "DEVICE_MAP": "auto"},
            {"multimodal": True},
        )

    assert os.environ["HF_HUB_OFFLINE"] == "TRUE"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
    _assert_real_offline_import_state(False, True)


@pytest.mark.parametrize("conflict_name", ["llava", "projects"])
def test_activation_preflights_both_aliases_before_any_persistent_mutation(
    conflict_name, monkeypatch
):
    runtime = _runtime()
    bundled = {
        "llava": ModuleType("cwmdrivevla.models.opendrivevla.llava"),
        "projects": ModuleType("cwmdrivevla.models.opendrivevla.projects"),
    }
    foreign = ModuleType(f"foreign_{conflict_name}")
    foreign.__file__ = f"/foreign/{conflict_name}/__init__.py"
    monkeypatch.setitem(sys.modules, conflict_name, foreign)
    other_name = "projects" if conflict_name == "llava" else "llava"
    monkeypatch.delitem(sys.modules, other_name, raising=False)
    calls: list[str] = []

    def import_for_preflight(name):
        suffix = name.rsplit(".", 1)[-1]
        return bundled[suffix]

    monkeypatch.setattr(runtime, "import_module", import_for_preflight)
    monkeypatch.setattr(
        runtime, "install_matplotlib_style_alias", lambda: calls.append("matplotlib")
    )
    monkeypatch.setattr(
        runtime, "install_lightning_metric_alias", lambda: calls.append("lightning")
    )
    monkeypatch.setattr(
        runtime, "activate_mmdetection3d", lambda: calls.append("vendor")
    )
    original = (
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with pytest.raises(ModelConfigError, match=f"bundled {conflict_name}"):
            runtime.activate_official_packages(enable_inference_backend=True)

        assert calls == []
        assert sys.modules[conflict_name] is foreign
        assert other_name not in sys.modules
        assert not torch.backends.cudnn.benchmark
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.benchmark = original[0]
        torch.backends.cuda.matmul.allow_tf32 = original[1]
        torch.backends.cudnn.allow_tf32 = original[2]


def test_successful_activation_is_persistent_and_repeatable(monkeypatch):
    runtime = _runtime()
    bundled = {
        "llava": ModuleType("cwmdrivevla.models.opendrivevla.llava"),
        "projects": ModuleType("cwmdrivevla.models.opendrivevla.projects"),
    }
    monkeypatch.delitem(sys.modules, "llava", raising=False)
    monkeypatch.delitem(sys.modules, "projects", raising=False)
    calls: list[str] = []

    def import_for_preflight(name):
        suffix = name.rsplit(".", 1)[-1]
        return bundled[suffix]

    monkeypatch.setattr(runtime, "import_module", import_for_preflight)
    monkeypatch.setattr(
        runtime, "install_matplotlib_style_alias", lambda: calls.append("matplotlib")
    )
    monkeypatch.setattr(
        runtime, "install_lightning_metric_alias", lambda: calls.append("lightning")
    )
    monkeypatch.setattr(
        runtime, "activate_mmdetection3d", lambda: calls.append("vendor")
    )
    original = (
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        runtime.activate_official_packages(enable_inference_backend=True)
        runtime.activate_official_packages(enable_inference_backend=True)

        assert sys.modules["llava"] is bundled["llava"]
        assert sys.modules["projects"] is bundled["projects"]
        assert {"matplotlib", "lightning", "vendor"} <= set(calls)
        assert torch.backends.cudnn.benchmark
        assert torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.benchmark = original[0]
        torch.backends.cuda.matmul.allow_tf32 = original[1]
        torch.backends.cudnn.allow_tf32 = original[2]


def test_convention_discovery_is_dependency_light_and_uses_base_trainer():
    source_root = Path(__file__).parents[1]
    code = """
import sys
from pathlib import Path
from cwmdrivevla.engine import BaseTrainer
from cwmdrivevla.models.discovery import resolve_model_components

components = resolve_model_components('OpenDriveVLA')
assert components.model_class.__name__ == 'OpenDriveVLAModel'
assert components.processor_class.__name__ == 'OpenDriveVLAProcessor'
assert components.trainer_class is BaseTrainer
assert not Path('cwmdrivevla/models/opendrivevla/trainer.py').exists()
blocked = (
    'llava.model.builder', 'projects', 'mmcv', 'mmdet', 'mmengine', 'transformers'
)
assert not any(name == prefix or name.startswith(prefix + '.')
               for name in sys.modules for prefix in blocked)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=source_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
