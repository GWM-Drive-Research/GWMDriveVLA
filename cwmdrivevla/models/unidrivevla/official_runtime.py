"""Transactional activation and construction of the pinned UniDriveVLA runtime."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from types import MappingProxyType
from typing import Any

import torch

from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config


_PINNED_TRANSFORMERS = "4.57.1"
_ROLES = {"none", "released_stage2_initializer", "released_stage3_overlay"}
_ACTIVE_FLAVOR: str | None = None
_ACTIVE_BINDINGS: tuple[Any, ...] | None = None
_MISSING = object()


@dataclass(frozen=True)
class RuntimePlan:
    flavor: str
    role: str
    package_root: Path
    project_root: Path
    config_path: Path
    working_directory: Path
    overlay_path: Path
    vendor_root: Path
    official_config: Any
    config_environment: Mapping[str, str | None]
    checkpoint: Path | None
    vlm_directory: Path
    required_assets: tuple[Path, ...]
    configured_num_gpus: int | None
    runtime_num_gpus: int
    training: bool


@dataclass(frozen=True)
class OfficialComponents:
    native_model: torch.nn.Module
    official_config: Any
    native_transform: Any
    configured_num_gpus: int | None
    runtime_num_gpus: int
    flavor: str


def _value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _assign(value: Any, name: str, item: Any) -> None:
    if isinstance(value, Mapping):
        value[name] = item
    else:
        setattr(value, name, item)


def _nested(value: Any, *names: str) -> Any:
    for name in names:
        value = _value(value, name)
        if value is None:
            return None
    return value


def _resolve_path(value: Any, base: Path, *, label: str) -> Path:
    if value in (None, ""):
        raise ModelConfigError(f"UniDriveVLA requires {label}")
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ModelConfigError(f"UniDriveVLA {label} does not exist: {path}")
    return path


def _require_directory(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise ModelConfigError(f"UniDriveVLA {label} does not exist: {path}")
    return path


@contextmanager
def _scoped_environment(directory: Path, values: Mapping[str, str | None]):
    previous_cwd = Path.cwd()
    previous = {name: os.environ.get(name) for name in values}
    try:
        os.chdir(directory)
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        yield
    finally:
        os.chdir(previous_cwd)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _default_config_loader(path: Path) -> Any:
    try:
        from mmcv import Config
    except ImportError as exc:
        raise ModelConfigError(
            "UniDriveVLA construction requires the pinned MMCV environment"
        ) from exc
    return Config.fromfile(str(path))


def _snapshot_package_namespaces() -> tuple[tuple[ModuleType, dict[str, Any]], ...]:
    """Capture package attributes that import machinery may populate."""

    snapshots: list[tuple[ModuleType, dict[str, Any]]] = []
    seen: set[int] = set()
    mutable_roots = ("transformers", "mmcv", "projects", "mmdet3d", __package__)
    for module_name, module in sys.modules.copy().items():
        if (
            isinstance(module, ModuleType)
            and (
                hasattr(module, "__path__")
                or any(
                    module_name == root or module_name.startswith(f"{root}.")
                    for root in mutable_roots
                )
            )
            and id(module) not in seen
        ):
            seen.add(id(module))
            snapshots.append((module, dict(module.__dict__)))
    return tuple(snapshots)


def _restore_import_state(
    modules: Mapping[str, ModuleType],
    package_namespaces: tuple[tuple[ModuleType, dict[str, Any]], ...],
    paths: list[str],
) -> None:
    """Restore module membership plus attributes installed on existing packages."""

    extension_roots: set[str] = set()
    for name, module in tuple(sys.modules.items()):
        if name in modules or not isinstance(module, ModuleType):
            continue
        spec = getattr(module, "__spec__", None)
        loader = getattr(spec, "loader", None)
        origin = getattr(spec, "origin", None) or getattr(module, "__file__", None)
        extension_backed = isinstance(
            loader, importlib.machinery.ExtensionFileLoader
        ) or (
            origin is not None
            and str(origin).endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
        )
        if not extension_backed:
            for raw_directory in getattr(module, "__path__", ()):
                try:
                    extension_backed = any(
                        child.is_file()
                        and child.name.endswith(
                            tuple(importlib.machinery.EXTENSION_SUFFIXES)
                        )
                        for child in Path(raw_directory).iterdir()
                    )
                except OSError:
                    continue
                if extension_backed:
                    break
        if extension_backed:
            extension_roots.add(name.partition(".")[0])

    sys.path[:] = paths
    for name in tuple(sys.modules):
        if name not in modules and name.partition(".")[0] not in extension_roots:
            sys.modules.pop(name, None)
    sys.modules.update(modules)
    for module, namespace in package_namespaces:
        if module.__name__.partition(".")[0] in extension_roots:
            continue
        for name in tuple(module.__dict__):
            if name not in namespace:
                module.__dict__.pop(name, None)
        module.__dict__.update(namespace)
    importlib.invalidate_caches()


def _load_config_without_import_side_effects(
    loader: Callable[[Path], Any], path: Path
) -> Any:
    modules = dict(sys.modules)
    package_namespaces = _snapshot_package_namespaces()
    paths = list(sys.path)
    backend = (
        torch.backends.cudnn.benchmark,
        getattr(torch.backends.cudnn, "allow_tf32", None),
        getattr(torch.backends.cuda.matmul, "allow_tf32", None),
    )
    try:
        return deepcopy(loader(path))
    finally:
        _restore_import_state(modules, package_namespaces, paths)
        torch.backends.cudnn.benchmark = backend[0]
        if backend[1] is not None:
            torch.backends.cudnn.allow_tf32 = backend[1]
        if backend[2] is not None:
            torch.backends.cuda.matmul.allow_tf32 = backend[2]


def _path_environment(
    values: Mapping[str, Any], working_directory: Path, *, effective_num_gpus: int
) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    path_names = {
        "PROJECT_DIR",
        "VLM_PRETRAINED_PATH",
        "OCCWORLD_VAE_PATH",
        "STAGE1_CHECKPOINT",
        "DEEPSPEED_CONFIG",
        "DATA_INFOS_ROOT",
    }
    for raw_name, raw_value in values.items():
        name = str(raw_name)
        if raw_value is None:
            result[name] = None
        elif name in path_names:
            result[name] = str(_resolve_path(raw_value, working_directory, label=name))
        else:
            result[name] = str(raw_value)
    result["NUM_GPUS"] = str(effective_num_gpus)
    return result


def _validate_hf_directory(path: Path) -> None:
    _require_directory(path, "released Stage-1 VLM directory")
    if not any(path.glob("*.safetensors")):
        raise ModelConfigError(
            f"UniDriveVLA Stage-1 VLM directory has no *.safetensors weights: {path}"
        )
    _require_file(path / "config.json", "Stage-1 VLM config.json")
    if not any(
        (path / name).is_file()
        for name in ("preprocessor_config.json", "processor_config.json")
    ):
        raise ModelConfigError(
            "UniDriveVLA Stage-1 VLM directory requires preprocessor_config.json "
            f"or processor_config.json: {path}"
        )
    _require_file(path / "tokenizer_config.json", "Stage-1 tokenizer_config.json")
    has_tokenizer_json = (path / "tokenizer.json").is_file()
    has_vocab_merges = (path / "vocab.json").is_file() and (path / "merges.txt").is_file()
    if not (has_tokenizer_json or has_vocab_merges):
        raise ModelConfigError(
            "UniDriveVLA Stage-1 VLM directory requires tokenizer.json or the "
            f"equivalent vocab.json plus merges.txt assets: {path}"
        )


def _preflight_aliases(project_root: Path, vendor_root: Path, flavor: str) -> None:
    existing_projects = sys.modules.get("projects")
    if existing_projects is not None:
        expected_name = f"{__package__}.{flavor}.projects"
        origin = Path(str(getattr(existing_projects, "__file__", "")))
        if (
            getattr(existing_projects, "__name__", "") != expected_name
            and (not origin.exists() or project_root not in origin.resolve().parents)
        ):
            raise ModelConfigError(
                "A foreign projects package is already loaded; run UniDriveVLA "
                "flavors in separate processes"
            )
    existing_vendor = sys.modules.get("mmdet3d")
    if existing_vendor is not None:
        origin = Path(str(getattr(existing_vendor, "__file__", "")))
        if not origin.exists() or vendor_root not in origin.resolve().parents:
            raise ModelConfigError(
                "A foreign mmdet3d package is already loaded; use the bundled vendor stack"
            )


def preflight_runtime(
    config: Mapping[str, Any],
    *,
    distributed: Any,
    package_root: str | Path | None = None,
    config_loader: Callable[[Path], Any] | None = None,
) -> RuntimePlan:
    """Resolve every construction input without installing process-global aliases."""

    full_config = normalized_config(config)
    native_config = model_config(full_config)
    flavor = str(native_config.get("FLAVOR", "nuscenes")).lower()
    if flavor not in {"nuscenes", "bench2drive"}:
        raise ModelConfigError("UniDriveVLA MODEL.FLAVOR must be nuscenes or bench2drive")
    role = str(native_config.get("CHECKPOINT_ROLE", "none")).lower()
    if role not in _ROLES:
        raise ModelConfigError(
            f"UniDriveVLA MODEL.CHECKPOINT_ROLE must be one of {sorted(_ROLES)}"
        )
    mode = str(_nested(full_config, "RUN", "MODE") or "train").lower()
    training = mode in {"train", "training"}
    published_stage = str(native_config.get("PUBLISHED_STAGE", "")).lower()
    native_stage = str(native_config.get("NATIVE_CONFIG_STAGE", "")).lower()
    valid_stage_role = (
        (published_stage, native_stage, role) == ("stage2", "stage1", "none")
        or (
            training
            and (published_stage, native_stage, role)
            == ("stage3", "stage2", "released_stage2_initializer")
        )
        or (
            not training
            and (published_stage, native_stage, role)
            == ("stage3", "stage2", "released_stage3_overlay")
        )
    )
    if not valid_stage_role:
        raise ModelConfigError(
            "UniDriveVLA published/native stage and checkpoint role are incompatible "
            f"for RUN.MODE={mode!r}: published={published_stage!r}, "
            f"native={native_stage!r}, role={role!r}"
        )

    enabled = bool(getattr(distributed, "enabled", False))
    world_size = int(getattr(distributed, "world_size", 1))
    raw_environment = native_config.get("CONFIG_ENV", {})
    if not isinstance(raw_environment, Mapping):
        raise ModelConfigError("UniDriveVLA MODEL.CONFIG_ENV must be a mapping")
    configured = raw_environment.get("NUM_GPUS", native_config.get("NUM_GPUS"))
    if configured is not None:
        try:
            configured = int(configured)
        except (TypeError, ValueError) as exc:
            raise ModelConfigError("UniDriveVLA MODEL.CONFIG_ENV.NUM_GPUS must be an integer") from exc
    runtime_num_gpus = world_size if enabled else 1
    if enabled and configured is not None and configured != world_size:
        raise ModelConfigError(
            f"UniDriveVLA CONFIG_ENV.NUM_GPUS {configured} conflicts with runtime world size {world_size}"
        )

    default_root = Path(__file__).resolve().parent
    selected_root = Path(package_root).resolve() if package_root is not None else default_root
    project_root = _require_directory(selected_root / flavor, f"bundled {flavor} flavor")
    config_path = _require_file(
        _resolve_path(
            native_config.get("OFFICIAL_CONFIG_FILE"),
            project_root,
            label="MODEL.OFFICIAL_CONFIG_FILE",
        ),
        "official config",
    )
    working_directory = _require_directory(
        _resolve_path(
            native_config.get("WORKING_DIRECTORY", project_root),
            project_root,
            label="MODEL.WORKING_DIRECTORY",
        ),
        "working directory",
    )
    overlay_path = _require_file(
        selected_root
        / "qwenvl3"
        / "transformers_replace"
        / "models"
        / "qwen3_vl"
        / "modeling_qwen3_vl.py",
        "Qwen3-VL overlay",
    )
    vendor_root = selected_root.parents[1] / "vendor" / "mmdetection3d_1_0_0rc6"
    if selected_root == default_root:
        _require_directory(vendor_root, "bundled MMDetection3D vendor root")
        try:
            installed = importlib.metadata.version("transformers")
        except importlib.metadata.PackageNotFoundError as exc:
            raise ModelConfigError("UniDriveVLA requires transformers==4.57.1") from exc
        if installed != _PINNED_TRANSFORMERS:
            raise ModelConfigError(
                f"UniDriveVLA requires transformers=={_PINNED_TRANSFORMERS}, got {installed}"
            )
        _preflight_aliases(project_root, vendor_root, flavor)

    environment = _path_environment(
        raw_environment, working_directory, effective_num_gpus=runtime_num_gpus
    )
    loader = config_loader or _default_config_loader
    with _scoped_environment(working_directory, environment):
        official = _load_config_without_import_side_effects(loader, config_path)

    planning_head = _nested(official, "model", "planning_head")
    raw_vlm = environment.get("VLM_PRETRAINED_PATH") or _value(
        planning_head, "pretrained_path"
    )
    vlm_directory = _resolve_path(
        raw_vlm, working_directory, label="released Stage-1 VLM directory"
    )
    _validate_hf_directory(vlm_directory)
    if planning_head is not None:
        _assign(planning_head, "pretrained_path", str(vlm_directory))

    required_assets: list[Path] = []
    if flavor == "nuscenes":
        raw_occ = environment.get("OCCWORLD_VAE_PATH") or _value(
            planning_head, "occworld_vae_path"
        )
        occ = _require_file(
            _resolve_path(raw_occ, working_directory, label="nuScenes OccVAE"),
            "nuScenes OccVAE",
        )
        required_assets.append(occ)
        if planning_head is not None:
            _assign(planning_head, "occworld_vae_path", str(occ))

    decoder = _value(planning_head, "unified_decoder_cfg")
    for bank_name, label in (
        ("det_instance_bank", "detection anchor"),
        ("map_instance_bank", "map anchor"),
    ):
        bank = _value(decoder, bank_name)
        raw_anchor = _value(bank, "anchor")
        if raw_anchor not in (None, ""):
            anchor = _require_file(
                _resolve_path(raw_anchor, working_directory, label=label), label
            )
            required_assets.append(anchor)
            _assign(bank, "anchor", str(anchor))
    selected_tasks = {str(name).lower() for name in (_value(decoder, "task_select", ()) or ())}
    raw_motion = _value(decoder, "motion_anchor")
    if "motion" in selected_tasks and raw_motion not in (None, ""):
        motion = _require_file(
            _resolve_path(raw_motion, working_directory, label="motion anchor"),
            "motion anchor",
        )
        required_assets.append(motion)
        _assign(decoder, "motion_anchor", str(motion))

    if training and bool(_value(official, "deepspeed", False)):
        deepspeed = _require_file(
            _resolve_path(
                environment.get("DEEPSPEED_CONFIG"),
                working_directory,
                label="training DeepSpeed config",
            ),
            "training DeepSpeed config",
        )
        environment["DEEPSPEED_CONFIG"] = str(deepspeed)

    checkpoint: Path | None
    if role == "none":
        checkpoint = None
    elif role == "released_stage2_initializer":
        raw_checkpoint = _value(official, "load_from") or environment.get(
            "STAGE1_CHECKPOINT"
        )
        checkpoint = _require_file(
            _resolve_path(
                raw_checkpoint, working_directory, label="released Stage-2 initializer"
            ),
            "released Stage-2 initializer",
        )
        _assign(official, "load_from", str(checkpoint))
    else:
        checkpoint = _require_file(
            _resolve_path(
                native_config.get("CHECKPOINT"),
                working_directory,
                label="released Stage-3 overlay",
            ),
            "released Stage-3 overlay",
        )

    return RuntimePlan(
        flavor=flavor,
        role=role,
        package_root=selected_root,
        project_root=project_root,
        config_path=config_path,
        working_directory=working_directory,
        overlay_path=overlay_path,
        vendor_root=vendor_root,
        official_config=official,
        config_environment=environment,
        checkpoint=checkpoint,
        vlm_directory=vlm_directory,
        required_assets=tuple(dict.fromkeys(required_assets)),
        configured_num_gpus=configured,
        runtime_num_gpus=runtime_num_gpus,
        training=training,
    )


def _attribute_snapshot(module_name: str, attribute: str):
    module = sys.modules.get(module_name)
    if module is None:
        return None, False, None
    return module, hasattr(module, attribute), getattr(module, attribute, None)


def _restore_attribute(snapshot, attribute: str) -> None:
    module, existed, value = snapshot
    if module is None:
        return
    if existed:
        setattr(module, attribute, value)
    elif hasattr(module, attribute):
        delattr(module, attribute)


def _active_runtime_bindings() -> tuple[Any, ...]:
    qwen_parent = sys.modules.get("transformers.models.qwen3_vl")
    mmcv_parallel = sys.modules.get("mmcv.parallel")
    return (
        sys.modules.get("projects", _MISSING),
        sys.modules.get("mmdet", _MISSING),
        sys.modules.get("mmdet3d", _MISSING),
        sys.modules.get(
            "transformers.models.qwen3_vl.modeling_qwen3_vl", _MISSING
        ),
        getattr(qwen_parent, "modeling_qwen3_vl", _MISSING),
        getattr(mmcv_parallel, "MMDeepSpeedEngine", _MISSING),
        bool(torch.backends.cudnn.benchmark),
        getattr(torch.backends.cudnn, "allow_tf32", None),
        getattr(torch.backends.cuda.matmul, "allow_tf32", None),
    )


def _bindings_match(expected: tuple[Any, ...]) -> bool:
    current = _active_runtime_bindings()
    return all(
        current[index] is expected[index] for index in range(6)
    ) and current[6:] == expected[6:]


@contextmanager
def transactional_activation(plan: Any, *, activate: Callable[[], Any]):
    """Commit one successful flavor activation or restore the exact prior process."""

    global _ACTIVE_BINDINGS, _ACTIVE_FLAVOR
    flavor = str(plan.flavor)
    if _ACTIVE_FLAVOR is not None:
        if _ACTIVE_FLAVOR != flavor:
            raise ModelConfigError(
                "A different UniDriveVLA flavor is active; run flavors in separate processes"
            )
        if _ACTIVE_BINDINGS is None or not _bindings_match(_ACTIVE_BINDINGS):
            raise ModelConfigError(
                "An active UniDriveVLA runtime binding was replaced; restart the process"
            )
        yield
        return

    modules = dict(sys.modules)
    package_namespaces = _snapshot_package_namespaces()
    paths = list(sys.path)
    environment = dict(os.environ)
    cwd = Path.cwd()
    overlay_attr = _attribute_snapshot(
        "transformers.models.qwen3_vl", "modeling_qwen3_vl"
    )
    shim_attr = _attribute_snapshot("mmcv.parallel", "MMDeepSpeedEngine")
    backend = (
        torch.backends.cudnn.benchmark,
        getattr(torch.backends.cudnn, "allow_tf32", None),
        getattr(torch.backends.cuda.matmul, "allow_tf32", None),
    )
    try:
        activate()
        yield
    except BaseException:
        _restore_import_state(modules, package_namespaces, paths)
        _restore_attribute(overlay_attr, "modeling_qwen3_vl")
        _restore_attribute(shim_attr, "MMDeepSpeedEngine")
        torch.backends.cudnn.benchmark = backend[0]
        if backend[1] is not None:
            torch.backends.cudnn.allow_tf32 = backend[1]
        if backend[2] is not None:
            torch.backends.cuda.matmul.allow_tf32 = backend[2]
        _ACTIVE_BINDINGS = None
        _ACTIVE_FLAVOR = None
        raise
    else:
        _ACTIVE_BINDINGS = _active_runtime_bindings()
        _ACTIVE_FLAVOR = flavor
    finally:
        os.chdir(cwd)
        os.environ.clear()
        os.environ.update(environment)


def _install_qwen_overlay(path: Path) -> None:
    try:
        transformers = importlib.import_module("transformers")
        package = importlib.import_module("transformers.models.qwen3_vl")
    except ImportError as exc:
        raise ModelConfigError("UniDriveVLA requires transformers==4.57.1") from exc
    if str(getattr(transformers, "__version__", "")) != _PINNED_TRANSFORMERS:
        raise ModelConfigError(
            f"UniDriveVLA requires transformers=={_PINNED_TRANSFORMERS}"
        )
    name = "transformers.models.qwen3_vl.modeling_qwen3_vl"
    existing = sys.modules.get(name)
    if existing is not None:
        origin = Path(str(getattr(existing, "__file__", "")))
        if origin.exists() and origin.resolve() == path.resolve():
            setattr(package, "modeling_qwen3_vl", existing)
            return
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ModelConfigError(f"Cannot load UniDriveVLA Qwen overlay: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    setattr(package, "modeling_qwen3_vl", module)


def _install_mmcv_shim() -> None:
    try:
        parallel = importlib.import_module("mmcv.parallel")
    except ImportError as exc:
        raise ModelConfigError("UniDriveVLA requires MMCV with CUDA support") from exc
    if hasattr(parallel, "MMDeepSpeedEngine"):
        return
    try:
        engine = importlib.import_module("deepspeed").DeepSpeedEngine
    except (ImportError, AttributeError) as exc:
        raise ModelConfigError("UniDriveVLA requires DeepSpeed 0.14.4") from exc
    parallel.MMDeepSpeedEngine = engine


def _activate_runtime(plan: RuntimePlan) -> None:
    _preflight_aliases(plan.project_root, plan.vendor_root, plan.flavor)
    from cwmdrivevla.vendor.mmdetection3d_1_0_0rc6.activate import (
        activate_mmdetection3d,
    )

    activate_mmdetection3d()
    projects_name = f"{__package__}.{plan.flavor}.projects"
    bundled_projects = importlib.import_module(projects_name)
    existing = sys.modules.get("projects")
    if existing is not None and existing is not bundled_projects:
        raise ModelConfigError(
            "A foreign projects package is already loaded; run flavors in separate processes"
        )
    sys.modules["projects"] = bundled_projects
    _install_qwen_overlay(plan.overlay_path)
    _install_mmcv_shim()
    torch.backends.cudnn.benchmark = bool(
        _value(plan.official_config, "cudnn_benchmark", False)
    )
    # Match the pinned official runner's observed PyTorch backend defaults even
    # when this integration is activated after another model changed them.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    importlib.import_module("projects.mmdet3d_plugin")


def _extract_state(payload: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise ModelConfigError("UniDriveVLA official checkpoint must be a mapping")
    framework_keys = {"model", "optimizers", "schedulers", "scaler", "global_step"}
    if framework_keys.issubset(payload):
        raise ModelConfigError(
            "UniDriveVLA official checkpoint loader cannot consume a framework resume envelope"
        )
    if isinstance(payload.get("module"), Mapping):
        state = payload["module"]
    elif isinstance(payload.get("state_dict"), Mapping):
        state = payload["state_dict"]
    elif all(isinstance(value, torch.Tensor) for value in payload.values()):
        state = payload
    else:
        raise ModelConfigError(
            "UniDriveVLA official checkpoint requires top-level module or state_dict"
        )
    if not all(isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()):
        raise ModelConfigError("UniDriveVLA official checkpoint state must map strings to tensors")
    return state


def _normalize_checkpoint_keys(
    state: Mapping[str, torch.Tensor],
) -> OrderedDict[str, torch.Tensor]:
    normalized: OrderedDict[str, torch.Tensor] = OrderedDict()
    sources: dict[str, str] = {}
    prefixes = ("module.", "_orig_mod.", "model.")
    for source, tensor in state.items():
        name = source
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    changed = True
                    break
        if name in normalized:
            raise ModelConfigError(
                "UniDriveVLA checkpoint prefix normalization collision: "
                f"{sources[name]!r} and {source!r} -> {name!r}"
            )
        normalized[name] = tensor
        sources[name] = source
    return normalized


def _checkpoint_structural_manifest(
    state: Mapping[str, torch.Tensor],
) -> Mapping[str, Any]:
    """Summarize an already-loaded state dict without retaining tensor values."""

    entries = tuple(
        MappingProxyType(
            {
                "name": name,
                "shape": tuple(int(size) for size in value.shape),
                "dtype": str(value.dtype),
                "numel": int(value.numel()),
            }
        )
        for name, value in sorted(state.items())
    )
    encoded_entries = [
        {"name": entry["name"], "shape": list(entry["shape"]), "dtype": entry["dtype"], "numel": entry["numel"]}
        for entry in entries
    ]
    digest = hashlib.sha256(
        json.dumps(encoded_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return MappingProxyType(
        {
            "entries": entries,
            "sha256": digest,
            "counts": MappingProxyType(
                {
                    "entries": len(entries),
                    "numel": sum(entry["numel"] for entry in entries),
                }
            ),
        }
    )


def load_official_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    role: str,
    strict: bool,
):
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    else:
        # The released DeepSpeed checkpoint stores ordinary ``set`` metadata
        # alongside its tensor state.  Keep the restricted weights-only loader
        # and allow only that built-in container for the duration of this load.
        with safe_globals([set]):
            payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = _normalize_checkpoint_keys(_extract_state(payload))
    target = model.state_dict()
    if role == "released_stage3_overlay":
        overbroad = [
            name
            for name in state
            if not name.startswith("planning_head.")
        ]
        if overbroad:
            raise ModelConfigError(
                "UniDriveVLA released Stage-3 checkpoint must be a "
                f"planning_head-only overlay; non-planning keys: {overbroad}"
            )
    unexpected = [name for name in state if name not in target]
    mismatched = [
        (name, tuple(state[name].shape), tuple(target[name].shape))
        for name in state.keys() & target.keys()
        if tuple(state[name].shape) != tuple(target[name].shape)
    ]
    if mismatched:
        details = ", ".join(
            f"{name}: checkpoint{source} != model{destination}"
            for name, source, destination in mismatched
        )
        raise ModelConfigError(f"UniDriveVLA checkpoint shape mismatch: {details}")
    compatible = OrderedDict(
        (name, tensor)
        for name, tensor in state.items()
        if name in target and tuple(tensor.shape) == tuple(target[name].shape)
    )
    meaningful = [
        name
        for name in compatible
        if role != "released_stage3_overlay" or name.startswith("planning_head.")
    ]
    if not meaningful:
        raise ModelConfigError(
            "UniDriveVLA official checkpoint has zero meaningful matched model keys"
        )
    missing = [name for name in target if name not in compatible]
    if strict and (missing or unexpected):
        clauses = []
        if missing:
            clauses.append(f"Missing key(s) in state_dict: {missing}")
        if unexpected:
            clauses.append(f"Unexpected key(s) in state_dict: {unexpected}")
        raise RuntimeError("Error(s) in loading state_dict for UniDriveVLA: " + "; ".join(clauses))
    result = model.load_state_dict(compatible, strict=False, assign=False)
    # Preserve small, immutable observability metadata from this *same* load.
    # The raw checkpoint payload and tensors are deliberately not retained.
    model._cwmdrivevla_checkpoint_load_report = MappingProxyType(
        {
            "role": role,
            "matched": len(compatible),
            "missing": len(missing),
            "unexpected": len(unexpected),
            "mismatched_shape": len(mismatched),
            "manifest": _checkpoint_structural_manifest(state),
        }
    )
    return type(result)(missing, unexpected)


def build_native_model(
    plan: Any,
    *,
    build_detector: Callable[..., torch.nn.Module],
    checkpoint_loader: Callable[..., Any] = load_official_checkpoint,
) -> torch.nn.Module:
    official = plan.official_config
    native = build_detector(
        _value(official, "model"),
        train_cfg=_value(official, "train_cfg"),
        test_cfg=_value(official, "test_cfg"),
    )
    native.init_weights()
    if plan.role != "none":
        if plan.checkpoint is None:
            raise ModelConfigError(
                f"UniDriveVLA checkpoint role {plan.role} requires a checkpoint"
            )
        checkpoint_loader(
            native, plan.checkpoint, role=plan.role, strict=False
        )
    return native


def _native_transform(plan: RuntimePlan, official: Any) -> Any:
    try:
        pipeline = importlib.import_module("mmdet3d.datasets.pipelines")
        transforms = importlib.import_module(
            f"cwmdrivevla.datasets.transforms.unidrivevla.{plan.flavor}"
        )
        common = importlib.import_module("cwmdrivevla.datasets.transforms.unidrivevla")
    except ImportError as exc:
        raise ModelConfigError("UniDriveVLA native image transforms are unavailable") from exc
    data = _value(official, "data")
    train_data = _value(data, "train")
    augmentation = deepcopy(_value(train_data, "data_aug_conf", {}))
    return common.OfficialUniDriveImageTransform(
        loader=pipeline.LoadMultiViewImageFromFiles(to_float32=True),
        resize=transforms.ResizeCropFlipImage(),
        photometric=transforms.PhotoMetricDistortionMultiViewImage(),
        data_aug_conf=augmentation,
    )


def construct_official_components(
    config: Mapping[str, Any],
    *,
    device: torch.device,
    distributed: Any,
) -> OfficialComponents:
    del device
    plan = preflight_runtime(config, distributed=distributed)
    with transactional_activation(plan, activate=lambda: _activate_runtime(plan)):
        with _scoped_environment(plan.working_directory, plan.config_environment):
            try:
                build_detector = importlib.import_module("mmdet.models").build_detector
            except (ImportError, AttributeError) as exc:
                raise ModelConfigError("UniDriveVLA requires its pinned MMDetection stack") from exc
            native = build_native_model(plan, build_detector=build_detector)
            transform = _native_transform(plan, plan.official_config)
    return OfficialComponents(
        native_model=native,
        official_config=plan.official_config,
        native_transform=transform,
        configured_num_gpus=plan.configured_num_gpus,
        runtime_num_gpus=plan.runtime_num_gpus,
        flavor=plan.flavor,
    )


__all__ = [
    "OfficialComponents",
    "RuntimePlan",
    "build_native_model",
    "construct_official_components",
    "load_official_checkpoint",
    "preflight_runtime",
    "transactional_activation",
]
