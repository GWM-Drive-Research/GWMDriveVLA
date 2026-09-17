from __future__ import annotations

import importlib
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch


def _install_einops_import_stub() -> set[str]:
    if importlib.util.find_spec("einops") is not None:
        return set()
    einops_stub = types.ModuleType("einops")
    einops_stub.__path__ = []

    def _unused_einops(*args, **kwargs):
        raise AssertionError("this focused test must not enter this einops path")

    def _torch_einsum(*args):
        *operands, pattern = args
        return torch.einsum(pattern.replace(" ", ""), *operands)

    einops_stub.einsum = _torch_einsum
    einops_stub.rearrange = _unused_einops
    einops_stub.reduce = _unused_einops
    einops_stub.repeat = _unused_einops
    sys.modules["einops"] = einops_stub
    einops_torch_stub = types.ModuleType("einops._torch_specific")
    einops_torch_stub._ops_were_registered_in_torchdynamo = True
    sys.modules["einops._torch_specific"] = einops_torch_stub
    return {"einops", "einops._torch_specific"}


@pytest.fixture(scope="module", autouse=True)
def _isolate_local_action_import_support():
    initial_modules = dict(sys.modules)
    initial_parent_attrs = {
        name: dict(module.__dict__)
        for name, module in initial_modules.items()
        if name == "cwmdrivevla.models"
        or name.startswith("cwmdrivevla.models.rsvla")
    }
    stub_names = _install_einops_import_stub()
    yield
    new_rsvla_modules = sorted(
        (
            name
            for name in set(sys.modules).difference(initial_modules)
            if name.startswith("cwmdrivevla.models.rsvla")
        ),
        key=lambda name: name.count("."),
        reverse=True,
    )
    missing = object()
    for name in new_rsvla_modules:
        module = sys.modules.get(name)
        parent_name, _, child_name = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and getattr(parent, child_name, missing) is module:
            previous = initial_parent_attrs.get(parent_name, {}).get(
                child_name, missing
            )
            if previous is missing:
                delattr(parent, child_name)
            else:
                setattr(parent, child_name, previous)
        sys.modules.pop(name, None)
    for name in stub_names:
        sys.modules.pop(name, None)


_NEURAL_IMPORT_PREAMBLE = r'''
import builtins
import importlib
import sys
import types
import warnings

import torch

einops = types.ModuleType("einops")
einops.__path__ = []
def unused_einops(*args, **kwargs):
    raise AssertionError("import-only dependency stub was executed")
einops.einsum = unused_einops
einops.rearrange = unused_einops
einops.reduce = unused_einops
einops.repeat = unused_einops
sys.modules["einops"] = einops
einops_torch = types.ModuleType("einops._torch_specific")
einops_torch._ops_were_registered_in_torchdynamo = True
sys.modules["einops._torch_specific"] = einops_torch

transformers = types.ModuleType("transformers")
transformers.AutoModelForImageTextToText = type("AutoModelForImageTextToText", (), {})
transformers.AutoModel = type("AutoModel", (), {})
transformers.AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})
sys.modules["transformers"] = transformers
sys.modules["transformers.models"] = types.ModuleType("transformers.models")
sys.modules["transformers.models.qwen3"] = types.ModuleType("transformers.models.qwen3")
modeling_qwen3 = types.ModuleType("transformers.models.qwen3.modeling_qwen3")
modeling_qwen3.repeat_kv = lambda value, groups: value
sys.modules["transformers.models.qwen3.modeling_qwen3"] = modeling_qwen3

addict = types.ModuleType("addict")
addict.Dict = dict
sys.modules["addict"] = addict
warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
'''


def _run_stubbed_neural_subprocess(body: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _NEURAL_IMPORT_PREAMBLE + textwrap.dedent(body)],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not result.stdout.strip(), result.stdout
    assert not result.stderr.strip(), result.stderr


def test_action_import_teardown_removes_stale_parent_package_attribute():
    _run_stubbed_neural_subprocess(
        r'''
import importlib.util
from pathlib import Path

from cwmdrivevla import models

sys.modules["einops"].__spec__ = importlib.util.spec_from_loader(
    "einops", loader=None, is_package=True
)
sentinel = object()
models._rsvla_fixture_sentinel = sentinel
assert "cwmdrivevla.models.rsvla" not in sys.modules
assert not hasattr(models, "rsvla"), "probe started with an rsvla package attribute"

test_path = Path.cwd() / "tests" / "test_rsvla_native.py"
spec = importlib.util.spec_from_file_location("_rsvla_fixture_probe", test_path)
test_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(test_module)
fixture_run = (
    test_module._isolate_local_action_import_support.__pytest_wrapped__.obj()
)
next(fixture_run)
from cwmdrivevla.models import rsvla as stubbed_rsvla
stubbed_builder = stubbed_rsvla.build_action_space

try:
    next(fixture_run)
except StopIteration:
    pass
else:
    raise AssertionError("fixture teardown did not finish")

assert "cwmdrivevla.models.rsvla" not in sys.modules
assert not hasattr(models, "rsvla"), "teardown left the stale rsvla package attribute"
assert sys.modules["cwmdrivevla.models"] is models
assert models._rsvla_fixture_sentinel is sentinel

from cwmdrivevla.models import rsvla as fresh_rsvla
assert fresh_rsvla is not stubbed_rsvla
assert fresh_rsvla.build_action_space is not stubbed_builder
'''
    )


_REFERENCE_RELATIVE = Path(
    ".review/rs-vla-20260916/rs_vla-ff_qwen3.5/flex_project/FlexDrive"
)


def _archive_root() -> Path:
    explicit = os.environ.get("RSVLA_SOURCE_ROOT")
    if explicit:
        path = Path(explicit)
        if not path.is_dir():
            pytest.fail(f"Explicit RSVLA_SOURCE_ROOT is not a directory: {path}")
        return path
    worktree_root = Path(__file__).resolve().parents[1]
    candidates = (
        worktree_root / _REFERENCE_RELATIVE,
        worktree_root.parents[1] / _REFERENCE_RELATIVE,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    pytest.skip("read-only RSVLA archive is unavailable for reference parity")


@pytest.fixture
def action_config() -> dict[str, object]:
    return {
        "_target_": (
            "alpamayo_utils.alpamayo_r1.action_space.unicycle_accel_curvature."
            "UnicycleAccelCurvatureActionSpace"
        ),
        "dt": 0.1,
        "n_waypoints": 3,
        "accel_mean": 0.0,
        "accel_std": 1.0,
        "curvature_mean": 0.0,
        "curvature_std": 1.0,
        "accel_bounds": [-9.8, 9.8],
        "curvature_bounds": [-0.33, 0.33],
        "theta_lambda": 1e-6,
        "theta_ridge": 1e-8,
        "v_lambda": 1e-6,
        "v_ridge": 1e-4,
        "a_lambda": 1e-4,
        "a_ridge": 1e-4,
        "kappa_lambda": 1e-4,
        "kappa_ridge": 1e-4,
    }


@pytest.fixture
def history() -> tuple[torch.Tensor, torch.Tensor]:
    xyz = torch.zeros(1, 2, 3)
    rot = torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1)
    return xyz, rot


def test_native_query_closure_imports_without_llamafactory():
    prior_transformers = sys.modules.get("transformers")
    _run_stubbed_neural_subprocess(
        r'''
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "llamafactory" or name.startswith("llamafactory."):
        raise AssertionError(f"native closure imported forbidden dependency {name}")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
native = importlib.import_module("cwmdrivevla.models.rsvla.native")
model_query = importlib.import_module("cwmdrivevla.models.rsvla.native.model_query")
configs = importlib.import_module("cwmdrivevla.models.rsvla.native.configs")
assert native.SeqMVModelWithQueryHead is model_query.SeqMVModelWithQueryHead
assert native.ActionDecoderHead is model_query.ActionDecoderHead
assert native.SeqMVModelConfig is configs.SeqMVModelConfig
assert "llamafactory" not in sys.modules
'''
    )
    assert sys.modules.get("transformers") is prior_transformers
    assert "cwmdrivevla.models.rsvla.native.model_query" not in sys.modules


def test_optional_query_side_heads_and_losses_remain_importable():
    _run_stubbed_neural_subprocess(
        r'''
from cwmdrivevla.models.rsvla.native.centerline_attraction_loss import compute_centerline_attraction_loss
from cwmdrivevla.models.rsvla.native.integrated_xy_loss import UnicycleToXYIntegrator, compute_integrated_xy_loss
from cwmdrivevla.models.rsvla.native.model_query import TlVisCrossAttention
from cwmdrivevla.models.rsvla.native.perception.ld import SparseLDQueryDecoder, compute_ld_loss
assert callable(compute_centerline_attraction_loss)
assert callable(compute_integrated_xy_loss)
assert issubclass(UnicycleToXYIntegrator, torch.nn.Module)
assert issubclass(TlVisCrossAttention, torch.nn.Module)
assert issubclass(SparseLDQueryDecoder, torch.nn.Module)
assert callable(compute_ld_loss)
'''
    )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"accel_mean": None}, "accel_mean"),
        ({"accel_std": 0.0}, "accel_std"),
        ({"curvature_std": float("nan")}, "curvature_std"),
        ({"dt": 0.0}, "dt"),
        ({"n_waypoints": 0}, "n_waypoints"),
        ({"_target_": "other.ActionSpace"}, "_target_"),
    ],
)
def test_build_action_space_rejects_invalid_constants(action_config, mutation, match):
    from cwmdrivevla.models.rsvla.action_space import build_action_space

    config = dict(action_config)
    config.update(mutation)
    with pytest.raises((TypeError, ValueError), match=match):
        build_action_space(config)


def test_build_action_space_rejects_missing_release_statistics(action_config):
    from cwmdrivevla.models.rsvla.action_space import build_action_space

    config = dict(action_config)
    del config["curvature_mean"]
    with pytest.raises(ValueError, match="curvature_mean"):
        build_action_space(config)


@pytest.mark.parametrize(
    "target",
    [
        "alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        (
            "alpamayo_r1.action_space.unicycle_accel_curvature."
            "UnicycleAccelCurvatureActionSpace"
        ),
        "alpamayo_utils.alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        (
            "alpamayo_utils.alpamayo_r1.action_space.unicycle_accel_curvature."
            "UnicycleAccelCurvatureActionSpace"
        ),
    ],
)
def test_build_action_space_accepts_verified_original_target_aliases(action_config, target):
    from cwmdrivevla.models.rsvla.action_space import build_action_space

    config = dict(action_config)
    config["_target_"] = target
    space = build_action_space(config)
    assert space.get_action_space_dims() == (3, 2)


@pytest.mark.parametrize(
    "ridge_key", ["theta_ridge", "v_ridge", "a_ridge", "kappa_ridge"]
)
def test_build_action_space_rejects_zero_ridge_before_stationary_solver(
    action_config, ridge_key
):
    from cwmdrivevla.models.rsvla.action_space import build_action_space

    config = dict(action_config)
    config[ridge_key] = 0.0
    if ridge_key == "kappa_ridge":
        config["kappa_lambda"] = 0.0
    with pytest.raises(ValueError, match=ridge_key):
        build_action_space(config)


def test_stationary_trajectory_encoding_completes_with_safe_ridges(action_config, history):
    from cwmdrivevla.models.rsvla.action_space import build_action_space

    history_xyz, history_rot = history
    future_xyz = torch.zeros(1, 3, 3)
    future_rot = torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 3, 1, 1)
    space = build_action_space(action_config)

    actions = space.traj_to_action(
        history_xyz,
        history_rot,
        future_xyz,
        future_rot,
        t0_states={"v": torch.zeros(1)},
    )

    assert actions.shape == (1, 3, 2)
    assert torch.isfinite(actions).all()


def test_zero_normalized_actions_preserve_constant_speed(action_config, history):
    from cwmdrivevla.models.rsvla.action_space import (
        actions_to_trajectory,
        build_action_space,
    )

    history_xyz, history_rot = history
    space = build_action_space(action_config)
    xy = actions_to_trajectory(
        torch.zeros(1, 3, 2),
        history_xyz,
        history_rot,
        space,
        speed_mps=torch.tensor([2.0]),
    )
    torch.testing.assert_close(
        xy, torch.tensor([[[0.2, 0.0], [0.4, 0.0], [0.6, 0.0]]])
    )


@pytest.mark.parametrize(
    "action_dtype",
    [torch.bfloat16, torch.float16],
    ids=["bfloat16-actions", "float16-actions"],
)
def test_mixed_precision_actions_decode_in_float32_history_context(
    action_config, action_dtype
):
    from cwmdrivevla.models.rsvla.action_space import (
        actions_to_trajectory,
        build_action_space,
    )

    config = dict(action_config)
    config.update(
        _target_="alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        n_waypoints=64,
        accel_mean=0.02902694707164455,
        accel_std=0.6810426736454882,
        curvature_mean=0.0002692167976330542,
        curvature_std=0.026148280660833106,
    )
    space = build_action_space(config)
    history_xyz = torch.zeros(1, 3, 3, dtype=torch.float32)
    history_rot = (
        torch.eye(3, dtype=torch.float32)
        .reshape(1, 1, 3, 3)
        .repeat(1, 3, 1, 1)
    )
    speed = torch.tensor([7.23], dtype=torch.float32)
    actions = (
        torch.linspace(-2.0, 2.0, 128, dtype=torch.float32)
        .reshape(1, 64, 2)
        .to(action_dtype)
        .requires_grad_(True)
    )
    reference_actions = actions.detach().clone().requires_grad_(True)

    actual_xy = actions_to_trajectory(
        actions,
        history_xyz,
        history_rot,
        space,
        speed_mps=speed,
    )
    reference_xyz, _ = space.action_to_traj(
        reference_actions.to(history_xyz.dtype),
        history_xyz,
        history_rot,
        t0_states={"v": speed},
    )
    reference_xy = reference_xyz[..., :2]

    assert actual_xy.dtype is torch.float32
    torch.testing.assert_close(actual_xy, reference_xy, rtol=0, atol=0)

    actual_xy.square().mean().backward()
    reference_xy.square().mean().backward()
    assert actions.grad is not None
    assert torch.isfinite(actions.grad).all()
    torch.testing.assert_close(actions.grad, reference_actions.grad, rtol=0, atol=0)


def test_normalization_integration_and_gradients_match_archive(action_config, history):
    from cwmdrivevla.models.rsvla.action_space import (
        actions_to_trajectory,
        build_action_space,
    )

    archive_python_root = str(_archive_root() / "alpamayo_utils")
    sys.path.insert(0, archive_python_root)
    try:
        reference_module = importlib.import_module(
            "alpamayo_r1.action_space.unicycle_accel_curvature"
        )
    finally:
        sys.path.remove(archive_python_root)

    history_xyz, history_rot = history
    config = dict(action_config)
    config.update(
        accel_mean=0.13,
        accel_std=0.7,
        curvature_mean=-0.02,
        curvature_std=0.11,
    )
    kwargs = {key: value for key, value in config.items() if key != "_target_"}
    copied = build_action_space(config)
    reference = reference_module.UnicycleAccelCurvatureActionSpace(**kwargs)

    copied_actions = torch.tensor(
        [[[0.2, -0.1], [0.0, 0.3], [-0.4, 0.2]]], requires_grad=True
    )
    reference_actions = copied_actions.detach().clone().requires_grad_(True)
    speed = torch.tensor([3.25])

    copied_xy = actions_to_trajectory(
        copied_actions, history_xyz, history_rot, copied, speed_mps=speed
    )
    reference_xyz, _ = reference.action_to_traj(
        reference_actions,
        history_xyz,
        history_rot,
        t0_states={"v": speed},
    )
    reference_xy = reference_xyz[..., :2]
    torch.testing.assert_close(copied_xy, reference_xy)

    copied_xy.square().sum().backward()
    reference_xy.square().sum().backward()
    torch.testing.assert_close(copied_actions.grad, reference_actions.grad)


def test_action_decoder_head_preserves_distributional_shape_and_gradient():
    _run_stubbed_neural_subprocess(
        r'''
from cwmdrivevla.models.rsvla.native.model_query import ActionDecoderHead
head = ActionDecoderHead(
    llm_hidden_size=8,
    decoder_hidden_size=8,
    num_queries=3,
    chunk_size=2,
    action_dim=2,
    num_layers=1,
    num_heads=2,
    ffn_dim=16,
    dropout=0.0,
    mlp_hidden_dims=(6,),
    predict_distribution=True,
)
query_hidden = torch.randn(2, 3, 8, requires_grad=True)
outputs = head(query_hidden)
assert set(outputs) == {"mean", "log_sigma"}
assert outputs["mean"].shape == (2, 2, 2)
assert outputs["log_sigma"].shape == (2, 2, 2)
(outputs["mean"].sum() + outputs["log_sigma"].sum()).backward()
assert query_hidden.grad is not None
'''
    )
