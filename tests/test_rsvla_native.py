from __future__ import annotations

import builtins
import importlib
import sys
import types
from pathlib import Path

import pytest
import torch


if importlib.util.find_spec("einops") is None:
    einops_stub = types.ModuleType("einops")
    einops_stub.__path__ = []

    def _unused_einops(*args, **kwargs):
        raise AssertionError("this focused test must not enter the smoothing-only einops path")

    einops_stub.einsum = _unused_einops
    einops_stub.rearrange = _unused_einops
    einops_stub.reduce = _unused_einops
    einops_stub.repeat = _unused_einops
    sys.modules["einops"] = einops_stub
    einops_torch_stub = types.ModuleType("einops._torch_specific")
    einops_torch_stub._ops_were_registered_in_torchdynamo = True
    sys.modules["einops._torch_specific"] = einops_torch_stub


_REFERENCE_RELATIVE = Path(
    ".review/rs-vla-20260916/rs_vla-ff_qwen3.5/flex_project/FlexDrive"
)


def _archive_root() -> Path:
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


def _stub_neural_import_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForImageTextToText = type("AutoModelForImageTextToText", (), {})
    transformers.AutoModel = type("AutoModel", (), {})
    transformers.AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})
    transformers_models = types.ModuleType("transformers.models")
    transformers_qwen3 = types.ModuleType("transformers.models.qwen3")
    transformers_modeling_qwen3 = types.ModuleType("transformers.models.qwen3.modeling_qwen3")
    transformers_modeling_qwen3.repeat_kv = lambda value, groups: value
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.models", transformers_models)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3", transformers_qwen3)
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3.modeling_qwen3",
        transformers_modeling_qwen3,
    )

    if importlib.util.find_spec("addict") is None:
        addict = types.ModuleType("addict")
        addict.Dict = dict
        monkeypatch.setitem(sys.modules, "addict", addict)


def test_native_query_closure_imports_without_llamafactory(monkeypatch: pytest.MonkeyPatch):
    _stub_neural_import_dependencies(monkeypatch)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "llamafactory" or name.startswith("llamafactory."):
            raise AssertionError(f"native closure imported forbidden dependency {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    native = importlib.import_module("cwmdrivevla.models.rsvla.native")
    model_query = importlib.import_module("cwmdrivevla.models.rsvla.native.model_query")
    configs = importlib.import_module("cwmdrivevla.models.rsvla.native.configs")

    assert native.SeqMVModelWithQueryHead is model_query.SeqMVModelWithQueryHead
    assert native.ActionDecoderHead is model_query.ActionDecoderHead
    assert native.SeqMVModelConfig is configs.SeqMVModelConfig
    assert "llamafactory" not in sys.modules


def test_optional_query_side_heads_and_losses_remain_importable(monkeypatch):
    _stub_neural_import_dependencies(monkeypatch)
    from cwmdrivevla.models.rsvla.native.centerline_attraction_loss import (
        compute_centerline_attraction_loss,
    )
    from cwmdrivevla.models.rsvla.native.integrated_xy_loss import (
        UnicycleToXYIntegrator,
        compute_integrated_xy_loss,
    )
    from cwmdrivevla.models.rsvla.native.model_query import TlVisCrossAttention
    from cwmdrivevla.models.rsvla.native.perception.ld import (
        SparseLDQueryDecoder,
        compute_ld_loss,
    )

    assert callable(compute_centerline_attraction_loss)
    assert callable(compute_integrated_xy_loss)
    assert issubclass(UnicycleToXYIntegrator, torch.nn.Module)
    assert issubclass(TlVisCrossAttention, torch.nn.Module)
    assert issubclass(SparseLDQueryDecoder, torch.nn.Module)
    assert callable(compute_ld_loss)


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


@pytest.mark.filterwarnings(
    "ignore:enable_nested_tensor is True, but self.use_nested_tensor is False.*:UserWarning"
)
def test_action_decoder_head_preserves_distributional_shape_and_gradient(monkeypatch):
    _stub_neural_import_dependencies(monkeypatch)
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
