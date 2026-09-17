from __future__ import annotations

import json
import ast
import importlib
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from cwmdrivevla.evaluation import EvaluationKey, build_evaluator
from cwmdrivevla.evaluation.ground_truth import DatasetGroundTruthProvider


ROOT = Path(__file__).resolve().parents[1]


def _action_config(path: Path, *, dt: float = 0.5, steps: int = 6) -> Path:
    config = {
        "_target_": "alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        "dt": dt, "n_waypoints": steps,
        "accel_mean": 0.0, "accel_std": 1.0,
        "curvature_mean": 0.0, "curvature_std": 1.0,
        "accel_bounds": [-9.8, 9.8], "curvature_bounds": [-0.33, 0.33],
        "theta_lambda": 1e-6, "theta_ridge": 1e-8,
        "v_lambda": 1e-6, "v_ridge": 1e-4,
        "a_lambda": 1e-4, "a_ridge": 1e-4,
        "kappa_lambda": 1e-4, "kappa_ridge": 1e-4,
    }
    path.write_text(json.dumps({"action_space_cfg": config}), encoding="utf-8")
    return path


def _sample(errors, *, bucket="default", candidates=None, actions=None):
    errors = np.asarray(errors, dtype=np.float64)
    gt = np.zeros((len(errors), 2), dtype=np.float64)
    pred = np.stack([errors, np.zeros_like(errors)], axis=-1)
    result = {"prediction": pred, "ground_truth": gt, "bucket": bucket}
    if candidates is not None:
        result["candidates"] = np.asarray(candidates, dtype=np.float64)
    if actions is not None:
        result["prediction_actions"], result["ground_truth_actions"] = actions
    return result


def test_horizon_l2_is_prefix_average_not_endpoint():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    result = summarize_native_samples([_sample([1, 3, 5, 7, 9, 11])], interval=0.5)["overall"]
    assert result["l2_1s"] == 2.0
    assert result["l2_2s"] == 4.0
    assert result["l2_3s"] == 6.0
    assert result["l2_avg123"] == 4.0


def test_global_reduction_is_sample_weighted_not_mean_of_buckets():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    result = summarize_native_samples([
        _sample([0, 0], bucket="small"),
        _sample([6, 6], bucket="large"),
        _sample([6, 6], bucket="large"),
    ], interval=0.5)
    assert result["overall"]["l2_1s"] == 4.0
    assert result["buckets"]["small"]["l2_1s"] == 0.0
    assert result["buckets"]["large"]["l2_1s"] == 6.0


def test_candidates_are_not_fabricated_and_minade_uses_all_actual_candidates():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    gt = np.zeros((4, 2), dtype=np.float64)
    top1 = np.full((4, 2), [10.0, 0.0])
    diverse = summarize_native_samples([
        {"prediction": top1, "ground_truth": gt, "candidates": [top1, gt]}
    ], interval=0.5)["overall"]
    deterministic = summarize_native_samples([
        {"prediction": top1, "ground_truth": gt}
    ], interval=0.5)["overall"]
    assert diverse["minade"] == 0.0
    assert diverse["candidate_count_mean"] == 2.0
    assert deterministic["minade"] == 10.0
    assert deterministic["candidate_count_mean"] == 1.0


def test_sparse_plan_seconds_only_select_top1_l2_grid():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    errors = np.arange(1.0, 65.0)
    actions = (np.ones((64, 2)), np.zeros((64, 2)))
    result = summarize_native_samples(
        [_sample(errors, actions=actions)], interval=0.1, plan_seconds=[1.0, 2.0]
    )["overall"]
    assert result["l2_all"] == 15.0
    assert result["minade"] == pytest.approx(32.5)
    assert result["minade_3s"] == pytest.approx(15.5)
    assert result["minade_6p4s"] == pytest.approx(32.5)
    assert result["action_mse"] == 1.0


@pytest.mark.parametrize("plan_seconds", [None, "dense", "all", [1.0, 2.0, 3.0]])
def test_unavailable_horizons_are_counted_and_never_clamped_or_padded(plan_seconds):
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    result = summarize_native_samples(
        [_sample(np.ones(20))], interval=0.1, plan_seconds=plan_seconds
    )["overall"]
    assert result["l2_2s"] == 1.0
    assert result["l2_2s_count"] == 1.0
    assert result["l2_3s_count"] == 0.0
    assert "l2_3s" not in result
    assert result["minade_3s_count"] == 0.0
    assert "minade_3s" not in result
    assert result["minade_6p4s_count"] == 0.0


@pytest.mark.parametrize("steps,interval,unavailable", [
    (9, .1, ("l2_1s", "l2_2s", "l2_3s", "minade_3s", "minade_6p4s")),
    (4, .7, ("l2_3s", "minade_3s", "minade_6p4s")),
    (9, .7, ("minade_6p4s",)),
])
@pytest.mark.parametrize("plan_seconds", [None, "dense", [1., 2., 3.]])
def test_named_metrics_require_actual_temporal_coverage(steps, interval, unavailable, plan_seconds):
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    sample = _sample(np.ones(steps))
    sample["candidates"] = np.stack([sample["prediction"], sample["ground_truth"]])
    summary = summarize_native_samples([sample], interval=interval, plan_seconds=plan_seconds)
    for result in (summary["overall"], summary["buckets"]["default"]):
        for name in unavailable:
            assert result[name + "_count"] == 0.0
            assert name not in result
        assert result["minade"] == 0.0
        assert result["candidate_count_mean"] == 2.0


def test_offgrid_covered_horizon_retains_source_rounding():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    result = summarize_native_samples([_sample([1, 2, 3, 4, 5])], interval=.7)["overall"]
    assert result["l2_3s"] == 2.5
    assert result["minade_3s"] == 2.5
    assert result["minade_3s_count"] == 1.0


def test_sub_interval_plan_seconds_are_rejected_instead_of_indexing_from_end():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    with pytest.raises(ValueError, match="native waypoint"):
        summarize_native_samples([_sample([1, 2])], interval=0.5, plan_seconds=[0.1])


def test_metric_primitives_match_independent_random_torch_oracle():
    import torch
    from cwmdrivevla.evaluation.pd.planning import (
        compute_l2_per_step, compute_min_ade, compute_min_ade_at_horizon,
    )
    rng = np.random.default_rng(123)
    for _ in range(20):
        prediction = rng.normal(size=(3, 64, 2)).astype(np.float32)
        target = rng.normal(size=(64, 2)).astype(np.float32)
        prediction_t = torch.from_numpy(prediction)
        target_t = torch.from_numpy(target)
        distances = torch.linalg.norm(
            prediction_t - target_t.unsqueeze(0), dim=-1
        )
        np.testing.assert_array_equal(
            compute_l2_per_step(prediction[0], target), distances[0].numpy()
        )
        assert compute_min_ade(prediction, target) == float(
            distances.mean(dim=1).min().item()
        )
        assert compute_min_ade_at_horizon(
            prediction, target, horizon_steps=30
        ) == float(
            distances[:, :30].mean(dim=1).min().item()
        )
    assert compute_min_ade_at_horizon(
        np.zeros((1, 20, 2)), np.zeros((20, 2)), horizon_steps=30
    ) is None


def test_controlled_original_metric_functions_match_random_fixtures():
    source_root = os.environ.get("RSVLA_SOURCE_ROOT")
    if not source_root:
        pytest.skip("Optional source oracle: set RSVLA_SOURCE_ROOT to the read-only archive root")
    source_path = (
        Path(source_root)
        / "project/FlexDrive/flexdrive/tools/infer_seq_mv/infer_eval_action_expert.py"
    )
    if not source_path.is_file():
        pytest.skip(f"Original metric oracle is unavailable: {source_path}")
    import torch
    from cwmdrivevla.evaluation.pd.planning import (
        compute_l2_per_step, compute_min_ade, compute_min_ade_at_horizon,
        summarize_native_samples,
    )

    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    wanted = {"compute_l2_per_step", "compute_min_ade", "compute_min_ade_at_horizon", "_summarize_metrics"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in definitions} == wanted
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), "exec"), namespace)

    generator = torch.Generator().manual_seed(77)
    samples = []
    source_l2 = torch.zeros(64)
    source_minade = source_h3 = source_h64 = source_action = 0.0
    for _ in range(5):
        prediction = torch.randn((3, 64, 2), generator=generator)
        target = torch.randn((64, 2), generator=generator)
        prediction_actions = torch.randn((64, 2), generator=generator)
        target_actions = torch.randn((64, 2), generator=generator)
        np.testing.assert_array_equal(
            compute_l2_per_step(prediction[0], target),
            namespace["compute_l2_per_step"](prediction[0], target).numpy(),
        )
        assert compute_min_ade(prediction, target) == namespace["compute_min_ade"](
            prediction, target
        )
        assert compute_min_ade_at_horizon(
            prediction, target, horizon_steps=30
        ) == namespace["compute_min_ade_at_horizon"](
            prediction, target, horizon_steps=30
        )
        source_l2 += namespace["compute_l2_per_step"](prediction[0], target)
        source_minade += namespace["compute_min_ade"](prediction, target)
        source_h3 += namespace["compute_min_ade_at_horizon"](prediction, target, horizon_steps=30)
        source_h64 += namespace["compute_min_ade_at_horizon"](prediction, target, horizon_steps=64)
        source_action += float(torch.nn.functional.mse_loss(prediction_actions, target_actions))
        samples.append({
            "prediction": prediction[0], "candidates": prediction,
            "ground_truth": target, "prediction_actions": prediction_actions,
            "ground_truth_actions": target_actions,
        })

    seconds = [0.1 * (index + 1) for index in range(64)]
    source = namespace["_summarize_metrics"](
        source_l2, 5, source_minade, source_h3, 5, source_h64, 5,
        source_action, seconds,
    )
    translated = summarize_native_samples(samples, interval=0.1)["overall"]
    for name in ("l2_1s", "l2_2s", "l2_3s", "l2_all", "l2_avg123",
                 "minade", "minade_3s", "minade_6p4s", "action_mse"):
        assert translated[name] == source[name]


def _planning_source(*, speed=2.0, source_speed=2.0, source_history=None, speed_present=True):
    human = "Historical Trajectory: [(-1.000, 0.000), (0.000, 0.000)]\nPredict the future."
    native = {"source_type": "prepared_jsonl", "system": "system",
              "conversations": [{"from": "human", "value": human}]}
    source = {
        "waypoints": [[99.0, 99.0]] * 6,
        "waypoints_unicycle": [[0.0, 0.0]] * 6,
        "speed_mps": source_speed, "bucket": "turn/right",
        "decode_context": {
            "speed_mps_present": speed_present,
            "speed_mps": speed if speed_present else None,
            "native_input": native,
        },
    }
    if source_history is not None:
        source["conversations"] = [{"from": "human", "value": source_history}]
    return source


def _provider(source, *, sample_id="one", expected=None):
    return DatasetGroundTruthProvider([{
        "meta": {"sample_id": sample_id},
        "targets": {"planning": {
            "trajectory": np.zeros((6, 2), dtype=np.float32),
            "interval_seconds": 0.5, "representation": "absolute",
            "coordinate_system": "x_forward_y_left_heading_ccw", "source": source,
        }},
    }], expected_sample_ids=expected)


def _eval_config(action_path: Path, *, dataset="pd"):
    return {
        "DATA": {"NAME": dataset, "SPLIT": "validation", "GROUND_TRUTH_SOURCE": "dataset"},
        "EVALUATION": {"TASKS": [{"NAME": "planning", "PROTOCOLS": [{
            "NAME": "rsvla", "VERSION": "1", "ACTION_SPACE_CONFIG": str(action_path),
        }]}]},
    }


def _prediction(sample_id="one", *, speed=2.0, fingerprint=None):
    trajectory = np.stack([np.arange(1, 7) * speed * 0.5, np.zeros(6)], axis=-1)
    planning = {
        "trajectory": trajectory, "representation": "absolute",
        "coordinate_system": "x_forward_y_left_z_up", "interval_seconds": 0.5,
        "native_actions": np.zeros((6, 2)),
    }
    if fingerprint is not None:
        planning["native_action_normalization_sha256"] = fingerprint
    return {"sample_id": sample_id, "predictions": {"planning": planning}}


def test_native_protocol_scores_action_reconstructed_gt_not_raw_xy(tmp_path):
    from cwmdrivevla.models.rsvla.action_space import action_space_fingerprint
    action_path = _action_config(tmp_path / "action.json")
    action = json.loads(action_path.read_text())["action_space_cfg"]
    suite = build_evaluator(_eval_config(action_path), ground_truth=_provider(_planning_source()))
    metrics = suite.evaluate([_prediction(fingerprint=action_space_fingerprint(action))])
    prefix = "planning/rsvla@1/"
    assert metrics[prefix + "l2_all"] == pytest.approx(0.0, abs=1e-7)
    assert metrics[prefix + "action_mse"] == 0.0
    assert metrics[prefix + "candidate_count_mean"] == 1.0
    assert metrics[prefix + "bucket_7475726e2f7269676874__count"] == 1.0
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("speed,present", [(0.0, True), (2.0, True), (None, False)])
def test_batch_collected_ground_truth_keeps_strict_decode_scalars(tmp_path, speed, present):
    """Public online scoring must accept NumPy scalars produced by canonical collation."""
    from cwmdrivevla.datasets.collate import canonical_collate
    from cwmdrivevla.engine.batch import unbatch_canonical
    from cwmdrivevla.models.rsvla.action_space import action_space_fingerprint

    action_path = _action_config(tmp_path / "action.json")
    source = _planning_source(speed=speed, source_speed=speed, speed_present=present)
    offline = _provider(source)
    sample = {"meta": {"sample_id": "one"}, "sensors": {}, "ego": {},
              "navigation": {}, "features": {},
              "targets": {"planning": offline.get("one", "planning")}}
    samples = unbatch_canonical(canonical_collate([sample]))
    flag = samples[0]["targets"]["planning"]["source"]["decode_context"]["speed_mps_present"]
    assert isinstance(flag, np.bool_)
    fingerprint = action_space_fingerprint(json.loads(action_path.read_text())["action_space_cfg"])
    prediction = _prediction(speed=2.0 if speed is None else speed, fingerprint=fingerprint)
    expected = build_evaluator(_eval_config(action_path), ground_truth=offline).evaluate([prediction])
    actual = build_evaluator(_eval_config(action_path),
        ground_truth=DatasetGroundTruthProvider(samples)).evaluate([prediction])
    assert actual == expected


@pytest.mark.parametrize("flag", [0, 1, "true", np.int64(1)])
def test_decode_presence_does_not_accept_nonboolean_flags(tmp_path, flag):
    source = _planning_source()
    source["decode_context"]["speed_mps_present"] = flag
    suite = build_evaluator(_eval_config(_action_config(tmp_path / "action.json")),
                            ground_truth=_provider(source))
    with pytest.raises(ValueError, match="presence must be explicit"):
        suite.evaluate([_prediction()])


@pytest.mark.parametrize("source, message", [
    (_planning_source(speed=2.0, source_speed=3.0), "speed"),
    (_planning_source(source_history="Historical Trajectory: [(-9.000, 0.000), (0.000, 0.000)]"), "history"),
])
def test_native_gt_rejects_source_decode_context_mismatches(tmp_path, source, message):
    suite = build_evaluator(
        _eval_config(_action_config(tmp_path / "action.json")), ground_truth=_provider(source)
    )
    with pytest.raises(ValueError, match=message):
        suite.evaluate([_prediction()])


def test_native_action_hash_must_match_action_only_identity(tmp_path):
    action_path = _action_config(tmp_path / "action.json")
    suite = build_evaluator(_eval_config(action_path), ground_truth=_provider(_planning_source()))
    with pytest.raises(ValueError, match="normalization"):
        suite.evaluate([_prediction(fingerprint="wrong")])


def test_native_gt_without_source_speed_uses_history_fallback(tmp_path):
    from cwmdrivevla.models.rsvla.action_space import action_space_fingerprint
    action_path = _action_config(tmp_path / "action.json")
    action = json.loads(action_path.read_text())["action_space_cfg"]
    # Reader preserves that the source key existed even when its value was null;
    # source inference still falls back because it uses speed only when non-null.
    source = _planning_source(speed=None, source_speed=None, speed_present=True)
    suite = build_evaluator(_eval_config(action_path), ground_truth=_provider(source))
    metrics = suite.evaluate([_prediction(fingerprint=action_space_fingerprint(action))])
    # Native ridge regularization makes the history-derived speed slightly below 2 m/s.
    assert metrics["planning/rsvla@1/l2_all"] < 0.01


@pytest.mark.parametrize("speed_mps", [3.25, None])
def test_native_gt_curved_accelerating_decode_matches_bound_action_space(
    tmp_path, speed_mps,
):
    import torch
    from cwmdrivevla.models.rsvla.action_space import (
        action_space_fingerprint,
    )
    from cwmdrivevla.models.rsvla.decoding import history_to_tensors

    action_path = _action_config(tmp_path / "action.json")
    action_config = json.loads(action_path.read_text())["action_space_cfg"]
    actions = np.asarray([
        [0.20, -0.10], [0.05, 0.25], [-0.15, 0.30],
        [0.40, -0.20], [-0.25, 0.15], [0.10, -0.05],
    ], dtype=np.float32)
    source = _planning_source(
        speed=speed_mps, source_speed=speed_mps, speed_present=True,
    )
    source["waypoints_unicycle"] = actions.tolist()
    human = source["decode_context"]["native_input"]["conversations"][0]["value"]
    history_xyz, history_rot = history_to_tensors(human)
    explicit_speed = (
        None if speed_mps is None else torch.tensor([speed_mps], dtype=torch.float32)
    )
    source_root = os.environ.get("RSVLA_SOURCE_ROOT")
    if not source_root:
        pytest.skip("Optional source decoder oracle requires RSVLA_SOURCE_ROOT")
    archive_python_root = str(Path(source_root) / "alpamayo_utils")
    sys.path.insert(0, archive_python_root)
    try:
        reference_module = importlib.import_module(
            "alpamayo_r1.action_space.unicycle_accel_curvature"
        )
    finally:
        sys.path.remove(archive_python_root)
    kwargs = {key: value for key, value in action_config.items() if key != "_target_"}
    reference = reference_module.UnicycleAccelCurvatureActionSpace(**kwargs)
    t0_states = None if explicit_speed is None else {"v": explicit_speed}
    expected_xyz, _ = reference.action_to_traj(
        torch.from_numpy(actions).unsqueeze(0),
        history_xyz,
        history_rot,
        t0_states=t0_states,
    )
    expected = expected_xyz[0, :, :2].numpy()
    prediction = _prediction(fingerprint=action_space_fingerprint(action_config))
    prediction["predictions"]["planning"]["trajectory"] = expected
    prediction["predictions"]["planning"]["native_actions"] = actions
    suite = build_evaluator(
        _eval_config(action_path), ground_truth=_provider(source)
    )

    metrics = suite.evaluate([prediction])

    assert metrics["planning/rsvla@1/l2_all"] == 0.0
    assert metrics["planning/rsvla@1/action_mse"] == 0.0


def test_native_scoring_binding_imports_no_transformers_or_query_model(tmp_path):
    action_path = _action_config(tmp_path / "action.json")
    code = r"""
import json
import sys
from pathlib import Path

assert "transformers" not in sys.modules
from cwmdrivevla.models.rsvla.action_space import build_action_space
config = json.loads(Path(sys.argv[1]).read_text())["action_space_cfg"]
space = build_action_space(config)
assert space.get_action_space_dims() == (6, 2)
assert not any(name == "transformers" or name.startswith("transformers.") for name in sys.modules)
for forbidden in (
    "cwmdrivevla.models.rsvla.rsvla",
    "cwmdrivevla.models.rsvla.model",
    "cwmdrivevla.models.rsvla.native.model_query",
    "cwmdrivevla.models.rsvla.native.flex",
):
    assert forbidden not in sys.modules, forbidden
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(action_path)],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_present_native_actions_with_wrong_horizon_are_rejected():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    sample = _sample(
        np.ones(6), actions=(np.zeros((5, 2)), np.zeros((6, 2)))
    )
    with pytest.raises(ValueError, match="equal shape"):
        summarize_native_samples([sample], interval=0.5)


def test_suite_rejects_duplicate_predictions_and_missing_split_ids(tmp_path):
    action_path = _action_config(tmp_path / "action.json")
    suite = build_evaluator(
        _eval_config(action_path), ground_truth=_provider(_planning_source(), expected=["one", "two"])
    )
    with pytest.raises(ValueError, match="duplicate sample_id"):
        suite.evaluate([_prediction(), _prediction()])
    with pytest.raises(ValueError, match="coverage mismatch"):
        suite.evaluate([_prediction()])


def test_pd_and_thoru_protocols_are_registered(tmp_path):
    action_path = _action_config(tmp_path / "action.json")
    provider = _provider(_planning_source())
    for dataset in ("pd", "thoru"):
        suite = build_evaluator(_eval_config(action_path, dataset=dataset), ground_truth=provider)
        assert suite.specs == (EvaluationKey(dataset, "planning", "rsvla", "1"),)


def test_public_recipes_parse_and_require_explicit_missing_assets():
    paths = [ROOT / "cfgs" / "rsvla" / name for name in (
        "pd_train.yaml", "pd_eval.yaml", "thoru_train.yaml", "thoru_eval.yaml",
    )]
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["MODEL"]["NAME"].lower() == "rsvla"
        assert config["MODEL"]["ASSET_ROOT"] == "assets/rsvla"
        assert config["MODEL"]["CONFIG"]["AUXILIARY"]["gradient_checkpointing"] is False
        assert config["TRAINER"]["GRADIENT_ACCUMULATION_STEPS"] == 1
        assert config["TRAINER"]["AVERAGE_TOKENS_ACROSS_DEVICES"] is False
        assert config["DATALOADER"]["NUM_WORKERS"] == 0
        if path.name.endswith("_train.yaml"):
            from cwmdrivevla.utils.randomness import training_sampler_seed
            assert config["RUN"]["SEED"] == 42
            assert "SAMPLER_SEED" not in config["DATALOADER"]
            assert training_sampler_seed(config) == 42
            changed = deepcopy(config)
            changed["RUN"]["SEED"] = 19
            assert training_sampler_seed(changed) == 19
        if path.name.endswith("_eval.yaml"):
            assert config["DATALOADER"]["SHUFFLE"] is False
            assert config["DATALOADER"]["DROP_LAST"] is False
    from cwmdrivevla.models.rsvla.configuration import compile_config
    with pytest.raises(ValueError, match="ASSET_ROOT.*does not exist"):
        compile_config(yaml.safe_load(paths[0].read_text(encoding="utf-8")))


def test_rsvla_scoring_extra_declares_native_action_dependencies():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        from pip._vendor import tomli as tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = project["project"]["optional-dependencies"]["rsvla"]
    assert dependencies == ["torch>=2", "einops==0.8.2", "scipy>=1.11"]
    ci_dependencies = {
        line.strip()
        for line in (ROOT / "requirements-ci.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "einops==0.8.2" in ci_dependencies
    assert "scipy==1.15.3" in ci_dependencies


def test_public_protocol_configs_select_dataset_ground_truth():
    from cwmdrivevla.evaluation.cli import _requires_dataset_ground_truth, _resolve_data_paths
    paths = []
    for dataset in ("pd", "thoru"):
        path = ROOT / "cfgs" / "evaluation" / dataset / "planning_rsvla_v1.yaml"
        paths.append(path)
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["DATA"] == {
            "NAME": dataset, "SPLIT": "validation", "GROUND_TRUTH_SOURCE": "dataset",
        }
        assert config["EVALUATION"]["TASKS"][0]["PROTOCOLS"][0]["NAME"] == "rsvla"
        _resolve_data_paths(config, path.parent)
        action_path = config["EVALUATION"]["TASKS"][0]["PROTOCOLS"][0]["ACTION_SPACE_CONFIG"]
        assert Path(action_path).is_absolute()
        assert Path(action_path).resolve() == (ROOT / "assets/rsvla/action_space.json").resolve()
    assert _requires_dataset_ground_truth(paths)
