from __future__ import annotations

import json
import ast
import os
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


def test_unavailable_horizons_are_counted_and_never_clamped_or_padded():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    result = summarize_native_samples(
        [_sample(np.ones(20))], interval=0.1, plan_seconds=[1.0, 2.0, 3.0]
    )["overall"]
    assert result["l2_2s"] == 1.0
    assert result["l2_2s_count"] == 1.0
    assert result["l2_3s_count"] == 0.0
    assert "l2_3s" not in result
    assert result["minade_3s_count"] == 0.0
    assert "minade_3s" not in result
    assert result["minade_6p4s_count"] == 0.0


def test_sub_interval_plan_seconds_are_rejected_instead_of_indexing_from_end():
    from cwmdrivevla.evaluation.pd.planning import summarize_native_samples
    with pytest.raises(ValueError, match="native waypoint"):
        summarize_native_samples([_sample([1, 2])], interval=0.5, plan_seconds=[0.1])


def test_metric_primitives_match_independent_random_numpy_oracle():
    from cwmdrivevla.evaluation.pd.planning import (
        compute_l2_per_step, compute_min_ade, compute_min_ade_at_horizon,
    )
    rng = np.random.default_rng(123)
    for _ in range(20):
        prediction = rng.normal(size=(3, 64, 2)).astype(np.float32)
        target = rng.normal(size=(64, 2)).astype(np.float32)
        distances = np.linalg.norm(prediction - target[None], axis=-1)
        np.testing.assert_allclose(compute_l2_per_step(prediction[0], target), distances[0])
        assert compute_min_ade(prediction, target) == pytest.approx(distances.mean(axis=1).min())
        assert compute_min_ade_at_horizon(prediction, target, horizon_steps=30) == pytest.approx(
            distances[:, :30].mean(axis=1).min()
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
        np.testing.assert_allclose(
            compute_l2_per_step(prediction[0], target),
            namespace["compute_l2_per_step"](prediction[0], target).numpy(),
        )
        assert compute_min_ade(prediction, target) == pytest.approx(
            namespace["compute_min_ade"](prediction, target)
        )
        assert compute_min_ade_at_horizon(prediction, target, horizon_steps=30) == pytest.approx(
            namespace["compute_min_ade_at_horizon"](prediction, target, horizon_steps=30)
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
        assert translated[name] == pytest.approx(source[name], rel=1e-6, abs=1e-7)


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
        if path.name.endswith("_eval.yaml"):
            assert config["DATALOADER"]["SHUFFLE"] is False
            assert config["DATALOADER"]["DROP_LAST"] is False
    from cwmdrivevla.models.rsvla.configuration import compile_config
    with pytest.raises(ValueError, match="ASSET_ROOT.*does not exist"):
        compile_config(yaml.safe_load(paths[0].read_text(encoding="utf-8")))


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
