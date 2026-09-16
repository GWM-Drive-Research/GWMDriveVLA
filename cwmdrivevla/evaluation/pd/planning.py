"""RSVLA PD/Thoru native open-loop planning protocol."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import EvaluationKey, ProtocolEvaluator
from ..metrics import as_numpy


_METRICS = (
    "l2_1s", "l2_2s", "l2_3s", "l2_all", "l2_avg123",
    "minade", "minade_3s", "minade_6p4s", "action_mse",
)


def _case_get(mapping: Mapping[str, Any], name: str, default: Any = None) -> Any:
    for key, value in mapping.items():
        if str(key).upper() == name.upper():
            return value
    return default


def _trajectory(value: Any, *, owner: str) -> np.ndarray:
    result = as_numpy(value, dtype=np.float32)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise ValueError(f"{owner} must have nonempty shape [T, 2]")
    if not np.isfinite(result).all():
        raise ValueError(f"{owner} must contain only finite values")
    return result


def _candidates(value: Any, *, owner: str) -> np.ndarray:
    result = as_numpy(value, dtype=np.float32)
    if result.ndim != 3 or result.shape[0] < 1 or result.shape[1] < 1 or result.shape[2] != 2:
        raise ValueError(f"{owner} must have nonempty shape [K, T, 2]")
    if not np.isfinite(result).all():
        raise ValueError(f"{owner} must contain only finite values")
    return result


def _actions(value: Any, *, owner: str) -> np.ndarray:
    result = as_numpy(value, dtype=np.float32)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise ValueError(f"{owner} must have nonempty shape [T, 2]")
    if not np.isfinite(result).all():
        raise ValueError(f"{owner} must contain only finite values")
    return result


def compute_l2_per_step(prediction: Any, ground_truth: Any) -> np.ndarray:
    """Native per-step Euclidean distance."""
    prediction = _trajectory(prediction, owner="prediction")
    ground_truth = _trajectory(ground_truth, owner="ground truth")
    if prediction.shape != ground_truth.shape:
        raise ValueError("prediction and ground truth trajectories must have equal shape")
    return np.linalg.norm(prediction - ground_truth, axis=-1)


def compute_min_ade(candidate_trajectories: Any, ground_truth: Any) -> float:
    """Native minimum of candidate time-mean Euclidean distances."""
    candidates = _candidates(candidate_trajectories, owner="candidate trajectories")
    ground_truth = _trajectory(ground_truth, owner="ground truth")
    if candidates.shape[1:] != ground_truth.shape:
        raise ValueError("candidate and ground truth trajectories must have equal dense shape")
    return float(np.linalg.norm(candidates - ground_truth[None], axis=-1).mean(axis=-1).min())


def compute_min_ade_at_horizon(
    candidate_trajectories: Any, ground_truth: Any, *, horizon_steps: int
) -> float | None:
    candidates = _candidates(candidate_trajectories, owner="candidate trajectories")
    ground_truth = _trajectory(ground_truth, owner="ground truth")
    if type(horizon_steps) is not int or horizon_steps < 1:
        raise ValueError("horizon_steps must be a positive integer")
    if candidates.shape[1] < horizon_steps or ground_truth.shape[0] < horizon_steps:
        return None
    return compute_min_ade(candidates[:, :horizon_steps], ground_truth[:horizon_steps])


def _plan_seconds(value: Any, *, interval: float, steps: int) -> tuple[float, ...]:
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "all", "dense"}):
        return tuple(interval * (index + 1) for index in range(steps))
    if isinstance(value, str):
        import re
        value = [part for part in re.split(r"[,\s]+", value.strip()) if part]
    if isinstance(value, (bytes, Mapping)) or not isinstance(value, Sequence):
        raise ValueError("PLAN_SECONDS must be dense/all or a sequence of positive seconds")
    result = sorted({float(item) for item in value})
    if not result or any(not math.isfinite(item) or item <= 1e-9 for item in result):
        raise ValueError("PLAN_SECONDS must contain finite positive seconds")
    if any(int(round(item / interval)) < 1 for item in result):
        raise ValueError("PLAN_SECONDS must select a positive native waypoint")
    return tuple(result)


def _sample_metrics(sample: Mapping[str, Any], *, interval: float, plan_seconds: tuple[float, ...]):
    prediction = _trajectory(sample.get("prediction"), owner="prediction")
    ground_truth = _trajectory(sample.get("ground_truth"), owner="ground truth")
    raw_candidates = sample.get("candidates")
    candidates = prediction[None] if raw_candidates is None else _candidates(
        raw_candidates, owner="candidate trajectories"
    )
    if candidates.shape[1:] != prediction.shape:
        raise ValueError("candidate trajectories must use the top-1 trajectory horizon")
    if not np.allclose(candidates[0], prediction, rtol=0.0, atol=1e-7):
        raise ValueError("candidate trajectory 0 must equal the top-1 prediction")

    metrics: dict[str, float] = {}
    for name, horizon in (("l2_1s", 1.0), ("l2_2s", 2.0), ("l2_3s", 3.0)):
        selected = [second for second in plan_seconds if second <= horizon + 1e-9]
        indices = [int(round(second / interval)) - 1 for second in selected]
        if indices and max(indices) < min(len(prediction), len(ground_truth)):
            metrics[name] = float(np.linalg.norm(prediction[indices] - ground_truth[indices], axis=-1).mean())
    indices = [int(round(second / interval)) - 1 for second in plan_seconds]
    if indices and max(indices) < min(len(prediction), len(ground_truth)):
        metrics["l2_all"] = float(np.linalg.norm(prediction[indices] - ground_truth[indices], axis=-1).mean())

    if candidates.shape[1:] == ground_truth.shape:
        metrics["minade"] = compute_min_ade(candidates, ground_truth)
    for name, seconds in (("minade_3s", 3.0), ("minade_6p4s", 6.4)):
        steps = int(round(seconds / interval))
        value = compute_min_ade_at_horizon(candidates, ground_truth, horizon_steps=steps)
        if value is not None:
            metrics[name] = value

    prediction_actions = sample.get("prediction_actions")
    ground_truth_actions = sample.get("ground_truth_actions")
    if (prediction_actions is None) != (ground_truth_actions is None):
        raise ValueError("prediction and ground-truth normalized actions must be supplied together")
    if prediction_actions is not None:
        prediction_actions = _actions(prediction_actions, owner="prediction normalized actions")
        ground_truth_actions = _actions(ground_truth_actions, owner="ground-truth normalized actions")
        if prediction_actions.shape != ground_truth_actions.shape:
            raise ValueError("prediction and ground-truth normalized actions must have equal shape")
        metrics["action_mse"] = float(np.square(prediction_actions - ground_truth_actions).mean())
    return metrics, int(candidates.shape[0])


def _summarize(samples: Sequence[Mapping[str, Any]], *, interval: float, plan_seconds: tuple[float, ...]):
    values: dict[str, list[float]] = defaultdict(list)
    candidate_counts: list[int] = []
    for sample in samples:
        sample_values, candidate_count = _sample_metrics(
            sample, interval=interval, plan_seconds=plan_seconds
        )
        candidate_counts.append(candidate_count)
        for name, value in sample_values.items():
            values[name].append(value)
    result: dict[str, float] = {
        "count": float(len(samples)),
        "candidate_count_min": float(min(candidate_counts)),
        "candidate_count_max": float(max(candidate_counts)),
        "candidate_count_mean": float(np.mean(candidate_counts)),
    }
    for name in _METRICS:
        result[f"{name}_count"] = float(len(values[name]))
        if values[name]:
            result[name] = float(np.mean(values[name]))
    available = [result[name] for name in ("l2_1s", "l2_2s", "l2_3s") if name in result]
    result["l2_avg123_count"] = float(min(
        (result[f"{name}_count"] for name in ("l2_1s", "l2_2s", "l2_3s") if name in result),
        default=0.0,
    ))
    if available:
        result["l2_avg123"] = float(np.mean(available))
    return result


def summarize_native_samples(
    samples: Sequence[Mapping[str, Any]], *, interval: float,
    plan_seconds: Sequence[float] | str | None = None,
) -> dict[str, Any]:
    """Pure source-reduction helper retaining structured per-bucket summaries."""
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be finite and positive")
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)) or not samples:
        raise ValueError("native planning summary requires at least one sample")
    max_steps = max(len(_trajectory(sample.get("ground_truth"), owner="ground truth")) for sample in samples)
    selected = _plan_seconds(plan_seconds, interval=float(interval), steps=max_steps)
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        bucket = str(sample.get("bucket", "") or "_unknown")
        buckets[bucket].append(sample)
    return {
        "overall": _summarize(samples, interval=float(interval), plan_seconds=selected),
        "buckets": {
            key: _summarize(bucket_samples, interval=float(interval), plan_seconds=selected)
            for key, bucket_samples in buckets.items()
        },
        "plan_seconds": selected,
    }


def _human_text(native_input: Mapping[str, Any]) -> str:
    source_type = native_input.get("source_type")
    if source_type == "prepared_jsonl":
        turns = native_input.get("conversations")
        if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
            raise ValueError("native decode history requires prepared conversations")
        for turn in turns:
            if isinstance(turn, Mapping) and str(turn.get("from", turn.get("role", ""))).lower() in {"human", "user"}:
                return str(turn.get("value", turn.get("content", "")))
        raise ValueError("native decode history requires a human conversation")
    if source_type == "anchor_jsonl":
        from cwmdrivevla.models.rsvla.rendering import render_input
        _system, human = render_input(native_input)
        return human
    raise ValueError("native decode context source_type must be prepared_jsonl or anchor_jsonl")


def _source_human_text(source: Mapping[str, Any]) -> str | None:
    turns = source.get("conversations")
    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
        return None
    for turn in turns:
        if isinstance(turn, Mapping) and str(turn.get("from", turn.get("role", ""))).lower() in {"human", "user"}:
            return str(turn.get("value", turn.get("content", "")))
    return None


def _bucket_prefix(bucket: str) -> str:
    return f"bucket_{bucket.encode('utf-8').hex()}__"


def _third_order_dtd(length: int, *, dtype, device, scale: float):
    """Native third-difference penalty without importing the neural runtime."""
    import torch
    rows = max(length - 3, 0)
    difference = torch.zeros((rows, length), dtype=dtype, device=device)
    if rows:
        index = torch.arange(rows, device=device)
        difference[index, index] = -1.0
        difference[index, index + 1] = 3.0
        difference[index, index + 2] = -3.0
        difference[index, index + 3] = 1.0
    return scale * difference.transpose(0, 1).matmul(difference)


def _history_speed(history_xyz, history_rot, action_config: Mapping[str, Any]):
    """Source estimate_t0_states velocity solve, specialized to one sample."""
    import torch
    xy = history_xyz[0, :, :2]
    if len(xy) < 2:
        raise ValueError("native action decode needs two history poses when speed is absent")
    delta = xy[1:] - xy[:-1]
    yaw = torch.atan2(history_rot[0, :, 1, 0], history_rot[0, :, 0, 0])
    if len(yaw) > 1:
        change = torch.remainder(yaw[1:] - yaw[:-1] + math.pi, 2 * math.pi) - math.pi
        yaw = torch.cat([yaw[:1], yaw[:1] + torch.cumsum(change, dim=0)])
    count = len(delta)
    matrix = torch.zeros((2 * count, count + 1), dtype=xy.dtype, device=xy.device)
    columns = torch.arange(count, device=xy.device)
    matrix[2 * columns, columns] = torch.cos(yaw[:-1])
    matrix[2 * columns, columns + 1] = torch.cos(yaw[1:])
    matrix[2 * columns + 1, columns] = torch.sin(yaw[:-1])
    matrix[2 * columns + 1, columns + 1] = torch.sin(yaw[1:])
    rhs_data = (2.0 / float(action_config["dt"]) * delta).reshape(-1)
    lhs = matrix.transpose(0, 1).matmul(matrix)
    lhs += _third_order_dtd(
        count + 1, dtype=xy.dtype, device=xy.device,
        scale=float(action_config["v_lambda"]) / float(action_config["dt"]) ** 6,
    )
    lhs += float(action_config["v_ridge"]) * torch.eye(
        count + 1, dtype=xy.dtype, device=xy.device
    )
    velocity = torch.cholesky_solve(
        matrix.transpose(0, 1).matmul(rhs_data).unsqueeze(-1),
        torch.linalg.cholesky(lhs),
    ).squeeze(-1)
    return velocity[-1]


def _decode_actions(actions, history_xyz, history_rot, action_config, *, speed_mps=None):
    """Exact native action_to_traj integration, free of Qwen/einops imports."""
    import torch
    action = torch.as_tensor(actions, dtype=torch.float32)
    acceleration = action[:, 0] * float(action_config["accel_std"]) + float(action_config["accel_mean"])
    curvature = action[:, 1] * float(action_config["curvature_std"]) + float(action_config["curvature_mean"])
    velocity0 = (
        torch.tensor(float(speed_mps), dtype=action.dtype)
        if speed_mps is not None
        else _history_speed(history_xyz, history_rot, action_config)
    )
    interval = float(action_config["dt"])
    velocity = torch.cat([
        velocity0.reshape(1),
        velocity0.reshape(1) + torch.cumsum(acceleration * interval, dim=0),
    ])
    theta = torch.cat([
        torch.zeros(1, dtype=action.dtype),
        torch.cumsum(
            curvature * velocity[:-1] * interval
            + curvature * acceleration * (0.5 * interval**2), dim=0,
        ),
    ])
    x = torch.cumsum(
        velocity[:-1] * torch.cos(theta[:-1]) * (0.5 * interval)
        + velocity[1:] * torch.cos(theta[1:]) * (0.5 * interval), dim=0,
    )
    y = torch.cumsum(
        velocity[:-1] * torch.sin(theta[:-1]) * (0.5 * interval)
        + velocity[1:] * torch.sin(theta[1:]) * (0.5 * interval), dim=0,
    )
    return torch.stack([x, y], dim=-1).numpy()


class RSVLAPlanningEvaluator(ProtocolEvaluator):
    """Native FF scoring with dataset-owned action-decoded ground truth."""

    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            raise ValueError("RSVLA planning requires dataset ground truth")
        action_source = _case_get(self.protocol_config, "ACTION_SPACE_CONFIG")
        if not isinstance(action_source, (str, Path)) or not str(action_source):
            raise ValueError("RSVLA planning requires PROTOCOL.ACTION_SPACE_CONFIG")
        action_path = Path(action_source).expanduser()
        if not action_path.is_file():
            raise ValueError(f"RSVLA ACTION_SPACE_CONFIG does not exist: {action_path}")
        document = json.loads(action_path.read_text(encoding="utf-8"))
        if not isinstance(document, Mapping) or not isinstance(document.get("action_space_cfg"), Mapping):
            raise ValueError("RSVLA ACTION_SPACE_CONFIG requires an action_space_cfg mapping")
        from cwmdrivevla.models.rsvla.action_space import action_space_fingerprint, validate_action_space_config
        self.action_config = document["action_space_cfg"]
        self.action_fingerprint = action_space_fingerprint(self.action_config)
        constants = validate_action_space_config(self.action_config)
        self.interval = float(constants["dt"])
        self.n_waypoints = int(constants["n_waypoints"])
        self.plan_seconds = _plan_seconds(
            _case_get(self.protocol_config, "PLAN_SECONDS"),
            interval=self.interval, steps=self.n_waypoints,
        )

    def _ground_truth(self, sample_id: str):
        target = self.ground_truth.get(sample_id, "planning")
        if not isinstance(target, Mapping):
            raise ValueError(f"sample {sample_id!r} planning ground truth must be a mapping")
        if target.get("representation") != "absolute":
            raise ValueError(f"sample {sample_id!r} ground truth requires absolute representation")
        if float(target.get("interval_seconds", -1)) != self.interval:
            raise ValueError(f"sample {sample_id!r} ground-truth interval does not match action space")
        source = target.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(f"sample {sample_id!r} ground truth lacks lossless native source")
        actions = _actions(source.get("waypoints_unicycle"), owner=f"sample {sample_id!r} ground-truth actions")
        if actions.shape != (self.n_waypoints, 2):
            raise ValueError(f"sample {sample_id!r} ground-truth action horizon mismatch")
        decode = source.get("decode_context")
        if not isinstance(decode, Mapping) or not isinstance(decode.get("native_input"), Mapping):
            raise ValueError(f"sample {sample_id!r} ground truth lacks decode_context")
        present = decode.get("speed_mps_present")
        if not isinstance(present, bool):
            raise ValueError(f"sample {sample_id!r} decode speed presence must be explicit")
        speed = decode.get("speed_mps")
        use_speed = speed is not None
        if use_speed:
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(float(speed)):
                raise ValueError(f"sample {sample_id!r} decode speed must be finite")
            if source.get("speed_mps") is None or not math.isclose(float(source["speed_mps"]), float(speed), abs_tol=1e-9):
                raise ValueError(f"sample {sample_id!r} source speed mismatches decode context")
        elif source.get("speed_mps") is not None:
            raise ValueError(f"sample {sample_id!r} source speed presence mismatches decode context")

        human = _human_text(decode["native_input"])
        source_human = _source_human_text(source)
        from cwmdrivevla.models.rsvla.rendering import parse_history_pairs
        if source_human is not None:
            source_history = np.asarray(parse_history_pairs(source_human))
            decode_history = np.asarray(parse_history_pairs(human))
            if source_history.shape != decode_history.shape or not np.allclose(
                source_history, decode_history, rtol=0.0, atol=1e-7,
            ):
                raise ValueError(f"sample {sample_id!r} source history mismatches decode context")
        from cwmdrivevla.models.rsvla.decoding import history_to_tensors
        history_xyz, history_rot = history_to_tensors(human)
        xy = _decode_actions(
            actions, history_xyz, history_rot, self.action_config,
            speed_mps=float(speed) if use_speed else None,
        )
        return xy, actions, str(source.get("bucket", "") or "_unknown")

    def _prediction(self, payload: Mapping[str, Any], sample_id: str):
        if not isinstance(payload, Mapping):
            raise ValueError(f"sample {sample_id!r} planning prediction must be a mapping")
        if payload.get("representation") != "absolute":
            raise ValueError(f"sample {sample_id!r} prediction requires absolute representation")
        if payload.get("coordinate_system") not in {
            "x_forward_y_left_z_up", "x_forward_y_left_heading_ccw",
        }:
            raise ValueError(f"sample {sample_id!r} prediction requires canonical x-forward/y-left XY")
        if float(payload.get("interval_seconds", -1)) != self.interval:
            raise ValueError(f"sample {sample_id!r} prediction interval does not match action space")
        prediction = _trajectory(payload.get("trajectory"), owner=f"sample {sample_id!r} prediction")
        first = payload.get("candidate_trajectories")
        second = payload.get("candidates")
        if first is not None and second is not None:
            raise ValueError(f"sample {sample_id!r} supplies duplicate candidate fields")
        candidates = first if first is not None else second
        actions = payload.get("native_actions")
        if actions is not None:
            fingerprint = payload.get("native_action_normalization_sha256")
            if fingerprint != self.action_fingerprint:
                raise ValueError(f"sample {sample_id!r} native action normalization mismatch")
            actions = _actions(actions, owner=f"sample {sample_id!r} normalized actions")
        return prediction, candidates, actions

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        samples = []
        for record in records:
            sample_id = str(record["sample_id"])
            ground_truth, ground_truth_actions, bucket = self._ground_truth(sample_id)
            prediction, candidates, prediction_actions = self._prediction(
                record["predictions"]["planning"], sample_id
            )
            sample = {"prediction": prediction, "ground_truth": ground_truth, "bucket": bucket}
            if candidates is not None:
                sample["candidates"] = candidates
            if prediction_actions is not None:
                sample["prediction_actions"] = prediction_actions
                sample["ground_truth_actions"] = ground_truth_actions
            samples.append(sample)
        summary = summarize_native_samples(
            samples, interval=self.interval, plan_seconds=self.plan_seconds
        )
        result = dict(summary["overall"])
        for bucket, metrics in summary["buckets"].items():
            prefix = _bucket_prefix(bucket)
            result.update({prefix + name: value for name, value in metrics.items()})
        return result


__all__ = [
    "RSVLAPlanningEvaluator", "compute_l2_per_step", "compute_min_ade",
    "compute_min_ade_at_horizon", "summarize_native_samples",
]
