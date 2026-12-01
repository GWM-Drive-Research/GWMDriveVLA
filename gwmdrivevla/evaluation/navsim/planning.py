"""NAVSIM planning evaluation with the official PDMS scorer boundary."""

from __future__ import annotations

import math
import csv
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from numbers import Real
from pathlib import Path
from typing import Any

from ..contracts import EvaluationKey, ProtocolEvaluator

PDM_COMPONENT_FIELDS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)
PDM_FIELDS = (*PDM_COMPONENT_FIELDS, "score")


def _component(values: Mapping[str, Any], name: str) -> float:
    value = values.get(name)
    if not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"NAVSIM PDMS component {name!r} must be finite")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"NAVSIM PDMS component {name!r} must be in [0, 1]")
    return value


def navsim_pdm_score(values: Mapping[str, Any]) -> float:
    components = {name: _component(values, name) for name in PDM_COMPONENT_FIELDS}
    weighted = (
        5.0 * components["ego_progress"]
        + 5.0 * components["time_to_collision_within_bound"]
        + 2.0 * components["comfort"]
    ) / 12.0
    return (
        components["no_at_fault_collisions"]
        * components["drivable_area_compliance"]
        * weighted
    )


def _validated_results(values: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise ValueError("NAVSIM scorer result must be a mapping")
    result = {name: _component(values, name) for name in PDM_COMPONENT_FIELDS}
    expected = navsim_pdm_score(result)
    supplied = _component(values, "score")
    if not math.isclose(expected, supplied, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"NAVSIM score does not match official formula: supplied={supplied}, expected={expected}"
        )
    result["score"] = expected
    return result


def _trajectory(payload: Mapping[str, Any], sample_id: str) -> list[list[float]]:
    forbidden = set(PDM_FIELDS) & set(payload)
    if forbidden:
        raise ValueError(
            f"NAVSIM prediction for {sample_id!r} cannot supply score fields: {sorted(forbidden)}"
        )
    poses = payload.get("trajectory")
    if (
        not isinstance(poses, Sequence)
        or isinstance(poses, (str, bytes))
        or len(poses) not in {8, 10}
    ):
        raise ValueError(
            f"NAVSIM planning prediction {sample_id!r} requires exactly 8 or 10 poses"
        )
    result: list[list[float]] = []
    for index, pose in enumerate(poses):
        if not isinstance(pose, Sequence) or isinstance(pose, (str, bytes)) or len(pose) != 3:
            raise ValueError(f"NAVSIM pose {index} for {sample_id!r} requires x, y, heading")
        normalized = [float(value) for value in pose]
        if not all(math.isfinite(value) for value in normalized):
            raise ValueError(f"NAVSIM pose {index} for {sample_id!r} must be finite")
        result.append(normalized)
    if payload.get("interval_seconds") != 0.5:
        raise ValueError("NAVSIM planning prediction requires 0.5 second interval")
    if payload.get("coordinate_system") != "x_forward_y_left_z_up":
        raise ValueError("NAVSIM planning prediction requires x_forward_y_left_z_up")
    if payload.get("representation") != "absolute":
        raise ValueError("NAVSIM planning prediction requires absolute representation")
    return result


class OfficialNAVSIMScorer:
    """Lazy adapter around the installed NAVSIM/nuPlan devkit, never a model repo."""

    def __init__(self, metric_cache: str | Path) -> None:
        self.metric_cache = Path(metric_cache)
        self._runtime = None

    @staticmethod
    def _prefer_merged_metadata(loader: Any, metric_cache: Path) -> None:
        """Use the complete metadata table when a cache was built in shards.

        NAVSIM v1.1's loader selects the first CSV in ``metadata/``.  Sharded
        cache generation leaves multiple CSVs there, while the merged node-0
        table is the authoritative token index used by the official server
        scoring entrypoint.
        """
        merged = metric_cache / "metadata" / "metric_cache_metadata_node_0.csv"
        if not merged.is_file():
            return
        with merged.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return
        column = "cache_path" if "cache_path" in rows[0] else "file_name"
        if column not in rows[0]:
            raise ValueError(
                f"NAVSIM metric-cache metadata requires cache_path or file_name: {merged}"
            )
        paths = [row[column] for row in rows if row.get(column)]
        loader.metric_cache_paths = {
            Path(cache_path).parent.name: cache_path for cache_path in paths
        }

    def _load(self):
        try:
            import numpy as np
            from navsim.common.dataclasses import Trajectory
            from navsim.common.dataloader import MetricCacheLoader
            from navsim.evaluate.pdm_score import pdm_score
            from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
                PDMScorer,
                PDMScorerConfig,
            )
            from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
                PDMSimulator,
            )
            from nuplan.planning.simulation.trajectory.trajectory_sampling import (
                TrajectorySampling,
            )
        except ImportError as exc:
            raise RuntimeError(
                "NAVSIM PDMS requires installed NAVSIM and nuPlan devkits"
            ) from exc
        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        loader = MetricCacheLoader(self.metric_cache)
        self._prefer_merged_metadata(loader, self.metric_cache)
        self._runtime = (
            np,
            Trajectory,
            loader,
            pdm_score,
            PDMSimulator(sampling),
            PDMScorer(sampling, PDMScorerConfig()),
            sampling,
        )

    @staticmethod
    def _validate_observation_horizon(
        metric_cache: Any, sampling: Any, sample_id: str
    ) -> None:
        observation = getattr(metric_cache, "observation", None)
        time_indices = getattr(observation, "_global_to_local_idcs", None)
        if time_indices is None:
            raise ValueError(
                f"NAVSIM metric cache for {sample_id!r} does not expose its observation timeline"
            )
        required = int(sampling.num_poses) + 10
        available = len(time_indices)
        if available < required:
            raise ValueError(
                f"NAVSIM metric cache for {sample_id!r} contains {available} time indices; "
                f"official TTC scoring requires at least {required}. Regenerate the cache "
                "with NAVSIM v1.1 or use a compatible v1.1 metric cache."
            )

    def score(self, sample_id: str, trajectory: Sequence[Sequence[float]]) -> Mapping[str, float]:
        if self._runtime is None:
            self._load()
        np, trajectory_type, loader, score_fn, simulator, scorer, sampling = self._runtime
        metric_cache = loader.get_from_token(sample_id)
        self._validate_observation_horizon(metric_cache, sampling, sample_id)
        poses = np.asarray(trajectory, dtype=np.float32)
        model_sampling = type(sampling)(
            num_poses=len(poses),
            interval_length=0.5,
        )
        result = score_fn(
            metric_cache=metric_cache,
            model_trajectory=trajectory_type(poses, model_sampling),
            future_sampling=sampling,
            simulator=simulator,
            scorer=scorer,
        )
        return asdict(result)


class NAVSIMPlanningEvaluator(ProtocolEvaluator):
    def __init__(self, spec: EvaluationKey, **kwargs) -> None:
        super().__init__(spec, **kwargs)
        if self.ground_truth is None:
            assets = self.data_config.get("ASSETS", self.data_config.get("assets", {}))
            metric_cache = (
                assets.get("METRIC_CACHE", assets.get("metric_cache"))
                if isinstance(assets, Mapping)
                else None
            )
            if not metric_cache:
                raise ValueError("DATA.ASSETS.METRIC_CACHE is required for NAVSIM PDMS")
            self.ground_truth = OfficialNAVSIMScorer(metric_cache)
        if not callable(getattr(self.ground_truth, "score", None)):
            raise TypeError("NAVSIM PDMS scorer must provide score(sample_id, trajectory)")

    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        rows = []
        for record in records:
            sample_id = record["sample_id"]
            trajectory = _trajectory(record["predictions"]["planning"], sample_id)
            rows.append(_validated_results(self.ground_truth.score(sample_id, trajectory)))
        return {
            name: sum(row[name] for row in rows) / len(rows)
            for name in PDM_FIELDS
        }


__all__ = [
    "NAVSIMPlanningEvaluator",
    "OfficialNAVSIMScorer",
    "PDM_COMPONENT_FIELDS",
    "PDM_FIELDS",
    "navsim_pdm_score",
]
