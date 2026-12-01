"""Require actual model use before accepting an AlpaSim smoke run."""

import math


def validate_counters(sessions: dict, *, schema_version: int = 1) -> None:
    if not sessions:
        raise ValueError("no driver sessions or genuine inference recorded")
    for name, counters in sessions.items():
        if schema_version not in {1, 2}:
            raise ValueError("unsupported policy counter schema")
        inference_key = "ltf_inference" if schema_version == 1 else "genuine_policy_inference"
        required = {inference_key, "inference_error", "straight_fallback"}
        if schema_version == 2:
            import re
            required.add("deadline_miss")
            if not re.fullmatch("[0-9a-f]{64}", str(counters.get("checkpoint_manifest_sha", ""))):
                raise ValueError("missing checkpoint identity")
        if not required.issubset(counters):
            raise ValueError(f"session {name}: missing acceptance counters")
        if any(type(counters[key]) is not int or counters[key] < 0 for key in required):
            raise ValueError(f"session {name}: invalid acceptance counters")
        if counters[inference_key] <= 0:
            raise ValueError(f"session {name}: no genuine model inference")
        if counters["inference_error"] != 0:
            raise ValueError(f"session {name}: model inference error")
        if counters["straight_fallback"] != 0:
            raise ValueError(f"session {name}: straight fallback used")
        if schema_version == 2 and counters["deadline_miss"] != 0:
            raise ValueError(f"session {name}: inference deadline missed")


def validate_summary(summary: dict) -> None:
    """Validate official schema v1; a driving failure is not a runtime failure.

    The official dev preset can aggregate failed runtime rollouts, so a summary
    file alone is not evidence that simulation completed.
    """
    if summary.get("schema_version") != 1 or summary.get("scene_score_enabled") is not True:
        raise ValueError("expected scored official AlpaSim summary schema v1")
    rollouts = summary.get("rollouts", [])
    if not isinstance(rollouts, list) or len(rollouts) != 1:
        raise ValueError("single-scene smoke must contain exactly one rollout")
    rollout = rollouts[0]
    metrics = rollout.get("metrics", {})
    if not metrics or metrics.get("error"):
        raise ValueError("official summary contains a runtime failure or missing rollout metrics")
    if rollout.get("status") not in {"pass", "fail"} or not isinstance(rollout.get("passed"), bool):
        raise ValueError("official rollout has not been scored")
    score = rollout.get("score")
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("official scene score must be finite and between zero and one")
    if not summary.get("metrics_results"):
        raise ValueError("missing official aggregate metrics")

    def check_finite(value):
        if isinstance(value, dict):
            for child in value.values():
                check_finite(child)
        elif isinstance(value, list):
            for child in value:
                check_finite(child)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("official summary contains nonfinite metrics")

    check_finite(summary)
