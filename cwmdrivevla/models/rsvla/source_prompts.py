from __future__ import annotations
from typing import Optional, Sequence
import numpy as np

def build_system_prompt(future_dt: float, future_horizon_s: float) -> str:
    """Return the (codec-aware) system prompt prefix."""
    return (
        "You are a driving assistant that generates safe and accurate actions. "
        "Coordinates: X-axis is parallel to the direction you're facing, and Y-axis is perpendicular. "
        "X positive is forward, Y positive is to the left. You're at point (0,0). Units: meters. "
        f"Based on the provided particulars, please output the plan for the next {future_horizon_s:.1f} seconds "
        f"(time step={future_dt:.2f}s)."
    )

def build_format_note(codec) -> str:
    """Return the strict trajectory-token output format note (codec-aware)."""
    K = codec.cfg.tokens_per_future_traj or int(
        codec.action_space_dims[0]
    ) * int(codec.action_space_dims[-1])
    n_wp = int(codec.action_space_dims[0])
    per_wp_dim = int(codec.action_space_dims[-1])
    return (
        "Output format:\n"
        "- Output ONLY the future trajectory tokens wrapped by markers:\n"
        "  <|traj_future_start|> TOKEN_1 TOKEN_2 ... TOKEN_K <|traj_future_end|>\n"
        f"- K must be exactly {K} tokens, separated by single spaces.\n"
        "- Output must be a SINGLE LINE.\n"
        "- Use EXACTLY one space between tokens; no leading/trailing spaces; no tabs.\n"
        "- Do NOT insert any newlines inside or outside the markers.\n"
        f"- Tokens are flattened in waypoint-major order: {n_wp} waypoints \u00d7 {per_wp_dim} dims per waypoint.\n"
        "- For this tokenizer (UnicycleAccelCurvature), each waypoint has 2 tokens: accel then curvature(kappa).\n"
        f"- Each token must be exactly '{codec.cfg.token_prefix}N{codec.cfg.token_suffix}' "
        f"(example: '{codec.cfg.token_prefix}12{codec.cfg.token_suffix}'),\n"
        f"  where N is an integer in [0, {codec.cfg.num_bins - 1}].\n"
        "- Do NOT output any extra words, punctuation, or explanations outside the markers.\n"
    )


def format_history_points(hist_ego_xy: np.ndarray) -> str:
    """Format ego-centric history points as ``[(x,y), ...]`` string."""
    parts = []
    for x, y in hist_ego_xy:
        parts.append(f"({x:.2f},{y:.2f})")
    return "[" + ", ".join(parts) + "]"


def format_ego_state_sentence(
    speed_mps: float,
    accel_mps2: float,
    angle_rad: float,
    angle_label: str = "steering wheel angle",
) -> str:
    """Render the ``Current ego state: ...`` sentence.

    Reports vehicle speed, longitudinal acceleration (finite-differenced from
    neighbouring sidecar frames), and a steering/heading angle.

    ``angle_label`` controls the wording of the third scalar so the same
    renderer can emit either the steering-wheel angle (default, from the
    sidecar ``steering_angle`` field) or the ego heading angle (from the
    sidecar ``ego_theta`` field). The numeric formatting is identical either
    way, so switching only changes the label text and which scalar is passed.
    """
    import math

    return (
        "Current ego state: "
        f"speed is {speed_mps:.2f} m/s, "
        f"longitudinal acceleration is {accel_mps2:.2f} m/s^2, "
        f"and {angle_label} is {angle_rad:.3f} rad "
        f"({math.degrees(angle_rad):.2f} degrees)."
    )


def render_user_message(
    *,
    view_order: Sequence[str],
    history_len: int,
    image_dt_seconds: float,
    history_xy_ego: np.ndarray,
    history_xy_dt_seconds: float,
    navigation_sentence: Optional[str],
    future_horizon_s: float,
    fmt_note: str,
    ego_state_sentence: Optional[str] = None,
) -> str:
    """Render the per-anchor user message.

    Parameters mirror the historical ``generate_trajtoken_jsonl.py`` layout
    but split the two distinct ``dt`` values that used to share one variable:

    * ``image_dt_seconds`` -- gap between adjacent timesteps in the displayed
      image sequence (configurable; old script used 0.1s here).
    * ``history_xy_dt_seconds`` -- gap between adjacent points in the
      displayed history-XY string (controlled by how dense we sample sidecar
      frames for the text; defaults to native 0.1s).

    ``ego_state_sentence`` (optional) is the ``Current ego state: ...`` line.
    When provided it is rendered in the same slot the legacy
    ``remove_history_add_ego_state_jsonl.py`` used (just before the navigation
    line). Pass ``None`` to omit it (e.g. when a training-time drop fires).

    When ``image_dt_seconds == history_xy_dt_seconds`` the rendered output
    matches the old script byte-for-byte.
    """
    view_order_str = ", ".join(view_order)
    seq_lines = []
    for t_idx in range(history_len):
        rel = t_idx - (history_len - 1)
        parts = [f"'{cam}': <image>" for cam in view_order]
        seq_lines.append(f"t{rel:+d}: {', '.join(parts)}")
    seq_block = "\n".join(seq_lines)

    # When no history points are supplied (e.g. traj_text_history_len=0) omit
    # the whole "Historical Trajectory" line instead of rendering an empty "[]".
    if len(history_xy_ego) > 0:
        history_payload = format_history_points(history_xy_ego)
        hist_seconds = len(history_xy_ego) * float(history_xy_dt_seconds)
        history_line = (
            f"Historical Trajectory (last {hist_seconds:.1f} seconds, "
            f"timestep={history_xy_dt_seconds:.2f}s): {history_payload}\n"
        )
    else:
        history_line = ""
    ego_state_line = f"{ego_state_sentence}\n" if ego_state_sentence else ""
    navigation_line = f"{navigation_sentence}\n" if navigation_sentence else ""

    return (
        f"Here are sequential multi-view images from the car (ordered from oldest to newest). "
        f"Time interval between adjacent timesteps is dt={image_dt_seconds:.2f}s. "
        f"For each timestep, views are listed in the same order as view_order=[{view_order_str}]\n"
        "Note: the model will internally compress all images into a fixed number of scene tokens for reasoning.\n"
        f"{seq_block}\n"
        "Here's some information you'll need:\n"
        "Coordinates: X is forward(+), Y is left(+), units: meters.\n"
        f"{history_line}"
        f"{ego_state_line}"
        f"{navigation_line}"
        "Traffic Rules: Avoid collision with other objects.\n"
        "- Always drive on drivable regions.\n"
        "- Avoid driving on occupied regions.\n"
        f"Based on the provided particulars, please output the plan for the next {future_horizon_s:.1f} seconds.\n"
        "\n" + fmt_note
    )


# ---------------------------------------------------------------------------
def build_system_prompt_queryhead_slim(
    future_dt: float,
    future_horizon_s: float,
) -> str:
    """System prompt without the codec trajectory-token format note."""
    return build_system_prompt(
        future_dt=float(future_dt),
        future_horizon_s=float(future_horizon_s),
    ).rstrip() + "\n"


def _build_scene_intro(
    view_order: Sequence[str],
    image_dt_seconds: float,
    history_len: int,
) -> str:
    """Single ``<image>`` block + short scene description."""
    n_steps = max(1, int(history_len))
    rels = [f"t{i - (n_steps - 1):+d}" for i in range(n_steps)]
    steps_str = ", ".join(rels)
    dt_str = f"{float(image_dt_seconds):.2f}"

    if view_order:
        cams = ", ".join(view_order)
        view_part = f"{len(view_order)} camera views per timestep (order: {cams})"
    else:
        view_part = "multi-view cameras per timestep"

    return (
        "<image>\n"
        "Multi-view driving scene compressed into a fixed number of scene "
        f"tokens. Input: {view_part}; "
        f"{n_steps} timesteps oldest-to-newest ({steps_str}); "
        f"dt={dt_str}s.\n"
    )


def render_user_message_queryhead_slim(
    *,
    view_order: Sequence[str],
    history_len: int,
    image_dt_seconds: float,
    history_xy_ego: np.ndarray,
    history_xy_dt_seconds: float,
    navigation_sentence: Optional[str],
    future_horizon_s: float,
    ego_state_sentence: Optional[str] = None,
) -> str:
    """Human message for query-head training (no traj-token format note)."""
    scene_intro = _build_scene_intro(view_order, image_dt_seconds, history_len)

    if len(history_xy_ego) > 0:
        history_payload = format_history_points(history_xy_ego)
        hist_seconds = len(history_xy_ego) * float(history_xy_dt_seconds)
        history_line = (
            f"Historical Trajectory (last {hist_seconds:.1f} seconds, "
            f"timestep={history_xy_dt_seconds:.2f}s): {history_payload}\n"
        )
    else:
        history_line = ""

    ego_state_line = f"{ego_state_sentence}\n" if ego_state_sentence else ""
    navigation_line = f"{navigation_sentence}\n" if navigation_sentence else ""

    return (
        scene_intro
        + "Here's some information you'll need:\n"
        "Coordinates: X is forward(+), Y is left(+), units: meters.\n"
        f"{history_line}"
        f"{ego_state_line}"
        f"{navigation_line}"
        "Traffic Rules: Avoid collision with other objects.\n"
        "- Always drive on drivable regions.\n"
        "- Avoid driving on occupied regions.\n"
        f"Based on the provided particulars, please output the plan for the next {future_horizon_s:.1f} seconds.\n"
    )
