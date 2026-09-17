"""Asset-free input rendering and source-precision action decode context.

This module never reads targets or imports Qwen/Transformers. Evaluation can
reuse it for GT action decoding using the reader's saved decode_context.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import random
import re
from types import SimpleNamespace

import numpy as np

from .fixed_width import FixedWidthConfig, NumFmt
from .navigation import build_navigation_sentence_from_fields
from .source_prompts import (build_format_note, build_system_prompt, build_system_prompt_queryhead_slim,
                            format_ego_state_sentence, render_user_message,
                            render_user_message_queryhead_slim)


@dataclass(frozen=True)
class HistoryOptions:
    use_ego_state: bool = False
    ego_state_angle_source: str = "steering"
    ego_state_drop_prob: float = 0.
    ego_state_noise_prob: float = 0.
    ego_state_noise_speed_std: float = .5
    ego_state_noise_accel_std: float = .3
    ego_state_noise_heading_std: float = .05
    query_head_slim: bool = False
    fixed_width_numbers: bool = False
    fw_speed_int_digits: int = 3
    fw_speed_dec: int = 2
    fw_accel_int_digits: int = 2
    fw_accel_dec: int = 2
    fw_heading_rad_int_digits: int = 1
    fw_heading_rad_dec: int = 3
    fw_heading_deg_int_digits: int = 3
    fw_heading_deg_dec: int = 2
    fw_distance_int_digits: int = 5

    def __post_init__(self):
        if self.ego_state_angle_source not in {"steering", "heading"}:
            raise ValueError("ego_state_angle_source must be steering or heading")
        for key in ("ego_state_drop_prob", "ego_state_noise_prob"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        for key in ("ego_state_noise_speed_std", "ego_state_noise_accel_std", "ego_state_noise_heading_std"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")

    def fixed_width(self):
        return FixedWidthConfig(self.fixed_width_numbers,
            NumFmt(self.fw_speed_int_digits, self.fw_speed_dec, False),
            NumFmt(self.fw_accel_int_digits, self.fw_accel_dec, True),
            NumFmt(self.fw_heading_rad_int_digits, self.fw_heading_rad_dec, True),
            NumFmt(self.fw_heading_deg_int_digits, self.fw_heading_deg_dec, True),
            self.fw_distance_int_digits)


HISTORY_SELECTION = {"history_len": "history_frames", "history_dt_seconds": "history_interval_seconds",
    "native_dt_seconds": "native_interval_seconds", "horizon_n_future": "horizon_n_future",
    "traj_text_history_len": "text_history_frames", "traj_text_history_dt_seconds": "text_history_interval_seconds"}


def format_note_from_action_document(document):
    """Build the source codec note without tokenizer/model assets or target data."""
    tokenizer_cfg = document.get("traj_tokenizer_cfg", {})
    if tokenizer_cfg.get("num_bins") is None:
        return None
    codec = SimpleNamespace(cfg=SimpleNamespace(
        tokens_per_future_traj=document.get("tokens_per_future_traj"),
        token_prefix="<i", token_suffix=">", num_bins=tokenizer_cfg["num_bins"]),
        action_space_dims=(document["action_space_cfg"]["n_waypoints"], 2))
    return build_format_note(codec)


def render_input(context, history=None, *, format_note=None, training=False):
    """Render exact prepared or reader-selected anchor input, without resampling."""
    render = context.get("render_config",{})
    for key,value in (history or {}).items():
        key = key.lower()
        if key in HISTORY_SELECTION and value != render.get(HISTORY_SELECTION[key]):
            raise ValueError(f"CONFIG.HISTORY.{key} conflicts with reader render_config")
        if key == "view_order":
            values = value.split(",") if isinstance(value,str) else value
            if list(values) != context["camera_order"]:
                raise ValueError("CONFIG.HISTORY.view_order conflicts with reader cameras")
    if context.get("source_type") == "prepared_jsonl":
        turns = context.get("conversations", [])
        users = [turn.get("value", turn.get("content", "")) for turn in turns
                 if turn.get("from", turn.get("role")) in {"human", "user"}]
        if not users:
            raise ValueError("Prepared native input requires a human conversation")
        return str(context.get("system", "")), str(users[0])
    if context.get("source_type") != "anchor_jsonl":
        raise ValueError("native_input source_type must be prepared_jsonl or anchor_jsonl")
    if (history or {}).get("enable") is False:
        raise ValueError("Anchor native_input requires CONFIG.HISTORY.enable")
    raw = {str(k).lower(): v for k, v in render.get("prompt", {}).items()}
    for key, value in (history or {}).items():
        key = key.lower()
        if key in HISTORY_SELECTION:
            if value != render[HISTORY_SELECTION[key]]:
                raise ValueError(f"CONFIG.HISTORY.{key} conflicts with reader render_config")
        elif key == "view_order":
            values = value.split(",") if isinstance(value, str) else value
            if list(values) != context["camera_order"]:
                raise ValueError("CONFIG.HISTORY.view_order conflicts with reader cameras")
        elif key != "enable":
            if key in raw and raw[key] != value:
                raise ValueError(f"CONFIG.HISTORY.{key} conflicts with reader prompt")
            raw[key] = value
    options = HistoryOptions(**raw)
    state_sentence = None
    dropped = options.use_ego_state and training and options.ego_state_drop_prob > 0 and random.random() < options.ego_state_drop_prob
    if options.use_ego_state and not dropped:
        state = context["ego_state"]
        speed = float(state["speed_mps"])
        accel = float(state["acceleration_mps2"])
        heading = options.ego_state_angle_source == "heading"
        angle = float(state["ego_theta" if heading else "steering_angle"])
        if training and options.ego_state_noise_prob > 0 and random.random() < options.ego_state_noise_prob:
            speed = max(0., speed + random.gauss(0., options.ego_state_noise_speed_std))
            accel += random.gauss(0., options.ego_state_noise_accel_std)
            angle += random.gauss(0., options.ego_state_noise_heading_std)
        # Source applies fixed width to navigation only, not these ego scalars.
        state_sentence = format_ego_state_sentence(speed, accel, angle,
            angle_label="heading angle" if heading else "steering wheel angle")
    horizon = render["horizon_n_future"] * render["native_interval_seconds"]
    kwargs = dict(view_order=context["camera_order"], history_len=render["history_frames"],
        image_dt_seconds=render["history_interval_seconds"],
        history_xy_ego=np.asarray(context["text_history_xy"], dtype=np.float64).reshape(-1,2),
        history_xy_dt_seconds=render["text_history_interval_seconds"],
        navigation_sentence=build_navigation_sentence_from_fields(context.get("navi_info", {}), options.fixed_width()),
        future_horizon_s=horizon, ego_state_sentence=state_sentence)
    if options.query_head_slim:
        return (build_system_prompt_queryhead_slim(render["native_interval_seconds"], horizon),
                render_user_message_queryhead_slim(**kwargs))
    if format_note is None:
        raise ValueError("Legacy anchor rendering requires an explicit codec format_note")
    return (build_system_prompt(render["native_interval_seconds"], horizon).rstrip() + "\n\n" + format_note,
            render_user_message(**kwargs, fmt_note=format_note))


def parse_history_pairs(human_text):
    pos = human_text.find("Historical Trajectory")
    sub = human_text[pos:pos+1200] if pos >= 0 else human_text
    pairs = [(float(x), float(y)) for x, y in re.findall(r"\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)", sub)]
    if not pairs or abs(pairs[-1][0]) + abs(pairs[-1][1]) > 1e-3:
        pairs.append((0., 0.))
    return pairs


def training_prompt(system, human):
    """Archive qwen_3_vl template, not the processor's evolving Jinja template."""
    human = human.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    return (f"<|im_start|>system\n{system or 'You are a helpful assistant.'}<|im_end|>\n"
            f"<|im_start|>user\n{human}<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n")
