#!/usr/bin/env python3
"""
从 navi 字段构造英文导航句（逻辑与 ``update_jsonl_navi_from_pklgz.goal_category_to_navigation_phrase``、
``format_navigation_sentence_english`` 及 ``generate_trajtoken_jsonl.build_navigation_sentence_from_fields`` 一致）。

本文件自包含：不依赖项目内其它模块；字典数据拷贝自 ``pd_data/data/gd_navi_info.py``。
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# --- 自包含数据（与 gd_navi_info 中定义一致）---------------------------------

# 0: UNKNOWN, 1: FORWARD, 2: LEFT TURN, 3: RIGHT TURN 4: U_TURN
GOAL_CATEGORY_GD_DICT_V2: Dict[int, Any] = {
    0: 0,
    1: 0,
    2: 2,
    3: 3,
    4: [1, 2],
    5: [1, 3],
    6: 2,
    7: 3,
    8: [2, 4],
    9: 1,
    10: 0,
    11: 0,
    12: 0,
    13: 0,
    14: 0,
    15: 0,
    16: 0,
    17: 0,
    18: 0,
    19: [3, 4],
    20: 1,
    21: 2,
    22: 3,
    23: 1,
    24: 4,
    25: 2,
    26: 3,
    27: 1,
    28: 4,
    29: 0,
    30: 0,
    31: 0,
    32: 0,
    33: 0,
    34: 0,
    35: 0,
    36: 0,
    37: 0,
    38: 0,
    39: 0,
    40: 0,
    41: 0,
    42: 0,
    43: 0,
    44: 0,
    45: 0,
    46: 0,
    47: 0,
    48: 0,
    49: 0,
    50: 0,
    51: 0,
    52: 0,
    53: 0,
    54: 0,
    65: 2,
    66: 3,
}

GOAL_CATEGORY_NAV_DETAIL_EN: Dict[int, str] = {
    0: "the next maneuver is not fully specified yet—stay on the highlighted route",
    1: "follow the default route guidance for this segment",
    2: "turn left at the upcoming junction as the lane allows",
    3: "turn right at the upcoming junction as the lane allows",
    4: "keep going straight while trending slightly toward the left-front, following the highlighted path",
    5: "keep going straight while trending slightly toward the right-front, following the highlighted path",
    6: "move toward the left-rear—often a lane change or a fork behind-left of the vehicle",
    7: "move toward the right-rear—often a lane change or a fork behind-right of the vehicle",
    8: "make a U-turn to the left when the maneuver becomes available and it is safe",
    9: "continue straight on the current road, following the main route",
    10: "pass the next route waypoint—keep lane discipline and watch for the next cue",
    11: "enter the roundabout ahead—yield as needed and pick the correct exit early",
    12: "leave the roundabout, following signage for your destination",
    13: "approach a rest area / service area—watch for deceleration lanes and exit signs in good time",
    14: "approach a toll plaza—choose the correct lane early and reduce speed smoothly",
    15: "you are nearing the destination—prepare to slow down, stop, or find parking as appropriate",
    16: "enter the tunnel—switch on lights if needed and keep a safe, steady speed",
    17: "enter the ring road on the left branch as the guidance indicates",
    18: "leave the left ring road where the route tells you to exit",
    19: "make a U-turn using the right-side opportunity when permitted and safe",
    20: "continue with the special continuation segment—keep following the active guidance",
    21: "take the left entry into the ring as marked",
    22: "take the right entry into the ring as marked",
    23: "continue straight into the ring where the route continues",
    24: "complete a U-turn within the ring as the signs show",
    25: "from the left ring, take the left branch at the split",
    26: "from the left ring, take the right branch at the split",
    27: "stay on the continuation lane for the left ring",
    28: "perform the indicated U-turn maneuver on the left ring",
    29: "follow the pedestrian crosswalk guidance if you are in walk mode",
    30: "follow the overpass / elevated walkway routing if applicable",
    31: "follow the underpass routing if applicable",
    32: "navigate the plaza / open area segment as guided",
    33: "approach or traverse the park segment as the route specifies",
    34: "use stairs as the guided pedestrian path indicates",
    35: "use the lift as the guided path indicates",
    36: "follow the cableway segment if applicable",
    37: "follow the sky-channel / aerial walkway segment if applicable",
    38: "follow the channel / connector segment as guided",
    39: "stay on the pedestrian walk route where indicated",
    40: "continue on the cruise / scenic route segment",
    41: "follow the sightseeing bus line segment if applicable",
    42: "follow the slideway segment if applicable",
    43: "follow the ladder / stepped segment if applicable",
    44: "traverse the slope segment carefully as guided",
    45: "cross or follow the bridge segment as marked",
    46: "approach the ferry boarding segment if applicable",
    47: "follow the subway / underground connector segment if applicable",
    48: "enter the building entrance segment as guided",
    49: "exit the building segment as guided",
    50: "use the elevator connection if that is the guided path",
    51: "use the stair connection if that is the guided path",
    52: "use the escalator connection if that is the guided path",
    53: "cross the low-traffic junction with extra care",
    54: "cross the minor junction with extra care",
    65: "merge left when the gap is safe—match traffic speed and check your blind spot",
    66: "merge right when the gap is safe—match traffic speed and check your blind spot",
}

# GOAL_CATEGORY_GD_DICT_V2 值语义: 0 UNKNOWN, 1 FORWARD, 2 LEFT, 3 RIGHT, 4 U_TURN；部分为复合 list
_GD_V2_PHRASE: Dict[Union[int, Tuple[int, ...]], str] = {
    0: "continue following the current route (maneuver not specified)",
    1: "continue straight ahead",
    2: "turn left",
    3: "turn right",
    4: "make a U-turn",
    (1, 2): "proceed straight toward the left-front",
    (1, 3): "proceed straight toward the right-front",
    (2, 4): "make a left U-turn",
    (3, 4): "make a right U-turn",
}

_NAV_DETAIL_ONLY_IDS: frozenset[int] = frozenset((6, 7, 65, 66))


def _normalize_v2_key(v: Any) -> Optional[Union[int, Tuple[int, ...]]]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and float(int(v)) == v:
        return int(v)
    if isinstance(v, (list, tuple)):
        xs: List[int] = []
        for x in v:
            if isinstance(x, bool):
                continue
            if isinstance(x, int):
                xs.append(x)
            elif isinstance(x, float) and float(int(x)) == x:
                xs.append(int(x))
        if not xs:
            return None
        if len(xs) == 1:
            return xs[0]
        return tuple(xs)
    return None


def _coarse_v2_maneuver_phrase(raw_id: int) -> str:
    """仅 ``GOAL_CATEGORY_GD_DICT_V2`` 映射得到的粗粒度机动英文。"""
    mapped = GOAL_CATEGORY_GD_DICT_V2.get(raw_id)
    if mapped is None:
        return "follow the upcoming navigation instruction"

    key = _normalize_v2_key(mapped)
    if key is None:
        return "follow the upcoming navigation instruction"

    phrase = _GD_V2_PHRASE.get(key)
    if phrase is not None:
        return phrase

    if isinstance(key, tuple):
        parts = [_GD_V2_PHRASE.get(k) for k in key if isinstance(k, int)]
        parts = [p for p in parts if p]
        if parts:
            return "; then ".join(parts)
    return "follow the upcoming navigation instruction"


def _combine_detail_and_v2(raw_id: int) -> str:
    """
    细分场景（``GOAL_CATEGORY_NAV_DETAIL_EN``）+ V2 粗粒度机动；避免重复措辞时只保留细分句。
    """
    detail = GOAL_CATEGORY_NAV_DETAIL_EN.get(raw_id)
    coarse = _coarse_v2_maneuver_phrase(raw_id)

    if not detail:
        return coarse

    if raw_id in _NAV_DETAIL_ONLY_IDS:
        return detail

    mapped = GOAL_CATEGORY_GD_DICT_V2.get(raw_id)
    key = _normalize_v2_key(mapped) if mapped is not None else None
    if key == 0 or key is None:
        return detail

    d_low, c_low = detail.lower(), coarse.lower()
    if c_low in d_low or d_low in c_low:
        return detail

    v2_words = set(c_low.replace(",", " ").split())
    d_words = set(d_low.replace(",", " ").split())
    overlap = v2_words & d_words
    if len(overlap) >= max(4, int(0.45 * max(len(v2_words), 1))):
        return detail

    return f"{detail.rstrip()}. You can also read that as: {coarse}."


def goal_category_to_navigation_phrase(goal_category: Any) -> str:
    """
    ``goal_category``（常为 ``[id]``）→ 细分导航语义 + V2 粗粒度机动（自然英文）。
    """
    raw_id: Optional[int] = None
    if isinstance(goal_category, (list, tuple)) and goal_category:
        g0 = goal_category[0]
        if isinstance(g0, (int, float)) and not isinstance(g0, bool):
            raw_id = int(g0)
    elif isinstance(goal_category, (int, float)) and not isinstance(goal_category, bool):
        raw_id = int(goal_category)

    if raw_id is None:
        return "follow the upcoming navigation instruction"

    return _combine_detail_and_v2(raw_id)


def format_navigation_sentence_english(distance_m: float, maneuver_phrase: str, fixed_width=None) -> str:
    """对应「当前导航信息：约多少米后…」的英文一句（maneuver_phrase 已是完整说明，不再套 you should）。"""
    if fixed_width is not None and getattr(fixed_width, "enabled", False):
        from .fixed_width import format_num
        dist_str = f"{format_num(distance_m, fixed_width.distance, field_name='distance_remain')} meters"
    elif distance_m >= 1000:
        dist_str = f"{distance_m / 1000.0:.2f} kilometers"
    else:
        dist_str = f"{distance_m:.0f} meters"
    mp = maneuver_phrase.strip()
    if mp:
        mp = mp[:1].lower() + mp[1:]
    if mp.endswith("."):
        return f"Current navigation: In approximately {dist_str}, {mp}"
    return f"Current navigation: In approximately {dist_str}, {mp}."


def build_navigation_sentence_from_fields(navi_fields: Dict[str, Any], fixed_width=None) -> Optional[str]:
    """按 update_jsonl_navi_from_pklgz.py 同逻辑构造英文导航句。"""
    dr = navi_fields.get("distance_remain")
    if not isinstance(dr, (int, float)):
        return None
    phrase = goal_category_to_navigation_phrase(navi_fields.get("goal_category"))
    return format_navigation_sentence_english(float(dr), phrase, fixed_width=fixed_width)
