#!/usr/bin/env python3
"""Fixed-width (zero-padded) numeric formatting for prompt rendering.

Goal: make the four dynamic ego/navi scalars in the user prompt render to a
*constant* character (and therefore token) count so the overall prompt length
is deterministic for deployment (static-shape export / batch padding).

Qwen3's tokenizer splits digits one-by-one (``120.34`` -> ``1 2 0 . 3 4``), so
zero-padding the integer part to a fixed width, fixing the decimal count, and
unifying the sign / unit makes each field's token count constant.

This module is intentionally dependency-free (stdlib only) so both
``pd_data/tools/_clip_io.py`` (ego-state) and
``pd_data/tools/update_jsonl_navi_from_pklgz.py`` (navigation) can import it
without circular-import risk.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NumFmt:
    """One numeric field's fixed-width spec.

    ``int_digits``  number of integer digits (zero-padded on the left).
    ``dec``         number of fractional digits (0 = integer only).
    ``signed``      always emit a leading '+'/'-' (use for values that may be
                    negative, so the sign column has constant width).  When
                    False, negative inputs are clamped to 0.
    """

    int_digits: int
    dec: int
    signed: bool = False


def format_num(value, fmt: NumFmt, *, field_name: str = "") -> str:
    """Render ``value`` to a fixed-width zero-padded string per ``fmt``.

    Examples (``NumFmt`` shown inline):
      format_num(4.32,  NumFmt(3, 2, False)) -> "004.32"
      format_num(20.23, NumFmt(3, 2, False)) -> "020.23"
      format_num(-11.0, NumFmt(2, 2, True))  -> "-11.00"
      format_num(2.38,  NumFmt(2, 2, True))  -> "+02.38"
      format_num(762,   NumFmt(5, 0, False)) -> "00762"

    Overflow of the integer width is clamped to all-nines and warned (so the
    string length stays constant -- the deployment invariant takes priority
    over the (rare, out-of-distribution) exact value).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = 0.0
    if not math.isfinite(v):
        v = 0.0

    if not fmt.signed and v < 0.0:
        v = 0.0

    sign = ""
    mag = v
    if fmt.signed:
        sign = "-" if v < 0.0 else "+"
        mag = abs(v)

    # Round at the requested precision first, then split, so a rounding carry
    # (e.g. 99.999 -> 100.00) is detected by the overflow guard below.
    rounded = f"{mag:.{fmt.dec}f}"
    int_part, _, frac_part = rounded.partition(".")

    max_int = 10 ** fmt.int_digits - 1
    if int(int_part) > max_int:
        warnings.warn(
            f"fixed_width: {field_name or 'value'}={value!r} exceeds "
            f"{fmt.int_digits} integer digits; clamping to preserve token width",
            stacklevel=2,
        )
        int_part = str(max_int)
        frac_part = "9" * fmt.dec

    int_part = int_part.zfill(fmt.int_digits)
    if fmt.dec > 0:
        return f"{sign}{int_part}.{frac_part}"
    return f"{sign}{int_part}"


@dataclass(frozen=True)
class FixedWidthConfig:
    """Bundle of per-field specs, threaded from ``HistoryConfig`` into the
    prompt-rendering helpers.  ``enabled=False`` => byte-identical legacy output.

    Defaults were chosen from a thoru_v2 train scan (see
    ``thoru_data/tools/_stats_fixed_width.py``):
      speed_mps   in [-0.14, 20.23]  (negatives are noise -> clamped to 0)
      accel(fd)   in [-11.02, 2.38]  (can exceed +/-9.8 accel bounds)
      ego_theta   in [-1.57, 4.71]   rad  (NOT bounded to +/-pi)
      degrees     in [-89.97, 269.99]
      distance    in [0, 20101]      m
    Widths leave generous headroom above the observed extremes.
    """

    enabled: bool = False
    speed: NumFmt = field(default_factory=lambda: NumFmt(3, 2, False))
    accel: NumFmt = field(default_factory=lambda: NumFmt(2, 2, True))
    heading_rad: NumFmt = field(default_factory=lambda: NumFmt(1, 3, True))
    heading_deg: NumFmt = field(default_factory=lambda: NumFmt(3, 2, True))
    # distance_remain is rendered as integer meters (unit unified, no km switch)
    distance_int_digits: int = 5

    @property
    def distance(self) -> NumFmt:
        return NumFmt(self.distance_int_digits, 0, False)
