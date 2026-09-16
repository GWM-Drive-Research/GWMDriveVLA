"""Per-section forward/backward timing for SeqMV training.

Sections:
  * vision_encoder
  * flex
  * llm_backbone
  * action_decoder_head

Forward timing uses CUDA-synchronized wall clock around each region. Backward
timing uses autograd boundary markers placed on section outputs; module-level
backward hooks are unreliable here because flex runs through ``apply()`` and
DeepSpeed / compiled paths may bypass ``Module.__call__`` hooks.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

import torch

SECTION_VISION_ENCODER = "vision_encoder"
SECTION_FLEX = "flex"
SECTION_LLM_BACKBONE = "llm_backbone"
SECTION_ACTION_DECODER_HEAD = "action_decoder_head"

SECTION_ORDER = (
    SECTION_VISION_ENCODER,
    SECTION_FLEX,
    SECTION_LLM_BACKBONE,
    SECTION_ACTION_DECODER_HEAD,
)

# Backward markers are crossed from loss -> inputs; each interval maps to one
# section in this order.
SECTION_BWD_ASSIGN_ORDER = (
    SECTION_ACTION_DECODER_HEAD,
    SECTION_LLM_BACKBONE,
    SECTION_FLEX,
    SECTION_VISION_ENCODER,
)


def section_timing_enabled_from_env() -> bool:
    v = os.environ.get("SEQMV_SECTION_TIMING")
    if v is not None and v != "":
        return v.strip().lower() not in ("0", "false", "no", "off")
    return os.environ.get("SEQMV_TIMING_LOG", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            pass


class _SectionTimingMarker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, recorder: "SeqMVSectionTimingRecorder", section: str):
        ctx.recorder = recorder
        ctx.section = section
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ctx.recorder._on_backward_marker(ctx.section)
        return grad_output, None, None


class SeqMVSectionTimingRecorder:
    """Accumulate wall-clock time per model section for one training micro-step."""

    def __init__(self) -> None:
        self.enabled = section_timing_enabled_from_env()
        # Extra CUDA memory snapshots inside ``forward_region``. Off by default
        # so training logs stay unchanged; inference benches can opt in.
        self.track_memory = False
        self._fwd: Dict[str, float] = {name: 0.0 for name in SECTION_ORDER}
        self._bwd: Dict[str, float] = {name: 0.0 for name in SECTION_ORDER}
        self._fwd_mem_alloc: Dict[str, int] = {name: 0 for name in SECTION_ORDER}
        self._fwd_mem_reserved: Dict[str, int] = {name: 0 for name in SECTION_ORDER}
        self._fwd_mem_delta: Dict[str, int] = {name: 0 for name in SECTION_ORDER}
        self._fwd_mem_peak: Dict[str, int] = {name: 0 for name in SECTION_ORDER}
        self._fwd_mem_peak_delta: Dict[str, int] = {name: 0 for name in SECTION_ORDER}
        self._bwd_started = False
        self._bwd_cursor_time: Optional[float] = None
        self._bwd_assign_idx = 0
        self._last: Optional[Tuple[Dict[str, float], Dict[str, float]]] = None

    def begin_iter(self) -> None:
        if not self.enabled:
            return
        for name in SECTION_ORDER:
            self._fwd[name] = 0.0
            self._bwd[name] = 0.0
            self._fwd_mem_alloc[name] = 0
            self._fwd_mem_reserved[name] = 0
            self._fwd_mem_delta[name] = 0
            self._fwd_mem_peak[name] = 0
            self._fwd_mem_peak_delta[name] = 0
        self._bwd_started = False
        self._bwd_cursor_time = None
        self._bwd_assign_idx = 0

    def consume_last_iter(self) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        if not self.enabled:
            return None
        return self._last

    def close_backward_interval(self) -> None:
        if not self.enabled or not self._bwd_started or self._bwd_cursor_time is None:
            return
        if self._bwd_assign_idx >= len(SECTION_BWD_ASSIGN_ORDER):
            return
        _cuda_sync()
        now = time.perf_counter()
        section = SECTION_BWD_ASSIGN_ORDER[self._bwd_assign_idx]
        self._bwd[section] += now - self._bwd_cursor_time
        self._bwd_cursor_time = now
        self._bwd_assign_idx += 1

    def finalize_iter(self) -> None:
        if not self.enabled:
            return
        self.close_backward_interval()
        self._last = (
            {name: self._fwd[name] for name in SECTION_ORDER},
            {name: self._bwd[name] for name in SECTION_ORDER},
        )

    @contextmanager
    def forward_region(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        _cuda_sync()
        mem_before = 0
        if self.track_memory and torch.cuda.is_available():
            mem_before = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            yield
        finally:
            _cuda_sync()
            self._fwd[name] += time.perf_counter() - start
            if self.track_memory and torch.cuda.is_available():
                alloc = int(torch.cuda.memory_allocated())
                peak_live = int(torch.cuda.max_memory_allocated())
                self._fwd_mem_alloc[name] = alloc
                self._fwd_mem_reserved[name] = int(torch.cuda.memory_reserved())
                self._fwd_mem_delta[name] = alloc - mem_before
                self._fwd_mem_peak[name] = peak_live
                self._fwd_mem_peak_delta[name] = max(0, peak_live - mem_before)

    def mark_after_section(
        self,
        value: Union[torch.Tensor, Sequence[torch.Tensor]],
        section: str,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...], list[torch.Tensor]]:
        if not self.enabled:
            return value
        if torch.is_tensor(value):
            if not value.requires_grad:
                return value
            return _SectionTimingMarker.apply(value, self, section)
        if isinstance(value, (list, tuple)):
            if not value:
                return value
            marked0 = self.mark_after_section(value[0], section)
            if isinstance(value, tuple):
                return (marked0, *value[1:])
            return [marked0, *value[1:]]
        return value

    def _on_backward_marker(self, _section: str) -> None:
        if not self.enabled:
            return
        _cuda_sync()
        now = time.perf_counter()
        if not self._bwd_started:
            self._bwd_started = True
            self._bwd_cursor_time = now
            return
        if self._bwd_assign_idx >= len(SECTION_BWD_ASSIGN_ORDER):
            return
        section = SECTION_BWD_ASSIGN_ORDER[self._bwd_assign_idx]
        if self._bwd_cursor_time is not None:
            self._bwd[section] += now - self._bwd_cursor_time
        self._bwd_cursor_time = now
        self._bwd_assign_idx += 1


def resolve_seqmv_section_timing_recorder(model: Any) -> Optional[SeqMVSectionTimingRecorder]:
    current = model
    for _ in range(6):
        if current is None:
            return None
        recorder = getattr(current, "section_timing", None)
        if isinstance(recorder, SeqMVSectionTimingRecorder):
            return recorder
        if hasattr(current, "seqmv_model"):
            current = current.seqmv_model
            continue
        if hasattr(current, "module"):
            current = current.module
            continue
        break
    return None


def format_section_timing_line(
    *,
    rank: str,
    micro_iter: int,
    global_step: int,
    forward: Dict[str, float],
    backward: Dict[str, float],
) -> str:
    parts = [
        "[IterSectionTiming]",
        f"rank={rank}",
        f"micro_iter={micro_iter}",
        f"global_step={global_step}",
    ]
    for name in SECTION_ORDER:
        parts.append(f"{name}_fwd={forward[name]:.4f}s")
    for name in SECTION_ORDER:
        parts.append(f"{name}_bwd={backward[name]:.4f}s")
    return " ".join(parts)
