from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Iterator, Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..section_timing import SeqMVSectionTimingRecorder


_LOGGED_FREEZE_VISION_NOGRAD = False


def _find_vision_tower_module(target: Any) -> Optional[torch.nn.Module]:
    """Best-effort lookup of the vision tower submodule on a Qwen-style model.

    Matches the search done by ``get_vision_encoder_module`` in
    ``seq_mv_model/qwen_backbone.py`` (kept in-sync but local to avoid an
    extra import dependency from this lower-level patching module).
    """
    if target is None:
        return None
    hosts: list[Any] = []
    inner = getattr(target, "model", None)
    if isinstance(inner, torch.nn.Module):
        hosts.append(inner)
    hosts.append(target)
    for host in hosts:
        for name in ("visual", "vision_model", "vision_tower", "image_tower"):
            mod = getattr(host, name, None)
            if isinstance(mod, torch.nn.Module):
                return mod
    return None


def _vision_tower_fully_frozen(target: Any) -> bool:
    """Return True iff the resolved vision tower has at least one parameter
    and none of them ``requires_grad``. Used to opt the vision tower forward
    into ``torch.no_grad`` automatically when the user set
    ``freeze_vision_tower: true``."""
    vt = _find_vision_tower_module(target)
    if vt is None:
        return False
    params = list(vt.parameters(recurse=True))
    if not params:
        return False
    return not any(p.requires_grad for p in params)


def _detach_embeds(value: Any) -> Any:
    """Detach a Tensor or a sequence of Tensors. Non-tensor / mixed sequences
    are returned unchanged (caller checked the shape upstream)."""
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, (list, tuple)):
        if not value:
            return value
        detached = [t.detach() if torch.is_tensor(t) else t for t in value]
        return tuple(detached) if isinstance(value, tuple) else detached
    return value


def _get_vision_shape_logger() -> logging.Logger:
    lg = logging.getLogger("vision_shape")
    if not lg.handlers and os.environ.get("VISION_SHAPE_LOG"):
        path = os.environ["VISION_SHAPE_LOG"]
        fh = logging.FileHandler(path, mode="a")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
        lg.addHandler(fh)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    return lg


logger = _get_vision_shape_logger()
_LOGGED_RAW_VISION = False


def _debug_vision_shapes_enabled() -> bool:
    v = os.environ.get("FLEXDRIVE_DEBUG_VISION_SHAPES", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _print_raw_vision_to_stderr(out: Any, grid: Any) -> None:
    """Console debug: raw HF vision tower output (before flex postprocess)."""
    parts = ["[vision_debug] vision_encoder_output (raw HF, before flex pipeline)"]
    if isinstance(out, (list, tuple)) and len(out) == 2:
        for idx, item in enumerate(out):
            label = "image_embeds" if idx == 0 else "deepstack_embeds"
            if torch.is_tensor(item):
                parts.append(f"  out[{idx}] ({label}): Tensor {tuple(item.shape)}, dtype={item.dtype}")
            elif isinstance(item, (list, tuple)):
                parts.append(f"  out[{idx}] ({label}): {type(item).__name__} len={len(item)}")
                for j, t in enumerate(item):
                    if torch.is_tensor(t):
                        parts.append(f"    [{j}]: Tensor {tuple(t.shape)}, dtype={t.dtype}")
            elif item is None:
                parts.append(f"  out[{idx}] ({label}): None")
            else:
                parts.append(f"  out[{idx}] ({label}): {type(item).__name__}")
    elif torch.is_tensor(out):
        parts.append(f"  out: Tensor {tuple(out.shape)}, dtype={out.dtype}")
    else:
        parts.append(f"  out: {type(out).__name__}")
    if torch.is_tensor(grid):
        parts.append(f"  image_grid_thw: Tensor {tuple(grid.shape)}")
        parts.append(f"  image_grid_thw values:\n{grid}")
    elif grid is not None:
        parts.append(f"  image_grid_thw: {type(grid).__name__}")
    print("\n".join(parts), file=sys.stderr)

ImageEmbeds = torch.Tensor | Sequence[torch.Tensor]
PostprocessReturn = ImageEmbeds | tuple[ImageEmbeds, Any]
PostprocessFn = Callable[..., PostprocessReturn]


@contextmanager
def patch_get_image_features(
    *,
    target: Any,
    postprocess: PostprocessFn,
    require_image_grid_thw: bool = True,
    section_recorder: Optional["SeqMVSectionTimingRecorder"] = None,
    freeze_vision: Optional[bool] = None,
) -> Iterator[None]:
    """
    Temporarily monkey-patch `target.get_image_features`.

    The patched function:
    - calls the original `get_image_features`
    - supports original return types:
        - Tensor
        - a (image_embeds, deepstack_image_embeds) pair as list/tuple (each element may be Tensor or a sequence of 2D tensors)
      and only postprocesses the first (image_embeds) output while preserving the second output.
    - requires `image_grid_thw` in kwargs when `require_image_grid_thw=True`
    - calls `postprocess(image_embeds=..., image_grid_thw=..., orig_out=..., orig_kwargs=...)`
      and uses its returned embeds as the new image embeds.
      Optionally, postprocess may return a `(new_embeds, new_deep_out)` pair to override the second output too.
    - writes back to `.last_hidden_state` if present (optional), otherwise returns Tensor/sequence directly

    Parameters
    ----------
    freeze_vision : Optional[bool]
        When the vision tower has all parameters frozen (the
        ``freeze_vision_tower: true`` training setting), there is no need to
        retain the autograd graph of the vision tower forward — flex /
        projector / LLM only need ``image_embeds`` as a leaf input. Running
        the vision tower under ``torch.no_grad()`` and detaching the embeds
        skips activation saving and avoids the (otherwise wasted) backward
        traversal through the vision tower, freeing significant memory and
        reducing the end-of-step backward tail.

        Three modes:
          * ``None`` (default): auto-detect — wrap in no_grad iff the resolved
            vision tower submodule on ``target`` exists and has no parameter
            with ``requires_grad=True``. Safe / behavior-preserving when the
            vision tower is trainable.
          * ``True``: always run vision tower under ``torch.no_grad`` +
            detach. Use only when you know the vision tower is frozen.
          * ``False``: never wrap (legacy behavior).

        Override via env ``SEQMV_FREEZE_VISION_NO_GRAD`` (``0`` / ``1``).
    """

    orig = getattr(target, "get_image_features", None)
    if not callable(orig):
        raise AttributeError("target.get_image_features is not callable; cannot patch.")

    env_override = os.environ.get("SEQMV_FREEZE_VISION_NO_GRAD", "").strip().lower()
    if env_override in ("1", "true", "yes", "on"):
        _freeze_vision_eff = True
    elif env_override in ("0", "false", "no", "off"):
        _freeze_vision_eff = False
    elif freeze_vision is None:
        _freeze_vision_eff = _vision_tower_fully_frozen(target)
    else:
        _freeze_vision_eff = bool(freeze_vision)

    def _is_tensor_seq(x: Any) -> bool:
        if not isinstance(x, (list, tuple)):
            return False
        return all(torch.is_tensor(t) and t.dim() == 2 for t in x)

    def _extract_embeds(x: Any) -> ImageEmbeds | None:
        """
        Extract the actual image token embeddings from supported return types.

        Supported:
        - Tensor (2D)
        - A (list/tuple) of 2D tensors: one per image (e.g. flattened B*T*N images)
        - ``BaseModelOutputWithPooling`` style container.  Both Qwen3-VL and
          Qwen3.5 store the post-merger, per-image-split features as a tuple
          of 2D tensors in ``pooler_output`` (set inside ``get_image_features``).
          That is what the flex pipeline downstream expects.
          ``last_hidden_state`` is the un-merged raw vision-tower output and
          must NOT be confused with this.
        """
        if _is_tensor_seq(x):
            return x
        # Prefer pooler_output: it's the canonical "per-image embeds" payload
        # for HF Qwen multimodal models and is what the flex pipeline expects.
        if hasattr(x, "pooler_output"):
            v = getattr(x, "pooler_output", None)
            if v is not None and (torch.is_tensor(v) or _is_tensor_seq(v)):
                return v
        if hasattr(x, "last_hidden_state"):
            v = getattr(x, "last_hidden_state", None)
            return v if torch.is_tensor(v) else None
        return x if torch.is_tensor(x) else None

    def _replace_embeds(container: Any, new_embeds: ImageEmbeds) -> Any:
        """Replace embeds inside `container` preserving its outer type if possible."""
        # Prefer pooler_output (matches what _extract_embeds reads).
        if hasattr(container, "pooler_output") and getattr(container, "pooler_output", None) is not None:
            if torch.is_tensor(new_embeds):
                container.pooler_output = new_embeds  # type: ignore[attr-defined]
            elif _is_tensor_seq(new_embeds):
                container.pooler_output = tuple(new_embeds)  # type: ignore[attr-defined]
            else:
                raise TypeError("Container with pooler_output requires Tensor or sequence new_embeds.")
            return container
        if hasattr(container, "last_hidden_state"):
            if torch.is_tensor(new_embeds):
                container.last_hidden_state = new_embeds  # type: ignore[attr-defined]
            elif _is_tensor_seq(new_embeds):
                # Some flex pipelines return per-image splits even when the
                # source container only exposes last_hidden_state.  Pack into
                # a single tensor for compatibility.
                container.last_hidden_state = torch.cat(list(new_embeds), dim=0)  # type: ignore[attr-defined]
            else:
                raise TypeError("ModelOutput-style container requires Tensor or sequence new_embeds.")
            return container
        if torch.is_tensor(container):
            if not torch.is_tensor(new_embeds):
                raise TypeError("Tensor container requires Tensor new_embeds.")
            return new_embeds
        # Sequence container: expect sequence of 2D tensors.
        if isinstance(container, (list, tuple)):
            if not _is_tensor_seq(new_embeds):
                raise TypeError("Sequence container requires (list/tuple) of 2D tensors new_embeds.")
            return tuple(new_embeds) if isinstance(container, tuple) else list(new_embeds)
        raise TypeError("Unsupported container type for writing back image embeds.")

    def _patched_get_image_features(*args, **kwargs):
        global _LOGGED_RAW_VISION
        # image_grid_thw may be passed positionally (common) or via kwargs.
        grid = kwargs.get("image_grid_thw", None)
        if grid is None and len(args) >= 2:
            grid = args[1]
        if require_image_grid_thw and grid is None:
            raise ValueError("image_grid_thw is required for the patched get_image_features path.")

        pixel_values = args[0] if len(args) >= 1 else kwargs.get("pixel_values")
        if _debug_vision_shapes_enabled():
            if torch.is_tensor(pixel_values):
                print(
                    "[vision_debug] before_vision_encoder pixel_values: "
                    f"shape={tuple(pixel_values.shape)}, dtype={pixel_values.dtype}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[vision_debug] before_vision_encoder pixel_values: {type(pixel_values).__name__}",
                    file=sys.stderr,
                )

        global _LOGGED_FREEZE_VISION_NOGRAD
        if _freeze_vision_eff and not _LOGGED_FREEZE_VISION_NOGRAD:
            _LOGGED_FREEZE_VISION_NOGRAD = True
            try:
                rank = int(os.environ.get("RANK", "0"))
            except ValueError:
                rank = 0
            if rank == 0:
                print(
                    "[SeqMV] vision tower fully frozen: wrapping "
                    "get_image_features in torch.no_grad() and detaching "
                    "image_embeds before flex postprocess "
                    "(disable with SEQMV_FREEZE_VISION_NO_GRAD=0).",
                    file=sys.stderr,
                )

        no_grad_ctx = torch.no_grad() if _freeze_vision_eff else nullcontext()
        if section_recorder is not None and section_recorder.enabled:
            from ...section_timing import SECTION_FLEX, SECTION_VISION_ENCODER

            with section_recorder.forward_region(SECTION_VISION_ENCODER), no_grad_ctx:
                out = orig(*args, **kwargs)
        else:
            with no_grad_ctx:
                out = orig(*args, **kwargs)

        if not _LOGGED_RAW_VISION:
            _LOGGED_RAW_VISION = True
            _log_raw_vision_output(out, grid)
        if _debug_vision_shapes_enabled():
            _print_raw_vision_to_stderr(out, grid)

        # HF Qwen3-VL returns (image_embeds, deepstack_image_embeds).
        # But we also support Tensor / ModelOutput returns for robustness.
        if isinstance(out, (list, tuple)) and len(out) == 2:
            image_out, deep_out = out[0], out[1]
            image_embeds = _extract_embeds(image_out)
            if image_embeds is None:
                raise TypeError(
                    "get_image_features(...)[0] must be Tensor, (list/tuple) of 2D tensors, "
                    "or an object with .last_hidden_state Tensor."
                )
            if _freeze_vision_eff:
                # No-grad ctx above already produced non-grad tensors; calling
                # .detach() is idempotent and makes the intent obvious to
                # anyone reading the postprocess pipeline.
                image_embeds = _detach_embeds(image_embeds)
            if section_recorder is not None and section_recorder.enabled:
                from ...section_timing import SECTION_FLEX, SECTION_VISION_ENCODER

                image_embeds = section_recorder.mark_after_section(
                    image_embeds,
                    SECTION_VISION_ENCODER,
                )
                with section_recorder.forward_region(SECTION_FLEX):
                    pp = postprocess(
                        image_embeds=image_embeds,
                        image_grid_thw=grid,
                        orig_out=out,
                        orig_kwargs=kwargs,
                    )
            else:
                pp = postprocess(
                    image_embeds=image_embeds,
                    image_grid_thw=grid,
                    orig_out=out,
                    orig_kwargs=kwargs,
                )
            if isinstance(pp, (list, tuple)) and len(pp) == 2:
                new_embeds, new_deep_out = pp[0], pp[1]
                deep_out = new_deep_out
            else:
                new_embeds = pp

            if section_recorder is not None and section_recorder.enabled:
                from ...section_timing import SECTION_FLEX

                new_embeds = section_recorder.mark_after_section(new_embeds, SECTION_FLEX)

            # Keep output shape contract: if original was sequence, postprocess must return sequence.
            if isinstance(image_embeds, (list, tuple)) and not _is_tensor_seq(new_embeds):
                raise TypeError("postprocess(...) must return (list/tuple) of 2D tensors for sequence image_embeds.")
            if torch.is_tensor(image_embeds) and not torch.is_tensor(new_embeds):
                raise TypeError("postprocess(...) must return a Tensor for tensor image_embeds.")

            new_image_out = _replace_embeds(image_out, new_embeds)
            if isinstance(out, tuple):
                return (new_image_out, deep_out)
            out[0] = new_image_out
            out[1] = deep_out
            return out

        # Non-pair return: treat `out` itself as image output container.
        image_embeds = _extract_embeds(out)
        if image_embeds is None:
            return out
        if _freeze_vision_eff:
            image_embeds = _detach_embeds(image_embeds)
        if section_recorder is not None and section_recorder.enabled:
            from ...section_timing import SECTION_FLEX, SECTION_VISION_ENCODER

            image_embeds = section_recorder.mark_after_section(
                image_embeds,
                SECTION_VISION_ENCODER,
            )
            with section_recorder.forward_region(SECTION_FLEX):
                pp = postprocess(
                    image_embeds=image_embeds,
                    image_grid_thw=grid,
                    orig_out=out,
                    orig_kwargs=kwargs,
                )
        else:
            pp = postprocess(
                image_embeds=image_embeds,
                image_grid_thw=grid,
                orig_out=out,
                orig_kwargs=kwargs,
            )
        if isinstance(pp, (list, tuple)) and len(pp) == 2:
            new_embeds = pp[0]
        else:
            new_embeds = pp
        if section_recorder is not None and section_recorder.enabled:
            from ...section_timing import SECTION_FLEX

            new_embeds = section_recorder.mark_after_section(new_embeds, SECTION_FLEX)
        if isinstance(image_embeds, (list, tuple)) and not _is_tensor_seq(new_embeds):
            raise TypeError("postprocess(...) must return (list/tuple) of 2D tensors for sequence image_embeds.")
        if torch.is_tensor(image_embeds) and not torch.is_tensor(new_embeds):
            raise TypeError("postprocess(...) must return a Tensor for tensor image_embeds.")
        return _replace_embeds(out, new_embeds)

    target.get_image_features = _patched_get_image_features  # type: ignore[method-assign]
    try:
        yield None
    finally:
        target.get_image_features = orig  # type: ignore[method-assign]


def _log_raw_vision_output(out: Any, grid: Any) -> None:
    parts = ["[VisionShape] === Raw HF vision tower output ==="]
    if isinstance(out, (list, tuple)) and len(out) == 2:
        for idx, item in enumerate(out):
            label = "image_embeds" if idx == 0 else "deepstack_embeds"
            if torch.is_tensor(item):
                parts.append(f"  out[{idx}] ({label}): Tensor {tuple(item.shape)}, dtype={item.dtype}")
            elif isinstance(item, (list, tuple)):
                parts.append(f"  out[{idx}] ({label}): {type(item).__name__} len={len(item)}")
                for j, t in enumerate(item[:5]):
                    if torch.is_tensor(t):
                        parts.append(f"    [{j}]: Tensor {tuple(t.shape)}, dtype={t.dtype}")
                if len(item) > 5:
                    parts.append(f"    ... ({len(item) - 5} more)")
            elif item is None:
                parts.append(f"  out[{idx}] ({label}): None")
            else:
                parts.append(f"  out[{idx}] ({label}): {type(item).__name__}")
    elif torch.is_tensor(out):
        parts.append(f"  out: Tensor {tuple(out.shape)}, dtype={out.dtype}")
    else:
        parts.append(f"  out: {type(out).__name__}")
    if torch.is_tensor(grid):
        parts.append(f"  image_grid_thw: {tuple(grid.shape)}, values=\n{grid}")
    elif grid is not None:
        parts.append(f"  image_grid_thw: {type(grid).__name__}")
    logger.info("\n".join(parts))


@contextmanager
def patch_rope_index_ignore_vision_grids(*, target: Any) -> Iterator[None]:
    """
    Temporarily monkey-patch `target.get_rope_index` to ignore image/video grids.

    This forces the model to use the fallback (text-only) position id path, which is useful when
    you intentionally change the number of <|image_pad|> placeholders (e.g. scene-only token compression).
    """
    orig = getattr(target, "get_rope_index", None)
    if not callable(orig):
        raise AttributeError("target.get_rope_index is not callable; cannot patch.")

    def _patched_get_rope_index(*args, **kwargs):
        # Signature: (input_ids, image_grid_thw, video_grid_thw, attention_mask=...)
        if "image_grid_thw" in kwargs:
            kwargs["image_grid_thw"] = None
        if "video_grid_thw" in kwargs:
            kwargs["video_grid_thw"] = None
        if len(args) >= 2 or len(args) >= 3:
            a = list(args)
            if len(a) >= 2:
                a[1] = None
            if len(a) >= 3:
                a[2] = None
            args = tuple(a)
        return orig(*args, **kwargs)

    target.get_rope_index = _patched_get_rope_index  # type: ignore[method-assign]
    try:
        yield None
    finally:
        target.get_rope_index = orig  # type: ignore[method-assign]
