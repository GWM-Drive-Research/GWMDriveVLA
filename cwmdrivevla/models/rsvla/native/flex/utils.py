from __future__ import annotations

from typing import Any, Dict, Mapping

import torch


# Default fallback only kicks in when every other lookup fails. Hard-coded to
# Qwen3-VL's <|image_pad|> id; **wrong** for Qwen3.5 (=248056) so callers
# should always pass enough context (processor / tokenizer / model) to avoid it.
_LEGACY_QWEN3_VL_IMAGE_PAD_ID = 151655


def infer_image_token_id(
    processor: Any | None = None,
    *,
    tokenizer: Any | None = None,
    model: Any | None = None,
    image_token_str: str | None = None,
) -> int:
    """Resolve the model's ``<|image_pad|>`` token id robustly.

    Resolution order (first hit wins):
      1. ``processor.image_token_id``
      2. ``processor.tokenizer.image_token_id`` / ``tokenizer.image_token_id``
      3. ``model.config.image_token_id`` (Qwen3.5's config sets this to 248056;
         Qwen3-VL sets it to 151655 -- so this works across both backbones)
      4. ``processor.image_token`` (or the supplied ``image_token_str``,
         default ``"<|image_pad|>"``) tokenized via the tokenizer.
      5. Last-resort fallback to the Qwen3-VL legacy id 151655.

    Returning the legacy fallback on Qwen3.5 was the root cause of the
    "FlexSceneOnly: input_ids contains NO image_token_id=151655 placeholders"
    failure when no signal could be gathered, so call sites should always
    pass a real processor/tokenizer/model.
    """
    procs: list[Any] = []
    toks: list[Any] = []
    models: list[Any] = []

    seen: set[int] = set()

    def _add(bucket: list[Any], v: Any) -> None:
        if v is None:
            return
        vid = id(v)
        if vid in seen:
            return
        seen.add(vid)
        bucket.append(v)

    _add(procs, processor)
    _add(toks, tokenizer)
    _add(models, model)
    for p in list(procs):
        _add(toks, getattr(p, "tokenizer", None))

    for obj in procs + toks:
        v = getattr(obj, "image_token_id", None)
        if v is not None:
            return int(v)

    for m in models:
        cfg = getattr(m, "config", None)
        if cfg is not None:
            v = getattr(cfg, "image_token_id", None)
            if v is not None:
                return int(v)

    token_str = image_token_str
    if token_str is None:
        for p in procs:
            s = getattr(p, "image_token", None)
            if s:
                token_str = str(s)
                break
    if token_str is None:
        token_str = "<|image_pad|>"
    for t in toks:
        try:
            tid = t.convert_tokens_to_ids(token_str)
        except Exception:
            tid = None
        if tid is None:
            continue
        unk = getattr(t, "unk_token_id", None)
        if unk is not None and tid == unk:
            continue
        return int(tid)

    return _LEGACY_QWEN3_VL_IMAGE_PAD_ID


def infer_image_token_id_from_tokenizer_module(
    tokenizer_module: Mapping[str, Any] | Dict[str, Any],
) -> int:
    """Convenience wrapper for ``llamafactory.model.load_tokenizer`` outputs.

    ``tokenizer_module`` is the dict returned by LF's ``load_tokenizer`` and
    typically contains ``{"tokenizer": ..., "processor": ...}``.
    """
    if not isinstance(tokenizer_module, Mapping):
        return infer_image_token_id(tokenizer_module)
    return infer_image_token_id(
        tokenizer_module.get("processor"),
        tokenizer=tokenizer_module.get("tokenizer"),
        model=tokenizer_module.get("model"),
    )


def normalize_image_embeds(image_embeds: Any, per_image_lens: list[int]) -> list[torch.Tensor]:
    if isinstance(image_embeds, (tuple, list)):
        out = list(image_embeds)
        for i, t in enumerate(out):
            if not (torch.is_tensor(t) and t.dim() == 2):
                raise TypeError(
                    f"image_embeds[{i}] must be a 2D tensor (Ti,D), got {type(t).__name__} shape={getattr(t,'shape',None)}"
                )
        return out
    if torch.is_tensor(image_embeds) and image_embeds.dim() == 2:
        return list(torch.split(image_embeds, per_image_lens, dim=0))
    raise TypeError(f"Unsupported image_embeds type: {type(image_embeds).__name__}")


def compute_sample_image_boundaries(
    *,
    input_ids: torch.Tensor,
    image_token_id: int,
    per_image_lens: torch.Tensor,
    extra_scene_tokens_per_sample: int = 0,
) -> list[tuple[int, int]]:
    if not torch.is_tensor(input_ids) or input_ids.dim() != 2:
        raise ValueError(f"input_ids must be (B,L), got {None if input_ids is None else tuple(input_ids.shape)}")
    if not torch.is_tensor(per_image_lens) or per_image_lens.dim() != 1:
        raise ValueError(f"per_image_lens must be (num_images,), got {tuple(per_image_lens.shape)}")

    B = int(input_ids.shape[0])
    per_sample_placeholders = (input_ids == int(image_token_id)).sum(dim=1).to(dtype=torch.long).tolist()

    boundaries: list[tuple[int, int]] = []
    idx = 0
    for b in range(B):
        target_patch = int(per_sample_placeholders[b]) - int(extra_scene_tokens_per_sample)
        if target_patch < 0:
            raise ValueError(f"Invalid placeholders for sample {b}: {per_sample_placeholders[b]} < K={int(extra_scene_tokens_per_sample)}")
        s = 0
        start = idx
        while idx < int(per_image_lens.numel()) and s < target_patch:
            s += int(per_image_lens[idx].item())
            idx += 1
        if s != target_patch:
            raise ValueError(
                f"Cannot infer image slice for sample {b}: want patch_tokens={target_patch}, got={s}. "
                "This usually means image_grid_thw order does not match input_ids placeholder order."
            )
        boundaries.append((start, idx))
    if idx != int(per_image_lens.numel()):
        raise ValueError(
            f"Unconsumed image_grid_thw rows after slicing: consumed {idx}, total {int(per_image_lens.numel())}. "
            "This indicates mismatch between batch images and input_ids."
        )
    return boundaries

