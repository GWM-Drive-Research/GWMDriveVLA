"""Backbone-family abstraction for the SeqMV action / cascade experts.

The seq_mv_model used to hard-code ``Qwen3VLForConditionalGeneration`` plus the
matching ``Qwen3ForCausalLM`` for the action expert.  This module lets the
same code path also load Qwen3.5 (``Qwen3_5ForConditionalGeneration``), whose
text backbone interleaves ``linear_attention`` (gated DeltaNet) layers with
``full_attention`` layers and uses gated query projections.

The helpers here keep all family-specific knowledge in one place so that
``model_action.py`` (and friends) stay readable.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Family detection
# ---------------------------------------------------------------------------


def _config_model_type(config: Any) -> str:
    """Return the most specific model_type string we can find on ``config``."""
    if config is None:
        return ""
    mt = getattr(config, "model_type", "")
    return str(mt or "")


def get_backbone_family(qwen_or_config: Any) -> str:
    """Return one of {"qwen3_vl", "qwen3_5", "qwen3"} for the backbone.

    Falls back to ``"qwen3"`` for any unknown family so existing behaviour
    (vanilla Qwen3-style attention) is preserved.
    """
    cfg = getattr(qwen_or_config, "config", qwen_or_config)
    mt = _config_model_type(cfg).lower()
    if "qwen3_vl" in mt:
        return "qwen3_vl"
    if mt in ("qwen3_5", "qwen3_5_text") or mt.startswith("qwen3_5"):
        return "qwen3_5"
    return "qwen3"


def is_qwen3_5_family(qwen_or_config: Any) -> bool:
    return get_backbone_family(qwen_or_config) == "qwen3_5"


def is_qwen3_vl_family(qwen_or_config: Any) -> bool:
    return get_backbone_family(qwen_or_config) == "qwen3_vl"


# ---------------------------------------------------------------------------
# Module accessors
# ---------------------------------------------------------------------------


def get_text_decoder(qwen: nn.Module) -> nn.Module:
    """Return the inner ``nn.Module`` that owns the transformer ``layers``.

    Across recent transformers releases, both ``Qwen3VLForConditionalGeneration``
    and ``Qwen3_5ForConditionalGeneration`` expose the language model as
    ``self.model.language_model``.  Older releases (and the vanilla causal-LM
    classes) expose it as ``self.language_model`` or ``self.model``.  This
    helper handles all of those layouts.
    """
    if hasattr(qwen, "language_model") and isinstance(getattr(qwen, "language_model"), nn.Module):
        lm = qwen.language_model
        if hasattr(lm, "layers"):
            return lm
    inner = getattr(qwen, "model", None)
    if inner is not None:
        if hasattr(inner, "language_model"):
            lm = inner.language_model
            if hasattr(lm, "layers"):
                return lm
        if hasattr(inner, "layers"):
            return inner
    if hasattr(qwen, "layers"):
        return qwen
    raise AttributeError(
        f"Cannot find the text decoder (with .layers) on {type(qwen).__name__}."
    )


def get_vision_target(qwen: nn.Module) -> nn.Module:
    """Return the module on which ``get_image_features`` is implemented.

    For Qwen3-VL / Qwen3.5 the inner ``self.model`` exposes the multimodal
    methods; the outer CG class merely forwards.  Patching the inner module is
    therefore the more reliable target.
    """
    inner = getattr(qwen, "model", None)
    if inner is not None and hasattr(inner, "get_image_features"):
        return inner
    if hasattr(qwen, "get_image_features"):
        return qwen
    raise AttributeError(
        f"Cannot find a get_image_features target on {type(qwen).__name__}."
    )


def get_vision_encoder_module(qwen: nn.Module) -> nn.Module | None:
    """Return the vision tower submodule used for backward timing hooks."""
    hosts: list[nn.Module] = []
    inner = getattr(qwen, "model", None)
    if isinstance(inner, nn.Module):
        hosts.append(inner)
    hosts.append(qwen)
    for host in hosts:
        for name in ("visual", "vision_model", "vision_tower", "image_tower"):
            mod = getattr(host, name, None)
            if isinstance(mod, nn.Module):
                return mod
    return None


# ---------------------------------------------------------------------------
# Layer kind helpers (Qwen3.5 hybrid vs vanilla full attention)
# ---------------------------------------------------------------------------


def get_layer_type(layer: nn.Module) -> str:
    """Return ``"full_attention"`` or ``"linear_attention"``.

    Vanilla Qwen3 / Qwen3-VL layers don't have ``layer_type`` and are always
    full attention.
    """
    lt = getattr(layer, "layer_type", None)
    if lt is None:
        return "full_attention"
    return str(lt)


def is_full_attention(layer: nn.Module) -> bool:
    return get_layer_type(layer) == "full_attention"


# ---------------------------------------------------------------------------
# Apply-rotary dispatch
# ---------------------------------------------------------------------------


def _import_apply_rotary(family: str):
    """Return the module's ``apply_rotary_pos_emb`` function.

    Qwen3.5 uses a partial-rotary scheme (``partial_rotary_factor`` + interleaved
    mrope) that must use its own implementation; Qwen3 / Qwen3-VL share the
    standard one.
    """
    if family == "qwen3_5":
        from transformers.models.qwen3_5 import modeling_qwen3_5

        return modeling_qwen3_5.apply_rotary_pos_emb
    from transformers.models.qwen3 import modeling_qwen3

    return modeling_qwen3.apply_rotary_pos_emb


def get_apply_rotary_for(qwen_or_config: Any):
    return _import_apply_rotary(get_backbone_family(qwen_or_config))


# ---------------------------------------------------------------------------
# Action-expert config alignment
# ---------------------------------------------------------------------------


_REQUIRED_SAME_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_hidden_layers",
)


def align_action_config_with_backbone(
    action_config: Any,
    backbone_config: Any,
) -> Any:
    """Align dims that *must* match between backbone text decoder and expert.

    Returns the (possibly mutated) ``action_config``.
    """
    backbone_text = getattr(backbone_config, "text_config", backbone_config)
    for field in _REQUIRED_SAME_FIELDS:
        if hasattr(backbone_text, field):
            setattr(action_config, field, getattr(backbone_text, field))

    # Force all-full-attention layer_types so merged attention has q/k/v at
    # every layer. Qwen3.5's default config interleaves linear_attention.
    if hasattr(action_config, "layer_types"):
        n = int(getattr(action_config, "num_hidden_layers", 0)) or 0
        if n > 0:
            action_config.layer_types = ["full_attention"] * n

    # Inherit RoPE parameters when the action expert shares the family. Without
    # this, the action expert's rotary embedding would use defaults that don't
    # match the backbone (e.g. partial_rotary_factor / mrope_section).
    backbone_rope = getattr(backbone_text, "rope_parameters", None)
    if backbone_rope is not None and hasattr(action_config, "rope_parameters"):
        action_config.rope_parameters = (
            dict(backbone_rope) if isinstance(backbone_rope, dict) else backbone_rope
        )

    return action_config


# ---------------------------------------------------------------------------
# Q/K/V projection helpers (handles Qwen3.5 gated q_proj)
# ---------------------------------------------------------------------------


def project_qkv_for_layer(
    layer: nn.Module,
    prenorm_embeds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute (q, k, v, gate) for a single ``full_attention`` decoder layer.

    The returned shapes are::

        q, k, v: (B, num_heads_q_or_kv, T, head_dim)
        gate:    (B, T, num_heads_q * head_dim)  or  None

    ``gate`` is non-None for Qwen3.5 attention, which splits ``q_proj`` output
    into a query part and a sigmoid gate that multiplies the attention output
    before ``o_proj``.  Vanilla Qwen3 attention has no gate and returns ``None``.
    """
    attn = layer.self_attn
    head_dim = int(attn.head_dim)
    batch_size, seq_len, _ = prenorm_embeds.shape

    # Detect Qwen3.5 gating: its q_proj outputs `num_q_heads * head_dim * 2`,
    # whereas Qwen3 / Qwen3-VL output `num_q_heads * head_dim`.
    num_q_heads = int(attn.k_proj.out_features // head_dim) * int(
        attn.num_key_value_groups
    )
    q_raw = attn.q_proj(prenorm_embeds)
    has_gate = q_raw.shape[-1] == num_q_heads * head_dim * 2

    if has_gate:
        q_view = q_raw.view(batch_size, seq_len, num_q_heads, head_dim * 2)
        query_states, gate = torch.chunk(q_view, 2, dim=-1)
        gate = gate.reshape(batch_size, seq_len, num_q_heads * head_dim)
        query_states = attn.q_norm(query_states).transpose(1, 2)
    else:
        query_states = attn.q_norm(
            q_raw.view(batch_size, seq_len, num_q_heads, head_dim)
        ).transpose(1, 2)
        gate = None

    key_states = attn.k_norm(
        attn.k_proj(prenorm_embeds).view(batch_size, seq_len, -1, head_dim)
    ).transpose(1, 2)
    value_states = (
        attn.v_proj(prenorm_embeds)
        .view(batch_size, seq_len, -1, head_dim)
        .transpose(1, 2)
    )
    return query_states, key_states, value_states, gate
