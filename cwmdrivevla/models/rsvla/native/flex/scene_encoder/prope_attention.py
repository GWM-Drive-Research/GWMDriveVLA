"""PRoPE (Projection-based Rotary Position Embedding) attention layer.

Reference (training-loop pseudocode the user shared):

    def prope_dot_product_attention(Q, K, V, viewmats, Ks, patches_x, patches_y):
        # P = K @ viewmats  (4x4 homogeneous projection per image)
        # Split channels in half along the last dim:
        #   - first half is transformed by the projection matrix P
        #   - second half receives standard 2D RoPE on (px, py)
        # Concatenate back and run scaled dot product attention.

This file implements that exact recipe as a drop-in self-attention block
that can replace ``nn.TransformerEncoderLayer.self_attn`` inside the Flex
SceneEncoder.  The block is purely token-wise (no cross-image MLP) so it
preserves the existing SceneEncoder API (LN / FFN / residual structure
stays inside the encoder layer wrapper).

Layout
------

* Each token carries:
    - a (4, 4) projection matrix ``P`` (P = K @ [R | t; 0 0 0 1])
    - a (2,)  patch position ``(px, py)`` in *processor-output* pixel coords

* Scene tokens (the K learnable summary tokens at the start of the
  SceneEncoder input) have no camera geometry; we wire them with
  P = identity and (px, py) = (0, 0).  Their attention then degrades to a
  plain scaled-dot product against the geometry-augmented image tokens,
  which is the desired "learn the geometric aggregation" behaviour.

* Channel split:
    head_dim = D_proj + D_rope, with D_proj = head_dim // 2 by default.
    - The projection half is reshaped into chunks of 4 (homogeneous
      vectors) and right-multiplied by P^T, i.e. ``x_chunk @ P^T``.  When
      P = identity this is a no-op.
    - The RoPE half is split into two equal sub-halves: the first half
      receives 1D RoPE conditioned on ``px``; the second on ``py``.

This is intentionally light-weight: it adds no learnable parameters
beyond the standard QKV / output projections of multi-head attention.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _apply_proj_transform(
    x: torch.Tensor,
    P_flat: torch.Tensor,
) -> torch.Tensor:
    """Multiply chunks-of-4 in the last dim of ``x`` by P^T.

    Args:
        x: (..., S, D_proj)  -- per-token features in the projection half.
            D_proj must be divisible by 4.
        P_flat: (..., S, 4, 4) -- per-token homogeneous projection matrix.

    Returns:
        (..., S, D_proj) -- ``x_chunked @ P^T`` for every 4-wide chunk.
    """
    *lead, S, D_proj = x.shape
    if D_proj % 4 != 0:
        raise ValueError(
            f"PRoPE projection channels must be divisible by 4, got D_proj={D_proj}"
        )
    n_chunks = D_proj // 4
    x_chunks = x.reshape(*lead, S, n_chunks, 4)
    # P_flat is (..., S, 4, 4); broadcast across the chunks dim.
    P_b = P_flat.unsqueeze(-3)  # (..., S, 1, 4, 4)
    # (..., S, n_chunks, 1, 4) @ (..., S, 1, 4, 4) -> (..., S, n_chunks, 1, 4)
    out = torch.matmul(x_chunks.unsqueeze(-2), P_b.transpose(-1, -2))
    return out.squeeze(-2).reshape(*lead, S, D_proj)


def _build_rope_freqs(
    head_dim_rope_half: int,
    *,
    max_period: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Standard 1D RoPE inverse-frequency vector of length ``head_dim_rope_half/2``."""
    half = head_dim_rope_half // 2
    if half == 0:
        return torch.zeros(0, device=device, dtype=dtype)
    freqs = torch.exp(
        -math.log(float(max_period))
        * torch.arange(0, half, device=device, dtype=torch.float32)
        / float(half)
    )
    return freqs.to(dtype=dtype)


def _apply_1d_rope(
    x: torch.Tensor,
    pos: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D RoPE to the last dim of ``x``.

    Args:
        x: (..., S, D) -- D must be even.
        pos: (..., S) -- per-token position (any scalar; e.g. a pixel coord).
        freqs: (D/2,)  -- inverse-frequency vector.

    Returns:
        (..., S, D) with paired channels rotated by ``pos * freqs``.
    """
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE channel dim must be even, got {D}")
    half = D // 2
    # angles: (..., S, half)
    angles = pos.unsqueeze(-1).to(freqs.dtype) * freqs
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


def apply_prope_to_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    P: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    proj_frac: float,
    rope_max_period: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply PRoPE (projection-transform + 2D RoPE) to (Q, K).

    Args:
        q, k: (B, H, S, head_dim) -- per-head attention queries / keys.
        P:    (B, S, 4, 4)        -- per-token projection matrix
        px, py: (B, S)            -- per-token patch pixel positions
        proj_frac: fraction of head_dim devoted to the projection branch
            (the rest goes to 2D RoPE).  ``head_dim * proj_frac`` is rounded
            down to a multiple of 4.
        rope_max_period: standard RoPE max period (10000.0 by default).

    Returns:
        (q_out, k_out) with PRoPE applied; V is left untouched.
    """
    B, H, S, head_dim = q.shape
    if head_dim != k.shape[-1] or S != k.shape[-2]:
        raise ValueError("q/k shape mismatch in apply_prope_to_qk")

    target = int(round(head_dim * float(proj_frac)))
    target = max(0, min(head_dim, target))
    D_proj = (target // 4) * 4  # projection channels must be multiples of 4

    D_rope_total = head_dim - D_proj
    # We split the RoPE channels evenly between the x-axis and y-axis RoPE.
    # Each axis gets D_rope_axis channels which must be even.
    if D_rope_total > 0:
        D_rope_axis = (D_rope_total // 2 // 2) * 2  # multiple of 2 per axis
        D_rope_x = D_rope_axis
        D_rope_y = D_rope_axis
    else:
        D_rope_x = 0
        D_rope_y = 0

    # The remaining "extra" channels at the tail are left as plain features.
    D_extra = head_dim - D_proj - D_rope_x - D_rope_y
    if D_extra < 0:
        raise RuntimeError(
            f"PRoPE channel split failed: head_dim={head_dim}, D_proj={D_proj}, "
            f"D_rope_x={D_rope_x}, D_rope_y={D_rope_y}"
        )

    # Slice channels: [proj | rope_x | rope_y | extra]
    def _split(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        i0 = D_proj
        i1 = i0 + D_rope_x
        i2 = i1 + D_rope_y
        return (
            t[..., :i0],
            t[..., i0:i1],
            t[..., i1:i2],
            t[..., i2:],
        )

    q_proj, q_rx, q_ry, q_extra = _split(q)
    k_proj, k_rx, k_ry, k_extra = _split(k)

    # ---- Projection branch ----
    # P is (B, S, 4, 4); broadcast across heads.
    if D_proj > 0:
        P_h = P.unsqueeze(1)  # (B, 1, S, 4, 4)
        # Expand to (B, H, S, 4, 4) without materializing memory.
        P_h = P_h.expand(B, H, S, 4, 4).to(q.dtype)
        q_proj = _apply_proj_transform(q_proj, P_h)
        k_proj = _apply_proj_transform(k_proj, P_h)

    # ---- 2D RoPE branch ----
    if D_rope_x > 0 or D_rope_y > 0:
        # px/py are (B, S); broadcast to (B, H, S).
        px_h = px.unsqueeze(1).expand(B, H, S).to(q.dtype)
        py_h = py.unsqueeze(1).expand(B, H, S).to(q.dtype)
    if D_rope_x > 0:
        freqs_x = _build_rope_freqs(
            D_rope_x, max_period=rope_max_period, device=q.device, dtype=q.dtype
        )
        q_rx = _apply_1d_rope(q_rx, px_h, freqs_x)
        k_rx = _apply_1d_rope(k_rx, px_h, freqs_x)
    if D_rope_y > 0:
        freqs_y = _build_rope_freqs(
            D_rope_y, max_period=rope_max_period, device=q.device, dtype=q.dtype
        )
        q_ry = _apply_1d_rope(q_ry, py_h, freqs_y)
        k_ry = _apply_1d_rope(k_ry, py_h, freqs_y)

    q_out = torch.cat([q_proj, q_rx, q_ry, q_extra], dim=-1)
    k_out = torch.cat([k_proj, k_rx, k_ry, k_extra], dim=-1)
    return q_out, k_out


class PRoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with PRoPE applied to Q and K.

    The QKV / output projections are standard ``nn.Linear``; we slot the
    PRoPE transforms in between the QK computation and the SDPA call.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        proj_frac: float = 0.5,
        rope_max_period: float = 10000.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}"
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = float(dropout)
        self.proj_frac = float(proj_frac)
        self.rope_max_period = float(rope_max_period)

        self.in_proj_weight = nn.Parameter(torch.empty(3 * self.embed_dim, self.embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * self.embed_dim)) if bias else None
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=bias)
        nn.init.xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            nn.init.zeros_(self.in_proj_bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        P: torch.Tensor,
        px: torch.Tensor,
        py: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward.

        Args:
            x: (B, S, D)
            P: (B, S, 4, 4)
            px, py: (B, S)
            key_padding_mask: (B, S) bool -- True = ignore key
            attn_mask: optional additive (S, S) or (B, H, S, S) mask
        """
        B, S, D = x.shape
        if D != self.embed_dim:
            raise ValueError(f"input dim {D} != embed_dim {self.embed_dim}")
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)  # (B, S, 3D)
        q, k, v = qkv.split(self.embed_dim, dim=-1)

        # Reshape to (B, H, S, head_dim)
        q = q.reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_prope_to_qk(
            q, k,
            P=P, px=px, py=py,
            proj_frac=self.proj_frac,
            rope_max_period=self.rope_max_period,
        )

        # Build attention mask compatible with SDPA: True/positive entries
        # allow attention, masked-out keys get -inf bias.
        sdpa_attn_mask: Optional[torch.Tensor] = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, S) -> (B, 1, 1, S)
            sdpa_attn_mask = torch.zeros(B, 1, 1, S, device=x.device, dtype=q.dtype)
            sdpa_attn_mask = sdpa_attn_mask.masked_fill(
                key_padding_mask.to(device=x.device).bool().unsqueeze(1).unsqueeze(1),
                float("-inf"),
            )
        if attn_mask is not None:
            am = attn_mask.to(device=x.device, dtype=q.dtype)
            if am.dim() == 2:
                am = am.view(1, 1, S, S)
            if sdpa_attn_mask is None:
                sdpa_attn_mask = am
            else:
                sdpa_attn_mask = sdpa_attn_mask + am

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, H, S, head_dim)
        out = out.transpose(1, 2).contiguous().reshape(B, S, self.embed_dim)
        return self.out_proj(out)


class PRoPETransformerEncoderLayer(nn.Module):
    """Pre-LN / Post-LN Transformer encoder layer with PRoPE self-attention.

    Mirrors the API of ``nn.TransformerEncoderLayer`` so it can drop into
    the FlexSceneEncoder layer stack with minimal disruption.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        *,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        norm_first: bool = True,
        proj_frac: float = 0.5,
        rope_max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        self.norm_first = bool(norm_first)
        self.self_attn = PRoPEMultiHeadAttention(
            embed_dim=int(d_model),
            num_heads=int(nhead),
            dropout=float(attn_dropout),
            proj_frac=float(proj_frac),
            rope_max_period=float(rope_max_period),
        )
        self.linear1 = nn.Linear(int(d_model), int(dim_feedforward))
        self.linear2 = nn.Linear(int(dim_feedforward), int(d_model))
        self.norm1 = nn.LayerNorm(int(d_model))
        self.norm2 = nn.LayerNorm(int(d_model))
        self.dropout = nn.Dropout(float(dropout))
        self.dropout1 = nn.Dropout(float(dropout))
        self.dropout2 = nn.Dropout(float(dropout))
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(
        self,
        src: torch.Tensor,
        *,
        P: torch.Tensor,
        px: torch.Tensor,
        py: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        need_attn: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.norm_first:
            x = self.norm1(src)
            attn_out = self.self_attn(
                x, P=P, px=px, py=py,
                attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
            )
            src = src + self.dropout1(attn_out)
            x = self.norm2(src)
            ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
            src = src + self.dropout2(ff)
        else:
            attn_out = self.self_attn(
                src, P=P, px=px, py=py,
                attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
            )
            src = self.norm1(src + self.dropout1(attn_out))
            ff = self.linear2(self.dropout(self.activation(self.linear1(src))))
            src = self.norm2(src + self.dropout2(ff))
        return src, None  # attn weights are not exposed via SDPA path


__all__ = [
    "PRoPEMultiHeadAttention",
    "PRoPETransformerEncoderLayer",
    "apply_prope_to_qk",
]
