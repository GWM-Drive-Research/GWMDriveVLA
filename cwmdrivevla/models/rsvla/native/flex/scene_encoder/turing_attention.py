"""Turing Linear Attention (TLA) and Turing-style encoder layers for FlexSceneEncoder.

Implements the TuringViT recipe (arXiv:2606.24253) as a drop-in attention
backend for FlexSceneEncoder:

    G(X) = σ(X W_g)
    TLA(X) = G(X) ⊙ [φ(Q) (φ(K)^T φ(V))] / (N √d)
    φ = SiLU

A Turing Block is the repeating pattern ``[TLA] * tla_per_block + [MHA]``.
With the default Flex depth=4 and ``tla_per_block=3`` this is exactly one
block (3 TLA + 1 MHA) and does not increase layer count.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TuringLinearAttention(nn.Module):
    """Multi-head linear attention with length-aware norm + optional output gate."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        *,
        dropout: float = 0.0,
        use_output_gate: bool = True,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if nhead <= 0:
            raise ValueError(f"nhead must be > 0, got {nhead}")
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        if not batch_first:
            raise ValueError("TuringLinearAttention only supports batch_first=True")

        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.use_output_gate = bool(use_output_gate)
        self.dropout = float(dropout)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=True)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.gate_proj = (
            nn.Linear(self.d_model, self.d_model, bias=True)
            if self.use_output_gate
            else None
        )
        self.attn_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, None]:
        """Self-attention style API matching ``nn.MultiheadAttention`` (subset).

        Args:
            query: (B, N, C). ``key`` / ``value`` must be None or identical to query
                (cross-attention is not supported).
            key_padding_mask: (B, N) bool, True = pad.
            attn_mask: unsupported additive / boolean masks (raise if provided).
            need_weights: ignored; TLA has no N×N map, always returns None.
        """
        del need_weights  # no N×N attention map
        if key is not None and key is not query:
            raise ValueError("TuringLinearAttention only supports self-attention")
        if value is not None and value is not query:
            raise ValueError("TuringLinearAttention only supports self-attention")
        if attn_mask is not None:
            raise ValueError(
                "TuringLinearAttention does not support attn_mask; "
                "use key_padding_mask for padded tokens."
            )

        x = query
        if x.dim() != 3:
            raise ValueError(f"expected (B, N, C), got {tuple(x.shape)}")
        bsz, seq_len, dim = x.shape
        if dim != self.d_model:
            raise ValueError(f"token dim mismatch: got {dim}, expected {self.d_model}")

        qkv = self.qkv(x)
        qkv = qkv.reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv.unbind(0)
        q = F.silu(q)
        k = F.silu(k)
        v = F.silu(v)

        if key_padding_mask is not None:
            if key_padding_mask.shape != (bsz, seq_len):
                raise ValueError(
                    f"key_padding_mask must be (B={bsz}, N={seq_len}), "
                    f"got {tuple(key_padding_mask.shape)}"
                )
            # True = pad → valid mask is inverted.
            valid = (~key_padding_mask).to(dtype=q.dtype).view(bsz, 1, seq_len, 1)
            k = k * valid
            v = v * valid
            n_eff = valid.squeeze(-1).sum(dim=-1).clamp(min=1.0)  # (B, 1)
            n_scale = n_eff.view(bsz, 1, 1, 1)
        else:
            n_scale = float(seq_len)

        # S = φ(K)^T φ(V)  → (B, H, D, D);  Y = φ(Q) S → (B, H, N, D)
        s = torch.matmul(k.transpose(-2, -1), v)
        y = torch.matmul(q, s)
        y = y / (n_scale * math.sqrt(float(self.head_dim)))
        y = y.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.d_model)
        y = self.out_proj(y)
        y = self.attn_drop(y)

        if self.gate_proj is not None:
            y = y * torch.sigmoid(self.gate_proj(x))

        if key_padding_mask is not None:
            y = y.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return y, None


class TLAEncoderLayer(nn.Module):
    """Pre/Post-LN Transformer encoder layer with Turing Linear Attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        norm_first: bool = True,
        *,
        use_output_gate: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = bool(norm_first)
        self.self_attn = TuringLinearAttention(
            d_model=d_model,
            nhead=nhead,
            dropout=float(attn_dropout),
            use_output_gate=bool(use_output_gate),
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        act = activation.lower()
        if act == "gelu":
            self.activation = F.gelu
        elif act == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"unsupported activation: {activation!r}")

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        need_attn: bool = False,
    ):
        if self.norm_first:
            x = self.norm1(src)
            attn_output, attn_weights = self.self_attn(
                x,
                key_padding_mask=src_key_padding_mask,
                attn_mask=src_mask,
                need_weights=need_attn,
            )
            src = src + self.dropout1(attn_output)
            x = self.norm2(src)
            x = self.linear2(self.dropout(self.activation(self.linear1(x))))
            src = src + self.dropout2(x)
        else:
            attn_output, attn_weights = self.self_attn(
                src,
                key_padding_mask=src_key_padding_mask,
                attn_mask=src_mask,
                need_weights=need_attn,
            )
            src = self.norm1(src + self.dropout1(attn_output))
            x = self.linear2(self.dropout(self.activation(self.linear1(src))))
            src = self.norm2(src + self.dropout2(x))

        if need_attn:
            return src, attn_weights
        return src, None


def build_turing_encoder_layers(
    *,
    depth: int,
    d_model: int,
    nhead: int,
    dim_feedforward: int,
    dropout: float,
    attn_dropout: float,
    activation: str,
    norm_first: bool,
    tla_per_block: int,
    use_output_gate: bool,
    mha_layer_factory,
) -> nn.ModuleList:
    """Build ``depth`` layers as repeating ``[TLA]*tla_per_block + [MHA]``.

    ``mha_layer_factory`` is a zero-arg callable that constructs one standard
    softmax MHA encoder layer (same interface as ``TLAEncoderLayer.forward``).
    """
    if depth <= 0:
        raise ValueError(f"depth must be > 0, got {depth}")
    if tla_per_block <= 0:
        raise ValueError(f"tla_per_block must be > 0, got {tla_per_block}")
    block_size = int(tla_per_block) + 1
    if depth % block_size != 0:
        raise ValueError(
            f"Turing backend requires depth divisible by (tla_per_block+1)="
            f"{block_size}; got depth={depth}, tla_per_block={tla_per_block}. "
            f"For a single Turing Block with 3 TLA + 1 MHA, set depth=4 and "
            f"tla_per_block=3."
        )

    layers: list[nn.Module] = []
    for i in range(int(depth)):
        is_mha = ((i + 1) % block_size) == 0
        if is_mha:
            layers.append(mha_layer_factory())
        else:
            layers.append(
                TLAEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    activation=activation,
                    norm_first=norm_first,
                    use_output_gate=use_output_gate,
                )
            )
    return nn.ModuleList(layers)
