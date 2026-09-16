from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .prope_attention import PRoPETransformerEncoderLayer
from .turing_attention import build_turing_encoder_layers


@dataclass(frozen=True)
class FlexInputs:
    image_tokens: torch.Tensor  # (B, N, D) or (B, C, T, N, D)
    camera_ids: Optional[torch.Tensor] = None
    timesteps: Optional[torch.Tensor] = None


_VALID_ATTN_BACKENDS = ("softmax", "prope", "turing")


def resolve_flex_attn_backend(
    attn_backend: str | None = None,
    *,
    use_prope: bool = False,
) -> str:
    """Resolve the FlexSceneEncoder attention backend.

    ``use_prope=True`` remains a legacy alias for ``attn_backend="prope"`` when
    the backend is left at the default ``softmax``. Mixing ``use_prope`` with an
    explicit non-prope backend is rejected.
    """
    backend = str(attn_backend or "softmax").strip().lower()
    if backend not in _VALID_ATTN_BACKENDS:
        raise ValueError(
            f"attn_backend must be one of {_VALID_ATTN_BACKENDS}, got {attn_backend!r}"
        )
    if bool(use_prope):
        if backend == "softmax":
            backend = "prope"
        elif backend != "prope":
            raise ValueError(
                f"use_prope=True is incompatible with attn_backend={attn_backend!r}"
            )
    return backend


class TransformerEncoderLayerWithAttn(nn.TransformerEncoderLayer):

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        norm_first: bool = True,
    ):
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            batch_first=True,
        )
        if hasattr(self.self_attn, "dropout"):
            self.self_attn.dropout = float(attn_dropout)  # type: ignore[attr-defined]
        if hasattr(self.self_attn, "average_attn_weights"):
            self.self_attn.average_attn_weights = False  # type: ignore[attr-defined]

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        need_attn: bool = False,
    ):
        """
        Args:
            src: (B, seq_len, d_model)
            src_mask: attention mask
            src_key_padding_mask: key padding mask
            need_attn: whether to return attention weights
        Returns:
            output: (B, seq_len, d_model)
            attn_weights: (B, num_heads, seq_len, seq_len) or None
        """
        # Use the same code path for both cases to ensure consistency
        if self.norm_first:
            # Pre-LN: norm -> attention -> residual
            x = self.norm1(src)
            attn_output, attn_weights = self.self_attn(
                x, x, x, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=need_attn
            )
            src = src + self.dropout1(attn_output)
        else:
            # Post-LN: attention -> residual -> norm
            attn_output, attn_weights = self.self_attn(
                src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=need_attn
            )
            src = self.norm1(src + self.dropout1(attn_output))

        # FFN part
        if self.norm_first:
            x = self.norm2(src)
            x = self.linear2(self.dropout(self.activation(self.linear1(x))))
            src = src + self.dropout2(x)
        else:
            x = self.linear2(self.dropout(self.activation(self.linear1(src))))
            src = self.norm2(src + self.dropout2(x))

        if need_attn:
            return src, attn_weights
        return src, None


class FlexSceneEncoder(nn.Module):
    """
    Flex-style SceneEncoder:
    - Concatenate K learnable scene tokens with all image tokens
    - Jointly process all tokens with lightweight Transformer self-attention
    - Return scene tokens (and updated image tokens)
    """

    def __init__(
        self,
        dim: int,
        *,
        num_scene_tokens: int = 64,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_first: bool = True,
        init_std: float = 0.02,
        use_prope: bool = False,
        prope_proj_frac: float = 0.5,
        prope_rope_max_period: float = 10000.0,
        # Pluggable attention backend: "softmax" | "prope" | "turing".
        # ``use_prope=True`` remains a legacy alias for backend="prope".
        attn_backend: str = "softmax",
        # Turing Block knobs (only used when attn_backend="turing").
        # Pattern: [TLA] * turing_tla_per_block + [MHA], repeated until depth.
        # Default 3 → with depth=4 this is exactly one Turing Block.
        turing_tla_per_block: int = 3,
        tla_use_output_gate: bool = True,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if num_scene_tokens <= 0:
            raise ValueError(f"num_scene_tokens must be > 0, got {num_scene_tokens}")
        if depth <= 0:
            raise ValueError(f"depth must be > 0, got {depth}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")

        self.dim = int(dim)
        self.num_scene_tokens = int(num_scene_tokens)
        self.attn_backend = resolve_flex_attn_backend(
            attn_backend, use_prope=bool(use_prope)
        )
        # Keep the legacy flag so scene_encoder_processor / collators that
        # gate on ``use_prope`` continue to work without changes.
        self.use_prope = self.attn_backend == "prope"
        self.turing_tla_per_block = int(turing_tla_per_block)
        self.tla_use_output_gate = bool(tla_use_output_gate)

        self.scene_tokens = nn.Parameter(torch.empty(self.num_scene_tokens, self.dim))
        nn.init.normal_(self.scene_tokens, std=float(init_std))

        d_ff = int(self.dim * float(mlp_ratio))

        def _make_softmax_layer() -> TransformerEncoderLayerWithAttn:
            return TransformerEncoderLayerWithAttn(
                d_model=self.dim,
                nhead=int(num_heads),
                dim_feedforward=d_ff,
                dropout=float(dropout),
                attn_dropout=float(attn_dropout),
                activation="gelu",
                norm_first=bool(norm_first),
            )

        if self.attn_backend == "prope":
            self.layers = nn.ModuleList([
                PRoPETransformerEncoderLayer(
                    d_model=self.dim,
                    nhead=int(num_heads),
                    dim_feedforward=d_ff,
                    dropout=float(dropout),
                    attn_dropout=float(attn_dropout),
                    activation="gelu",
                    norm_first=bool(norm_first),
                    proj_frac=float(prope_proj_frac),
                    rope_max_period=float(prope_rope_max_period),
                )
                for _ in range(int(depth))
            ])
        elif self.attn_backend == "turing":
            self.layers = build_turing_encoder_layers(
                depth=int(depth),
                d_model=self.dim,
                nhead=int(num_heads),
                dim_feedforward=d_ff,
                dropout=float(dropout),
                attn_dropout=float(attn_dropout),
                activation="gelu",
                norm_first=bool(norm_first),
                tla_per_block=self.turing_tla_per_block,
                use_output_gate=self.tla_use_output_gate,
                mha_layer_factory=_make_softmax_layer,
            )
        else:
            self.layers = nn.ModuleList([
                _make_softmax_layer() for _ in range(int(depth))
            ])
        self.final_norm = nn.LayerNorm(self.dim)

    @staticmethod
    def _flatten_tokens(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            return x
        if x.dim() == 5:
            b, c, t, n, d = x.shape
            return x.reshape(b, c * t * n, d)
        raise ValueError(f"image_tokens must be (B,N,D) or (B,C,T,N,D), got {tuple(x.shape)}")

    def forward(
        self,
        image_tokens: torch.Tensor | FlexInputs,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        return_all_tokens: bool = False,
        need_attn: bool = False,
        prope_P: torch.Tensor | None = None,
        prope_px: torch.Tensor | None = None,
        prope_py: torch.Tensor | None = None,
    ):
        """
        Args:
            image_tokens: Input image tokens (B, N, D) or (B, C, T, N, D) or FlexInputs
            key_padding_mask: Key padding mask for attention
            attn_mask: Attention mask
            return_all_tokens: If True, return all tokens (scene + image)
            need_attn: If True, return attention weights from all layers
            prope_P:  When ``use_prope`` is True, per-token 4x4 projection
                matrix tensor of shape ``(B, K+N, 4, 4)`` -- the K scene
                tokens at the head of the sequence should carry identity
                matrices (the caller is responsible for prepending them).
            prope_px, prope_py: per-token pixel coordinates of shape
                ``(B, K+N)`` -- scene tokens should be 0.
        Returns:
            If return_all_tokens=True:
                all_tokens: (B, K+N, D)
            Else:
                scene_tokens: (B, K, D)
                image_tokens: (B, N, D)
            If need_attn=True:
                attn_weights: List of (B, num_heads, seq_len, seq_len) tensors, one per layer
        """
        if isinstance(image_tokens, FlexInputs):
            x_img = image_tokens.image_tokens
        else:
            x_img = image_tokens
        if not torch.is_tensor(x_img):
            raise TypeError(f"image_tokens must be a torch.Tensor or FlexInputs, got {type(image_tokens).__name__}")

        x_img = self._flatten_tokens(x_img)
        b, _n, d = x_img.shape
        if d != self.dim:
            raise ValueError(f"token dim mismatch: got D={d}, expected {self.dim}")

        scene = self.scene_tokens.unsqueeze(0).expand(b, -1, -1)
        x = torch.cat([scene, x_img], dim=1)
        seq_len = x.shape[1]

        if self.use_prope:
            if prope_P is None or prope_px is None or prope_py is None:
                raise ValueError(
                    "FlexSceneEncoder(use_prope=True) requires prope_P / prope_px / prope_py."
                )
            if prope_P.shape[0] != b or prope_P.shape[1] != seq_len or prope_P.shape[2:] != (4, 4):
                raise ValueError(
                    f"prope_P shape must be (B={b}, S={seq_len}, 4, 4); got {tuple(prope_P.shape)}"
                )
            if prope_px.shape != (b, seq_len) or prope_py.shape != (b, seq_len):
                raise ValueError(
                    f"prope_px/py must be (B={b}, S={seq_len}); got "
                    f"{tuple(prope_px.shape)} / {tuple(prope_py.shape)}"
                )

        attn_weights_list = [] if need_attn else None
        for layer in self.layers:
            if self.use_prope:
                x, attn_w = layer(
                    x,
                    P=prope_P,
                    px=prope_px,
                    py=prope_py,
                    src_mask=attn_mask,
                    src_key_padding_mask=key_padding_mask,
                    need_attn=need_attn,
                )
            else:
                x, attn_w = layer(
                    x,
                    src_mask=attn_mask,
                    src_key_padding_mask=key_padding_mask,
                    need_attn=need_attn,
                )
            if need_attn and attn_w is not None:
                attn_weights_list.append(attn_w)
        
        x = self.final_norm(x)

        # Prepare return values
        if return_all_tokens:
            if need_attn:
                return x, attn_weights_list
            return x
        
        scene_out = x[:, : self.num_scene_tokens]
        image_out = x[:, self.num_scene_tokens :]
        
        if need_attn:
            return scene_out, image_out, attn_weights_list
        return scene_out, image_out

