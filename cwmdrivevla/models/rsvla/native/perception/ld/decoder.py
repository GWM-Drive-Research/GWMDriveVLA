"""Sparse-MapTR LD decoder over the LLM LD query bank and scene tokens.

Ported from the lerobot native Path A ``sparse_maptr64`` decoder. Each of the
64 LD query hidden states expands into :data:`LD_NATIVE_POINTS` ordered point
slots *inside this head only*; the LLM sequence contract stays at 64 tokens.

Every stage runs, in this fixed order:

1. inter-vector attention (across the 64 vectors, per point slot)
2. intra-vector attention (across the 20 point slots, per vector)
3. cross-attention into the scene-token memory
4. FFN, then an instance-content residual from the LLM query hidden state

and then regresses a point delta that refines the running reference points
through ``sigmoid(inverse_sigmoid(ref) + delta)``. References are detached
between stages so each stage learns a bounded correction.

Dtype contract: the module runs in whatever dtype the surrounding stack uses
(matching ``ActionDecoderHead``), but the sigmoid refinement composition and
every returned tensor are float32, because the reference chain and the metric
denormalization are the numerically sensitive parts.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .contract import (
    LD_NATIVE_POINTS,
    LD_NUM_CLASSES,
    LD_NUM_QUERIES,
    LD_POINTS,
    LD_ROI_M,
)
from .geometry import denormalize_xy, interpolate_polyline_points

# -log((1 - 0.01) / 0.01): start every class at a 1% prior so the dominant
# background queries do not saturate the focal loss at step 0.
_CLASS_PRIOR_LOGIT = -4.59511985013459
_SUPPORTED_STAGE_COUNTS = frozenset({3, 6})


def _inverse_sigmoid(value: Tensor, eps: float = 1.0e-5) -> Tensor:
    value = value.clamp(min=eps, max=1.0 - eps)
    return torch.log(value / (1.0 - value))


class SparseLDRefinementStage(nn.Module):
    """One decoupled vector/point layer cross-attending to the scene memory."""

    def __init__(self, hidden_size: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.inter_vector_norm = nn.LayerNorm(hidden_size)
        self.inter_vector_attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.intra_vector_norm = nn.LayerNorm(hidden_size)
        self.intra_vector_attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attention_norm = nn.LayerNorm(hidden_size)
        self.scene_norm = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_size),
        )
        self.instance_content_norm = nn.LayerNorm(hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)
        self.class_feature_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )
        self.class_head = nn.Linear(hidden_size, LD_NUM_CLASSES)
        self.point_regression_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2),
        )
        nn.init.constant_(self.class_head.bias, _CLASS_PRIOR_LOGIT)
        final_regression = self.point_regression_head[-1]
        nn.init.xavier_uniform_(final_regression.weight, gain=0.01)
        nn.init.zeros_(final_regression.bias)

    def forward(
        self,
        hidden: Tensor,
        *,
        scene_hidden: Tensor,
        scene_key_padding_mask: Tensor | None,
        instance_content: Tensor,
        instance_position: Tensor,
        point_position: Tensor,
        reference_points: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        batch_size, vectors, points, hidden_size = hidden.shape

        inter = (
            self.inter_vector_norm(hidden)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * points, vectors, hidden_size)
        )
        inter_position = instance_position[:, None].expand(batch_size, points, vectors, hidden_size)
        inter_position = inter_position.reshape(batch_size * points, vectors, hidden_size)
        attended, _ = self.inter_vector_attention(
            inter + inter_position, inter + inter_position, inter, need_weights=False
        )
        hidden = hidden + attended.reshape(batch_size, points, vectors, hidden_size).permute(
            0, 2, 1, 3
        )

        intra = self.intra_vector_norm(hidden).reshape(batch_size * vectors, points, hidden_size)
        intra_position = point_position[:, None].expand(batch_size, vectors, points, hidden_size)
        intra_position = intra_position.reshape(batch_size * vectors, points, hidden_size)
        attended, _ = self.intra_vector_attention(
            intra + intra_position, intra + intra_position, intra, need_weights=False
        )
        hidden = hidden + attended.reshape(batch_size, vectors, points, hidden_size)

        flattened = self.cross_attention_norm(hidden).reshape(
            batch_size, vectors * points, hidden_size
        )
        query_position = (instance_position[:, :, None] + point_position[:, None]).reshape(
            batch_size, vectors * points, hidden_size
        )
        normalized_scene = self.scene_norm(scene_hidden)
        attended, _ = self.cross_attention(
            flattened + query_position,
            normalized_scene,
            normalized_scene,
            key_padding_mask=scene_key_padding_mask,
            need_weights=False,
        )
        hidden = hidden + attended.reshape(batch_size, vectors, points, hidden_size)
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        instance_residual = self.instance_content_norm(instance_content)[:, :, None]
        output_hidden = self.output_norm(hidden + instance_residual)

        point_delta = self.point_regression_head(output_hidden).float()
        normalized_points = torch.sigmoid(
            _inverse_sigmoid(reference_points.float()) + point_delta
        )
        metric_points = denormalize_xy(normalized_points, LD_ROI_M)
        class_logits = self.class_head(self.class_feature_head(output_hidden.mean(dim=2))).float()
        if not bool(torch.isfinite(metric_points).all()):
            raise FloatingPointError(
                "LD iterative reference refinement produced non-finite geometry."
            )
        prediction = {
            "valid_logits": class_logits.max(dim=-1).values,
            "class_logits": class_logits,
            "points": metric_points,
            "normalized_points": normalized_points,
        }
        return output_hidden, prediction


class SparseLDQueryDecoder(nn.Module):
    """Decode the 64 LD query hidden states against the current scene tokens."""

    NUM_QUERIES = LD_NUM_QUERIES
    NUM_POINTS = LD_POINTS
    NATIVE_NUM_POINTS = LD_NATIVE_POINTS

    def __init__(
        self,
        *,
        llm_hidden_size: int,
        decoder_hidden_size: int,
        num_stages: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_stages not in _SUPPORTED_STAGE_COUNTS:
            raise ValueError(f"LD refinement stages must be 3 or 6, got {num_stages}.")
        if decoder_hidden_size <= 0 or decoder_hidden_size % num_heads:
            raise ValueError(
                "`decoder_hidden_size` must be positive and divisible by `num_heads`."
            )
        if not math.isfinite(float(dropout)) or not 0.0 <= dropout < 1.0:
            raise ValueError("`dropout` must be finite and in [0, 1).")
        self.llm_hidden_size = int(llm_hidden_size)
        self.decoder_hidden_size = int(decoder_hidden_size)
        self.input_proj = (
            nn.Identity()
            if self.llm_hidden_size == self.decoder_hidden_size
            else nn.Linear(self.llm_hidden_size, self.decoder_hidden_size)
        )
        # MapTRv2 query construction: instance and ordered-point embeddings each
        # carry a positional half and a content half. The learned content is
        # added to, not substituted for, the LLM query hidden state, so the head
        # never becomes a second independent query bank.
        self.instance_embedding = nn.Embedding(self.NUM_QUERIES, self.decoder_hidden_size * 2)
        self.point_embedding = nn.Embedding(self.NATIVE_NUM_POINTS, self.decoder_hidden_size * 2)
        self.reference_points_head = nn.Linear(self.decoder_hidden_size, 2)
        nn.init.xavier_uniform_(self.reference_points_head.weight, gain=0.1)
        nn.init.zeros_(self.reference_points_head.bias)
        self.stages = nn.ModuleList(
            SparseLDRefinementStage(self.decoder_hidden_size, num_heads, ffn_dim, dropout)
            for _ in range(num_stages)
        )

    def forward(
        self,
        query_hidden: Tensor,
        *,
        scene_hidden: Tensor,
        scene_attention_mask: Tensor | None = None,
    ) -> dict[str, Tensor | tuple[dict[str, Tensor], ...]]:
        """Decode LD vectors.

        Args:
            query_hidden: ``(B, 64, llm_hidden_size)`` LLM hidden states at the
                LD query positions.
            scene_hidden: ``(B, S, llm_hidden_size)`` scene-token memory.
            scene_attention_mask: optional ``(B, S)`` bool mask, ``True`` for
                tokens to keep.

        Returns:
            ``class_logits`` ``(B, 64, 5)``, ``valid_logits`` ``(B, 64)``,
            ``points`` ``(B, 64, 64, 2)`` in metres, plus ``stages`` with the
            per-stage native-resolution predictions while training.
        """
        expected = (self.NUM_QUERIES, self.llm_hidden_size)
        if query_hidden.ndim != 3 or tuple(query_hidden.shape[1:]) != expected:
            raise ValueError(
                f"`query_hidden` must have shape (B, {expected[0]}, {expected[1]}), "
                f"got {tuple(query_hidden.shape)}."
            )
        if (
            scene_hidden.ndim != 3
            or scene_hidden.shape[0] != query_hidden.shape[0]
            or scene_hidden.shape[2] != self.llm_hidden_size
            or scene_hidden.shape[1] <= 0
        ):
            raise ValueError("`scene_hidden` must have shape (B, S, llm_hidden_size) with S > 0.")
        if scene_attention_mask is not None:
            if tuple(scene_attention_mask.shape) != tuple(scene_hidden.shape[:2]):
                raise ValueError("`scene_attention_mask` must have shape (B, S).")
            if scene_attention_mask.dtype != torch.bool:
                raise ValueError("`scene_attention_mask` must have dtype bool.")
            if not bool(scene_attention_mask.any(dim=1).all()):
                raise ValueError(
                    "`scene_attention_mask` must keep at least one scene token per sample."
                )

        batch_size = query_hidden.shape[0]
        vector_hidden = self.input_proj(query_hidden)
        projected_scene = self.input_proj(scene_hidden).to(dtype=vector_hidden.dtype)
        instance_position, learned_instance_content = self.instance_embedding.weight.to(
            dtype=vector_hidden.dtype
        ).split(self.decoder_hidden_size, dim=-1)
        point_position, point_content = self.point_embedding.weight.to(
            dtype=vector_hidden.dtype
        ).split(self.decoder_hidden_size, dim=-1)
        instance_position = instance_position[None].expand(batch_size, -1, -1)
        point_position = point_position[None].expand(batch_size, -1, -1)
        learned_instance_content = learned_instance_content[None].expand(batch_size, -1, -1)
        point_content = point_content[None].expand(batch_size, -1, -1)
        instance_content = vector_hidden + learned_instance_content
        hidden = instance_content[:, :, None] + point_content[:, None]
        query_position = instance_position[:, :, None] + point_position[:, None]
        reference_points = torch.sigmoid(self.reference_points_head(query_position).float())
        scene_key_padding_mask = (
            None
            if scene_attention_mask is None
            else ~scene_attention_mask.to(device=vector_hidden.device)
        )

        stage_predictions: list[dict[str, Tensor]] = []
        for stage in self.stages:
            hidden, prediction = stage(
                hidden,
                scene_hidden=projected_scene,
                scene_key_padding_mask=scene_key_padding_mask,
                instance_content=instance_content,
                instance_position=instance_position,
                point_position=point_position,
                reference_points=reference_points,
            )
            stage_predictions.append(prediction)
            reference_points = prediction["normalized_points"].detach()

        final_native = stage_predictions[-1]
        final: dict[str, Tensor | tuple[dict[str, Tensor], ...]] = {
            "valid_logits": final_native["valid_logits"],
            "class_logits": final_native["class_logits"],
            "points": interpolate_polyline_points(final_native["points"], count=self.NUM_POINTS),
        }
        if self.training:
            final["stages"] = tuple(stage_predictions)
        return final


__all__ = ["SparseLDQueryDecoder", "SparseLDRefinementStage"]
