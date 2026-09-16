"""SeqMVModel with learnable query tokens + Action Decoder head.

Architecture (replacing the merged-attention action expert + flow matching):

    Prefix path (FlexDrive):  pixel_values --> Qwen Vision --> Flex pipeline --> scene tokens
                              input_ids    --> embed_tokens --> text embeddings
                              scene tokens replace image placeholders in text embeddings

    Query injection:          ``num_queries`` learnable embeddings (+ optional
                              navi conditioning and lane-detection tokens) are
                              concatenated AFTER the prefix to form the LLM
                              input sequence:

                                inputs_embeds = [ prefix_embeds | navi | ld | queries ]

                              Action stays last, so under causal attention the
                              action queries can read the LD queries but the LD
                              queries never read action.

                              The LLM (multimodal Qwen text decoder) is run
                              once with these embeddings under standard causal
                              attention.  Each query position thus aggregates
                              information from the entire scene + history
                              prefix via the LLM's attention stack.

    Action Decoder head:      The last ``num_queries`` hidden states are
                              extracted and passed through a small Transformer
                              Encoder (bidirectional self-attention across
                              queries) followed by an MLP regressor that
                              predicts, per waypoint, the (mean, log_sigma) of
                              the (acceleration, curvature) distribution
                              (matching the "pred a/w mean/sigma" block in the
                              reference diagram).

Training loss:                Gaussian NLL on the predicted distribution when
                              ``predict_distribution=True`` (default), or
                              Smooth L1 / MSE on the mean alone otherwise.

This module deliberately does NOT depend on the flow-matching action expert
code path; both can co-exist in the codebase but only one is active per
config (``action.use_action_expert`` vs ``query_head.use_query_head``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from .action_expert import posemb_sincos
from .configs import SeqMVModelConfig
from .flex.builder import build_flex_stack
from .flex.pipeline import QwenFlexPipelineOutputs
from .centerline_attraction_loss import compute_centerline_attraction_loss
from .integrated_xy_loss import (
    UnicycleToXYIntegrator,
    compute_integrated_xy_loss,
)
from .perception.ld import SparseLDQueryDecoder, compute_ld_loss
from .qwen_backbone import (
    get_apply_rotary_for,
    get_backbone_family,
    get_text_decoder,
    get_vision_target,
    is_full_attention,
    project_qkv_for_layer,
)
from .qwen_vl.vision import patch_get_image_features, patch_rope_index_ignore_vision_grids
from .section_timing import (
    SECTION_ACTION_DECODER_HEAD,
    SECTION_LLM_BACKBONE,
    SeqMVSectionTimingRecorder,
)


def _collect_prope_inputs(
    prope_K: torch.Tensor | None,
    prope_R: torch.Tensor | None,
    prope_t: torch.Tensor | None,
    prope_src_wh: torch.Tensor | None,
) -> dict[str, torch.Tensor] | None:
    """Bundle per-batch PRoPE collator outputs into the dict the pipeline expects."""
    if prope_K is None or prope_R is None or prope_t is None or prope_src_wh is None:
        return None
    return {
        "prope_K": prope_K,
        "prope_R": prope_R,
        "prope_t": prope_t,
        "prope_src_wh": prope_src_wh,
    }


# ---------------------------------------------------------------------------
# Action Decoder head (transformer encoder + MLP regressor)
# ---------------------------------------------------------------------------


class ActionDecoderHead(nn.Module):
    """Decode per-query LLM hidden states into per-waypoint action predictions.

    Pipeline (matching the reference diagram, top → bottom):

        [Q] LLM-out (B, num_queries, llm_hidden)
           → optional Linear projection   → (B, num_queries, decoder_hidden)
           → + learnable position embedding
           → Transformer Encoder (bidirectional self-attention)
           → MLP                          → (B, chunk_size, out_dim)

    where ``out_dim`` is ``2 * action_dim`` when distributional (mean +
    log_sigma) or ``action_dim`` for point estimates.
    """

    def __init__(
        self,
        *,
        llm_hidden_size: int,
        decoder_hidden_size: int,
        num_queries: int,
        chunk_size: int,
        action_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        mlp_hidden_dims: tuple[int, ...],
        predict_distribution: bool,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.predict_distribution = bool(predict_distribution)

        self.in_proj = (
            nn.Identity()
            if int(llm_hidden_size) == int(decoder_hidden_size)
            else nn.Linear(int(llm_hidden_size), int(decoder_hidden_size))
        )

        # Learnable positional embedding over query positions (within the
        # decoder stack only -- the LLM still sees its own RoPE positions).
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_queries, int(decoder_hidden_size)) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(decoder_hidden_size),
            nhead=int(num_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=int(num_layers)
        )
        self.encoder_norm = nn.LayerNorm(int(decoder_hidden_size))

        # If chunk_size != num_queries, project the per-query output into a
        # per-waypoint sequence via a linear remap on the position dim.  In
        # the default 1:1 case this is a no-op.
        self.position_remap = None
        if int(chunk_size) != int(num_queries):
            self.position_remap = nn.Linear(int(num_queries), int(chunk_size))

        # MLP regressor: decoder_hidden -> ... -> out_dim (per waypoint)
        out_dim = (2 if self.predict_distribution else 1) * int(action_dim)
        layers: list[nn.Module] = []
        prev = int(decoder_hidden_size)
        for h in mlp_hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.SiLU())
            prev = int(h)
        layers.append(nn.Linear(prev, out_dim))
        self.mlp = nn.Sequential(*layers)

        # Zero-init the final regressor weight so the model starts near
        # zero-mean / log_sigma=0 (sigma=1) and gradient signals are well
        # scaled at the start of training.
        last_lin = self.mlp[-1]
        if isinstance(last_lin, nn.Linear):
            nn.init.zeros_(last_lin.weight)
            nn.init.zeros_(last_lin.bias)

    def forward(self, query_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the decoder head.

        Args:
            query_hidden: (B, num_queries, llm_hidden_size) LLM hidden states
                at the query positions.

        Returns:
            Dict with at least ``mean`` of shape (B, chunk_size, action_dim).
            When ``predict_distribution=True`` also includes ``log_sigma`` of
            the same shape.
        """
        x = self.in_proj(query_hidden)
        x = x + self.pos_embed.to(dtype=x.dtype, device=x.device)
        x = self.encoder(x)
        x = self.encoder_norm(x)

        if self.position_remap is not None:
            # x: (B, num_queries, D) → (B, chunk_size, D)
            x = x.transpose(1, 2)
            x = self.position_remap(x)
            x = x.transpose(1, 2)

        out = self.mlp(x)  # (B, chunk_size, out_dim)
        if self.predict_distribution:
            mean, log_sigma = out.split(self.action_dim, dim=-1)
            return {"mean": mean, "log_sigma": log_sigma}
        return {"mean": out}


class TlVisCrossAttention(nn.Module):
    """Pure cross-attn: Q=tl_queries, K/V=raw vision tokens. No query self-attn."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        kv_dim: int | None = None,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        kv_in = int(kv_dim) if kv_dim else self.hidden_size
        self.kv_proj = (
            nn.Identity()
            if kv_in == self.hidden_size
            else nn.Linear(kv_in, self.hidden_size, bias=False)
        )
        self.layers = nn.ModuleList()
        for _ in range(max(1, int(num_layers))):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(self.hidden_size),
                        "norm_kv": nn.LayerNorm(self.hidden_size),
                        "attn": nn.MultiheadAttention(
                            embed_dim=self.hidden_size,
                            num_heads=int(num_heads),
                            dropout=float(dropout),
                            batch_first=True,
                        ),
                        "norm_ffn": nn.LayerNorm(self.hidden_size),
                        "ffn": nn.Sequential(
                            nn.Linear(self.hidden_size, self.hidden_size * ffn_mult),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(self.hidden_size * ffn_mult, self.hidden_size),
                            nn.Dropout(dropout),
                        ),
                    }
                )
            )

    def forward(
        self,
        tl_queries: torch.Tensor,  # (B, Q, D)
        vis_tokens: torch.Tensor,  # (B, N, Dv)
        vis_key_padding_mask: torch.Tensor | None = None,  # (B, N) True=pad
    ) -> torch.Tensor:
        x = tl_queries
        kv = self.kv_proj(vis_tokens)
        for layer in self.layers:
            q = layer["norm_q"](x)
            k = layer["norm_kv"](kv)
            attn_out, _ = layer["attn"](
                query=q, key=k, value=k,
                key_padding_mask=vis_key_padding_mask,
                need_weights=False,
            )
            x = x + attn_out
            x = x + layer["ffn"](layer["norm_ffn"](x))
        return x


def select_vis_tokens_by_cam_time(
    embeds_list: list[torch.Tensor],
    mv_camera_ids: torch.Tensor,
    mv_timesteps: torch.Tensor,
    *,
    batch_size: int,
    camera_ids: tuple[int, ...],
    timestep: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to (B, N_max, D) + bool pad mask (True=pad). Frame-major / view-minor."""
    M = len(embeds_list)
    if batch_size <= 0 or M % batch_size != 0:
        raise ValueError(f"embeds_list={M} not divisible by batch_size={batch_size}")
    n_per = M // batch_size
    cam = mv_camera_ids.view(-1)
    ts = mv_timesteps.view(-1)
    want = {int(c) for c in camera_ids}

    chunks: list[torch.Tensor] = []
    for b in range(batch_size):
        base = b * n_per
        cams_b, ts_b = cam[base : base + n_per], ts[base : base + n_per]
        t_tgt = int(ts_b.max().item()) if int(timestep) < 0 else int(timestep)
        parts = [
            embeds_list[base + i]
            for i in range(n_per)
            if int(cams_b[i]) in want and int(ts_b[i]) == t_tgt
        ]
        if not parts:
            raise RuntimeError(
                f"no vis tokens batch={b} cameras={camera_ids} timestep={t_tgt}"
            )
        chunks.append(torch.cat(parts, dim=0))

    D = chunks[0].shape[-1]
    n_max = max(c.shape[0] for c in chunks)
    device, dtype = chunks[0].device, chunks[0].dtype
    out = torch.zeros(batch_size, n_max, D, device=device, dtype=dtype)
    pad = torch.ones(batch_size, n_max, dtype=torch.bool, device=device)
    for b, c in enumerate(chunks):
        n = c.shape[0]
        out[b, :n] = c
        pad[b, :n] = False
    return out, pad


# ---------------------------------------------------------------------------
# Top-level SeqMV model with query-token action head
# ---------------------------------------------------------------------------


class SeqMVModelWithQueryHead(nn.Module):
    """SeqMVModel that predicts actions from learnable query tokens.

    The vision encoder, flex pipeline, and LLM backbone match SeqMVModel /
    SeqMVModelWithActionExpert so that FlexDrive checkpoints stay loadable;
    the action expert + flow matching pieces are replaced by:

      * ``self.action_queries``   -- (1, num_queries, llm_hidden) parameter
      * (optional) navi tokens    -- ``goal_embed`` + ``dist_proj``
      * ``self.action_decoder``   -- ActionDecoderHead

    The training forward computes Gaussian NLL on the predicted action
    distribution; inference returns the mean predictions.
    """

    def __init__(
        self,
        processor: Any,
        cfg: SeqMVModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        qh_cfg = cfg.query_head
        self.if_parra_tl = bool(qh_cfg.if_parra_tl)
        self.tl_num_queries = int(qh_cfg.tl_num_queries)
        self.tl_num_classes = int(qh_cfg.tl_num_classes)
        self.tl_loss_weight = float(qh_cfg.tl_loss_weight)
        self.tl_vis_cross_attn = bool(getattr(qh_cfg, "tl_vis_cross_attn", False))
        self.tl_vis_camera_ids = tuple(
            int(x) for x in getattr(qh_cfg, "tl_vis_camera_ids", (0, 1))
        )
        self.tl_vis_timestep = int(getattr(qh_cfg, "tl_vis_timestep", -1))
        self._last_vision_image_embeds = None
        self._last_vision_grid_thw = None

        if str(self.cfg.scene.mv_scene_inject_mode) != "scene_only":
            raise ValueError(
                f"SeqMVModelWithQueryHead only supports scene_only, "
                f"got {self.cfg.scene.mv_scene_inject_mode!r}"
            )
        if not bool(qh_cfg.use_query_head):
            raise ValueError(
                "SeqMVModelWithQueryHead requires query_head.use_query_head=True"
            )

        # ---- Qwen multimodal backbone ----
        init_kwargs = dict(cfg.qwen.init_kwargs or {})
        if cfg.qwen.hf_config is not None:
            init_kwargs.pop("config", None)
            self.qwen = AutoModelForImageTextToText.from_pretrained(
                cfg.qwen.model_name_or_path,
                config=cfg.qwen.hf_config,
                **init_kwargs,
            )
        else:
            self.qwen = AutoModelForImageTextToText.from_pretrained(
                cfg.qwen.model_name_or_path, **init_kwargs
            )

        if cfg.qwen.device is not None and init_kwargs.get("device_map", None) is None:
            self.qwen = self.qwen.to(cfg.qwen.device)

        if cfg.qwen.freeze_qwen:
            for p in self.qwen.parameters():
                p.requires_grad = False

        self.processor = processor
        self.hidden_size = int(
            getattr(self.qwen.config, "hidden_size", None)
            or self.qwen.config.text_config.hidden_size
        )

        self._backbone_family = get_backbone_family(self.qwen)
        self._text_decoder = get_text_decoder(self.qwen)
        self._vision_target = get_vision_target(self.qwen)
        self._apply_rotary_pos_emb = get_apply_rotary_for(self.qwen)

        # ---- Flex pipeline (same as SeqMVModel) ----
        flex = build_flex_stack(qwen=self.qwen, processor=self.processor, cfg=cfg)
        self.flex_pipeline = flex.pipeline
        self.use_geometric_adapter = bool(flex.use_geometric_adapter)
        self._last_flex: QwenFlexPipelineOutputs | None = None

        # query_only_mode: freeze flex pipeline so only the query head + queries train
        if qh_cfg.query_only_mode:
            for p in self.flex_pipeline.parameters():
                p.requires_grad = False
            if bool(qh_cfg.query_only_train_flex_scene_encoder):
                enc = getattr(self.flex_pipeline, "scene_encoder", None)
                if enc is not None:
                    for p in enc.parameters():
                        p.requires_grad = True

        # ---- Query tokens ----
        self.num_queries = int(qh_cfg.num_queries)
        self.chunk_size = int(qh_cfg.chunk_size)
        self.action_dim = int(qh_cfg.action_dim)
        self.predict_distribution = bool(qh_cfg.predict_distribution)
        self.log_sigma_min = float(qh_cfg.log_sigma_min)
        self.log_sigma_max = float(qh_cfg.log_sigma_max)
        self.nll_data_weight = float(qh_cfg.nll_data_weight)
        self.point_loss_type = str(qh_cfg.point_loss_type).lower()
        self.smooth_l1_beta = float(qh_cfg.smooth_l1_beta)
        self.use_integrated_xy_loss = bool(qh_cfg.use_integrated_xy_loss)
        self.integrated_xy_loss_weight = float(qh_cfg.integrated_xy_loss_weight)
        if self.integrated_xy_loss_weight < 0:
            raise ValueError(
                "query_head.integrated_xy_loss_weight must be non-negative, "
                f"got {self.integrated_xy_loss_weight}"
            )
        self.use_centerline_attraction_loss = bool(
            qh_cfg.use_centerline_attraction_loss
        )
        self.centerline_attraction_loss_weight = float(
            qh_cfg.centerline_attraction_loss_weight
        )
        self.centerline_gate_m = float(qh_cfg.centerline_gate_m)
        if self.centerline_attraction_loss_weight < 0:
            raise ValueError(
                "query_head.centerline_attraction_loss_weight must be "
                f"non-negative, got {self.centerline_attraction_loss_weight}"
            )
        if self.centerline_gate_m < 0:
            raise ValueError(
                "query_head.centerline_gate_m must be non-negative, "
                f"got {self.centerline_gate_m}"
            )
        self.integrated_xy_integrator: UnicycleToXYIntegrator | None = None
        needs_xy_integrator = (
            self.use_integrated_xy_loss or self.use_centerline_attraction_loss
        )
        if needs_xy_integrator:
            if self.action_dim != 2:
                raise ValueError(
                    "Integrated XY / centerline attraction loss requires "
                    f"query_head.action_dim=2, got {self.action_dim}"
                )
            action_config_json = qh_cfg.integrated_xy_action_config_json
            if not action_config_json:
                raise ValueError(
                    "Integrated XY / centerline attraction loss requires the "
                    "top-level alpamayo_config_json setting"
                )
            self.integrated_xy_integrator = (
                UnicycleToXYIntegrator.from_alpamayo_config_json(
                    action_config_json
                )
            )
            if self.integrated_xy_integrator.n_waypoints != self.chunk_size:
                raise ValueError(
                    "Integrated XY action-space waypoint count must match "
                    f"query_head.chunk_size: "
                    f"{self.integrated_xy_integrator.n_waypoints} != "
                    f"{self.chunk_size}"
                )
        self.head_fp16 = bool(getattr(qh_cfg, "fp16", False))
        # ``fp16`` takes precedence over ``bf16`` so the yaml only needs to
        # flip a single switch when moving from bf16 to fp16 finetuning.
        self.head_bf16 = bool(qh_cfg.bf16) and not self.head_fp16

        # Standard normal init for queries; small variance keeps initial
        # logits in a reasonable range for the LLM.
        self.action_queries = nn.Parameter(
            torch.randn(1, self.num_queries, self.hidden_size) * 0.02
        )

        if self.if_parra_tl:
            self.tl_queries = nn.Parameter(
                torch.randn(1, self.tl_num_queries, self.hidden_size) * 0.02
            )
            self.tl_classifier = nn.Linear(self.hidden_size, self.tl_num_classes)
            if self.tl_vis_cross_attn:
                kv_dim = int(getattr(qh_cfg, "tl_vis_kv_dim", 0)) or None
                self.tl_vis_attn = TlVisCrossAttention(
                    hidden_size=self.hidden_size,
                    num_heads=int(getattr(qh_cfg, "tl_vis_cross_attn_heads", 8)),
                    num_layers=int(getattr(qh_cfg, "tl_vis_cross_attn_layers", 1)),
                    dropout=float(getattr(qh_cfg, "tl_vis_cross_attn_dropout", 0.0)),
                    kv_dim=kv_dim,
                )

        # ---- Navigation conditioning (optional) ----
        self.use_navi_conditioning = bool(qh_cfg.use_navi_conditioning)
        if self.use_navi_conditioning:
            navi_goal_cats = int(qh_cfg.navi_goal_num_categories)
            self.navi_goal_embed = nn.Embedding(navi_goal_cats, self.hidden_size)
            self.navi_dist_proj = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            self.navi_dist_min = float(qh_cfg.navi_dist_min)
            self.navi_dist_max = float(qh_cfg.navi_dist_max)

        # ---- Decoder head ----
        decoder_hidden = (
            int(qh_cfg.decoder_hidden_size)
            if int(qh_cfg.decoder_hidden_size) > 0
            else self.hidden_size
        )
        self.action_decoder = ActionDecoderHead(
            llm_hidden_size=self.hidden_size,
            decoder_hidden_size=decoder_hidden,
            num_queries=self.num_queries,
            chunk_size=self.chunk_size,
            action_dim=self.action_dim,
            num_layers=int(qh_cfg.decoder_num_layers),
            num_heads=int(qh_cfg.decoder_num_heads),
            ffn_dim=int(qh_cfg.decoder_ffn_dim),
            dropout=float(qh_cfg.decoder_dropout),
            mlp_hidden_dims=tuple(int(h) for h in qh_cfg.mlp_hidden_dims),
            predict_distribution=self.predict_distribution,
        )

        # ---- Lane-detection head (optional) ----
        # LD queries sit immediately before the action queries in the LLM tail,
        # so causal attention lets action read LD but never the reverse.
        ld_cfg = cfg.ld_head
        self.use_ld_head = bool(ld_cfg.use_ld_head)
        self.ld_num_queries = int(ld_cfg.num_queries) if self.use_ld_head else 0
        if self.use_ld_head:
            if getattr(self.flex_pipeline, "scene_encoder", None) is None:
                raise ValueError(
                    "ld_head.use_ld_head=True requires the flex scene encoder; the LD "
                    "decoder cross-attends to its scene tokens."
                )
            self.ld_loss_weight = float(ld_cfg.loss_weight)
            if self.ld_loss_weight < 0:
                raise ValueError(
                    f"ld_head.loss_weight must be non-negative, got {self.ld_loss_weight}"
                )
            self.ld_class_weight = float(ld_cfg.class_weight)
            self.ld_point_weight = float(ld_cfg.point_weight)
            self.ld_direction_weight = float(ld_cfg.direction_weight)
            self.ld_queries = nn.Parameter(
                torch.randn(1, self.ld_num_queries, self.hidden_size) * 0.02
            )
            self.ld_decoder = SparseLDQueryDecoder(
                llm_hidden_size=self.hidden_size,
                decoder_hidden_size=(
                    int(ld_cfg.decoder_hidden_size)
                    if int(ld_cfg.decoder_hidden_size) > 0
                    else self.hidden_size
                ),
                num_stages=int(ld_cfg.num_stages),
                num_heads=int(ld_cfg.decoder_num_heads),
                ffn_dim=int(ld_cfg.decoder_ffn_dim),
                dropout=float(ld_cfg.decoder_dropout),
            )
            if self.ld_decoder.NUM_QUERIES != self.ld_num_queries:
                raise ValueError(
                    "ld_head.num_queries must equal the LD suffix contract "
                    f"({self.ld_decoder.NUM_QUERIES}), got {self.ld_num_queries}"
                )
            self._last_ld_components: dict[str, float] = {}
            self._last_ld_matched_count = 0

        # ---- Per-waypoint loss weighting (boost near horizons) ----
        self.use_temporal_weighting = bool(qh_cfg.use_temporal_weighting)
        if self.use_temporal_weighting:
            near_sec = float(qh_cfg.temporal_weight_near_sec)
            near_scale = float(qh_cfg.temporal_weight_near_scale)
            far_scale = float(qh_cfg.temporal_weight_far_scale)
            dt_wp = 0.1
            near_steps = int(near_sec / dt_wp)
            tw = torch.ones(self.chunk_size)
            tw[:near_steps] = near_scale
            tw[near_steps:] = far_scale
            tw = tw / tw.mean()
            self.register_buffer("temporal_weights", tw)  # (chunk_size,)

        self.image_token_id = self.flex_pipeline.image_token_id

        self.section_timing = SeqMVSectionTimingRecorder()

        torch.set_float32_matmul_precision("high")

    # ------------------------------------------------------------------
    # Prefix builder (same scene-only logic as SeqMVModelWithActionExpert)
    # ------------------------------------------------------------------

    def _build_prefix_embeds(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        mv_camera_ids: torch.Tensor | None,
        mv_timesteps: torch.Tensor | None,
        geo_meta: Any | None,
        prope_inputs: dict[str, torch.Tensor] | None = None,
        zero_scene_tokens: bool = False,
    ) -> torch.Tensor:
        """Run vision tower + flex pipeline; return prefix embeddings.

        Returns:
            hidden_states: (B, L_prefix, D) text embeddings with scene tokens
                scattered into the image-pad placeholder positions.
        """
        device = input_ids.device
        target = self._vision_target

        hidden_states = self.qwen.get_input_embeddings()(input_ids)  # (B, L, D)

        if pixel_values is not None and image_grid_thw is not None:
            self._last_flex = None
            return_prefix = bool(
                getattr(self.flex_pipeline, "scene_encoder", None) is not None
            )

            def _postprocess(*, image_embeds, image_grid_thw, **_):
                self._last_vision_image_embeds = image_embeds
                self._last_vision_grid_thw = image_grid_thw
                flex_out = self.flex_pipeline.apply(
                    image_embeds=image_embeds,
                    image_grid_thw=image_grid_thw,
                    input_ids=input_ids,
                    mv_camera_ids=mv_camera_ids,
                    mv_timesteps=mv_timesteps,
                    geo_meta=geo_meta,
                    device=device,
                    return_prefix=return_prefix,
                    prope_inputs=prope_inputs,
                )
                self._last_flex = flex_out
                return flex_out.image_embeds, None

            with patch_get_image_features(
                target=target,
                postprocess=_postprocess,
                require_image_grid_thw=True,
                section_recorder=self.section_timing,
            ), patch_rope_index_ignore_vision_grids(target=target):
                patched_out = target.get_image_features(pixel_values, image_grid_thw)

            if isinstance(patched_out, (list, tuple)) and len(patched_out) == 2:
                scene_embeds = patched_out[0]
            else:
                scene_embeds = patched_out
            pooled = getattr(scene_embeds, "pooler_output", None)
            if pooled is not None:
                scene_embeds = pooled
            elif hasattr(scene_embeds, "last_hidden_state"):
                scene_embeds = scene_embeds.last_hidden_state

            if isinstance(scene_embeds, (list, tuple)):
                scene_embeds_flat = torch.cat(
                    [s.to(hidden_states.dtype) for s in scene_embeds], dim=0
                )
            else:
                scene_embeds_flat = scene_embeds.to(hidden_states.dtype)

            image_mask = input_ids == self.image_token_id
            n_image_tokens = image_mask.sum().item()
            n_scene_features = scene_embeds_flat.shape[0]
            if n_image_tokens != n_scene_features:
                raise ValueError(
                    f"Image-pad token count ({n_image_tokens}) != scene feature "
                    f"count ({n_scene_features}). Ensure FlexSceneOnlyPlaceholderCollator "
                    f"has rewritten input_ids so that #image_pad == scene_tokens_per_sample."
                )

            image_mask_3d = image_mask.unsqueeze(-1).expand_as(hidden_states)
            hidden_states = hidden_states.masked_scatter(
                image_mask_3d, scene_embeds_flat
            )

            # Ablation: zero the scene-token positions. Done as a post-scatter
            # masked_fill (instead of zeroing the scatter source) so the scatter
            # path stays byte-for-byte identical to the non-ablation case and we
            # avoid introducing a torch.zeros_like node that the TurboX/PPU graph
            # would fall back to host execution for.
            if zero_scene_tokens:
                hidden_states = hidden_states.masked_fill(image_mask_3d, 0.0)

        return hidden_states

    # ------------------------------------------------------------------
    # Navigation tokens (optional)
    # ------------------------------------------------------------------

    def _build_navi_tokens(
        self,
        navi_goal: torch.LongTensor | None,
        navi_dist: torch.FloatTensor | None,
        ref_dtype: torch.dtype,
        ref_device: torch.device,
        batch_size: int,
    ) -> torch.Tensor | None:
        """Build (B, 2, D) navi tokens from goal_category + distance_remain.

        Returns ``None`` when navi conditioning is disabled or the inputs are
        not provided.
        """
        if not self.use_navi_conditioning:
            return None
        if navi_goal is None or navi_dist is None:
            return None
        goal_tok = self.navi_goal_embed(navi_goal.to(ref_device))  # (B, D)
        dist_norm = (navi_dist.to(ref_device) - self.navi_dist_min) / max(
            self.navi_dist_max - self.navi_dist_min, 1.0
        )
        dist_emb = posemb_sincos(
            dist_norm, self.hidden_size, min_period=4e-3, max_period=4.0
        ).to(dtype=ref_dtype)
        dist_tok = self.navi_dist_proj(dist_emb)  # (B, D)
        navi_tokens = torch.stack(
            [goal_tok.to(ref_dtype), dist_tok.to(ref_dtype)], dim=1
        )  # (B, 2, D)
        return navi_tokens

    # ------------------------------------------------------------------
    # LLM forward with combined inputs_embeds
    # ------------------------------------------------------------------

    def _run_text_decoder(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Call the multimodal Qwen text decoder on pre-built embeddings.

        Uses 1D position ids (cumsum of the 2D padding mask) so that the LLM's
        rotary embedding sees a contiguous range over the prefix + queries.
        This works for both Qwen3 / Qwen3-VL (full attention) and Qwen3.5
        (hybrid linear/full) backbones because the text decoder applies its
        own causal + padding masking internally when only a 2D attention
        mask is provided.

        Returns:
            (B, T, D) last hidden state of the text decoder.
        """
        # 1D positions (text-only path; matches patch_rope_index_ignore_vision_grids
        # behavior used elsewhere in this module).
        position_ids = torch.cumsum(attention_mask_2d.long(), dim=1) - 1
        position_ids = position_ids.clamp(min=0)

        with self.section_timing.forward_region(SECTION_LLM_BACKBONE):
            outputs = self._text_decoder(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask_2d,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
        return self.section_timing.mark_after_section(
            outputs.last_hidden_state,
            SECTION_LLM_BACKBONE,
        )

    def _position_ids_from_mask(
        self, attention_mask_2d: torch.Tensor
    ) -> torch.Tensor:
        position_ids = torch.cumsum(attention_mask_2d.long(), dim=1) - 1
        return position_ids.clamp(min=0)

    def _full_attention_layer_indices(self) -> list[int]:
        layers = self._text_decoder.layers
        return [i for i, layer in enumerate(layers) if is_full_attention(layer)]

    def _select_attention_layer_indices(self, layer_mode: str) -> list[int]:
        """Pick which full-attention layers to use for query→prefix maps."""
        full_indices = self._full_attention_layer_indices()
        if not full_indices:
            return []
        mode = str(layer_mode or "last_full").strip().lower()
        if mode in ("all", "all_full"):
            return full_indices
        if mode in ("last", "last_full"):
            return [full_indices[-1]]
        if mode.startswith("last") and mode.endswith("_full"):
            try:
                n = int(mode[4:-5])
            except ValueError:
                n = 1
            return full_indices[-max(1, n) :]
        if mode.startswith("last") and mode[4:].isdigit():
            return full_indices[-max(1, int(mode[4:])) :]
        return [full_indices[-1]]

    @torch.no_grad()
    def _compute_query_to_prefix_attention(
        self,
        *,
        inputs_embeds: torch.Tensor,
        prefix_attention_mask: torch.Tensor,
        prefix_len: int,
        navi_len: int,
        tl_len: int = 0,
        ld_len: int = 0,
        layer_mode: str = "last_full",
        hidden_states: tuple[torch.Tensor, ...] | None = None,
        full_mask_2d: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute query→prefix attention without materializing full (T×T) maps.

        Only ``full_attention`` backbone layers are used (Qwen3.5 linear-attn
        layers are skipped).  Returns mean attention over selected layers and
        heads, shape ``(B, num_queries, prefix_len)``.

        When ``hidden_states`` is omitted, runs an extra decoder forward with
        ``output_hidden_states=True``.  Pass precomputed states to avoid a
        duplicate forward during inference.
        """
        batch_size, seq_len, _ = inputs_embeds.shape
        prefix_len = int(prefix_len)
        navi_len = int(navi_len)
        tl_len = int(tl_len)
        ld_len = int(ld_len)
        query_start = prefix_len + navi_len + tl_len + ld_len
        query_end = query_start + self.num_queries
        if query_end > seq_len:
            raise ValueError(
                f"Query block [{query_start}:{query_end}) exceeds sequence length {seq_len}."
            )

        prefix_mask = prefix_attention_mask.to(
            device=inputs_embeds.device, dtype=torch.long
        )
        if full_mask_2d is None:
            full_mask_2d = torch.cat(
                [
                    prefix_mask,
                    torch.ones(
                        batch_size,
                        navi_len + tl_len + ld_len + self.num_queries,
                        dtype=torch.long,
                        device=inputs_embeds.device,
                    ),
                ],
                dim=1,
            )
        if position_ids is None:
            position_ids = self._position_ids_from_mask(full_mask_2d)

        if hidden_states is None:
            with self.section_timing.forward_region(SECTION_LLM_BACKBONE):
                outputs = self._text_decoder(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_mask_2d,
                    position_ids=position_ids,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError(
                "Text decoder did not return hidden_states; cannot compute attention."
            )

        layer_indices = self._select_attention_layer_indices(layer_mode)
        if not layer_indices:
            raise RuntimeError(
                "No full_attention layers found in backbone; cannot compute attention."
            )

        per_layer: list[torch.Tensor] = []
        rotary_emb = self._text_decoder.rotary_emb
        key_padding = prefix_mask == 0

        for layer_idx in layer_indices:
            layer = self._text_decoder.layers[layer_idx]
            layer_input = hidden_states[layer_idx]
            prenorm = layer.input_layernorm(layer_input)
            q_dtype = layer.self_attn.q_proj.weight.dtype
            if prenorm.dtype != q_dtype:
                prenorm = prenorm.to(q_dtype)

            query_states, key_states, _, _ = project_qkv_for_layer(layer, prenorm)
            kv_groups = int(getattr(layer.self_attn, "num_key_value_groups", 1))
            if kv_groups > 1:
                key_states = repeat_kv(key_states, kv_groups)
            dummy = torch.zeros(
                batch_size,
                seq_len,
                query_states.shape[-1],
                device=query_states.device,
                dtype=query_states.dtype,
            )
            cos, sin = rotary_emb(dummy, position_ids)
            query_states, key_states = self._apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            q_query = query_states[:, :, query_start:query_end, :]
            k_prefix = key_states[:, :, :prefix_len, :]
            scores = torch.matmul(
                q_query, k_prefix.transpose(-2, -1)
            ) * layer.self_attn.scaling
            if key_padding.any():
                scores = scores.masked_fill(
                    key_padding[:, None, None, :], torch.finfo(scores.dtype).min
                )
            attn = torch.softmax(scores, dim=-1).mean(dim=1)
            per_layer.append(attn)

        stacked = torch.stack(per_layer, dim=0).mean(dim=0)
        return {
            "query_to_prefix": stacked,
            "layer_indices": torch.tensor(layer_indices, device=stacked.device),
            "prefix_len": torch.tensor([prefix_len], device=stacked.device),
            "navi_len": torch.tensor([navi_len], device=stacked.device),
            "ld_len": torch.tensor([ld_len], device=stacked.device),
            "query_start": torch.tensor([query_start], device=stacked.device),
        }

    @torch.no_grad()
    def _attention_from_layer_inputs(
        self,
        *,
        layer_inputs: dict[int, torch.Tensor],
        layer_indices: list[int],
        position_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        prefix_len: int,
        navi_len: int,
        tl_len: int = 0,
        ld_len: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Compute query→prefix attention from captured per-layer inputs.

        ``layer_inputs[i]`` is the (B, T, D) input to decoder layer ``i`` (the
        same tensor that ``output_hidden_states`` would expose as
        ``hidden_states[i]``), captured via a forward pre-hook so the decoder
        forward signature stays unchanged.
        """
        prefix_len = int(prefix_len)
        navi_len = int(navi_len)
        tl_len = int(tl_len)
        ld_len = int(ld_len)
        query_start = prefix_len + navi_len + tl_len + ld_len
        query_end = query_start + self.num_queries
        rotary_emb = self._text_decoder.rotary_emb
        key_padding = prefix_mask.to(torch.long) == 0

        per_layer: list[torch.Tensor] = []
        for li in layer_indices:
            layer = self._text_decoder.layers[li]
            layer_input = layer_inputs[li]
            batch_size, seq_len, _ = layer_input.shape
            prenorm = layer.input_layernorm(layer_input)
            q_dtype = layer.self_attn.q_proj.weight.dtype
            if prenorm.dtype != q_dtype:
                prenorm = prenorm.to(q_dtype)

            query_states, key_states, _, _ = project_qkv_for_layer(layer, prenorm)
            kv_groups = int(getattr(layer.self_attn, "num_key_value_groups", 1))
            if kv_groups > 1:
                key_states = repeat_kv(key_states, kv_groups)

            dummy = torch.zeros(
                batch_size,
                seq_len,
                query_states.shape[-1],
                device=query_states.device,
                dtype=query_states.dtype,
            )
            cos, sin = rotary_emb(dummy, position_ids)
            query_states, key_states = self._apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            q_query = query_states[:, :, query_start:query_end, :]
            k_prefix = key_states[:, :, :prefix_len, :]
            scores = torch.matmul(
                q_query, k_prefix.transpose(-2, -1)
            ) * layer.self_attn.scaling
            if key_padding.any():
                scores = scores.masked_fill(
                    key_padding[:, None, None, :], torch.finfo(scores.dtype).min
                )
            attn = torch.softmax(scores, dim=-1).mean(dim=1)
            per_layer.append(attn)

        stacked = torch.stack(per_layer, dim=0).mean(dim=0)
        return {
            "query_to_prefix": stacked,
            "layer_indices": torch.tensor(layer_indices, device=stacked.device),
            "prefix_len": torch.tensor([prefix_len], device=stacked.device),
            "navi_len": torch.tensor([navi_len], device=stacked.device),
            "ld_len": torch.tensor([ld_len], device=stacked.device),
            "query_start": torch.tensor([query_start], device=stacked.device),
        }

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        pred: dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the action prediction loss.

        Args:
            pred: dict with keys ``mean`` (and ``log_sigma`` when distributional)
                of shape (B, chunk_size, action_dim).
            target: (B, chunk_size, action_dim) ground-truth waypoints.

        Returns:
            scalar loss tensor.
        """
        mean = pred["mean"]
        target = target.to(mean.dtype)

        if self.predict_distribution:
            log_sigma = pred["log_sigma"].clamp(
                min=self.log_sigma_min, max=self.log_sigma_max
            )
            inv_var = torch.exp(-2.0 * log_sigma)
            sq_err = (mean - target).pow(2)
            # NLL = 0.5 * ((y-μ)^2 / σ^2 + 2*log σ) + const
            per_elem = self.nll_data_weight * 0.5 * sq_err * inv_var + log_sigma
        elif self.point_loss_type == "smooth_l1":
            per_elem = F.smooth_l1_loss(
                mean, target, reduction="none", beta=self.smooth_l1_beta
            )
        else:
            per_elem = (mean - target).pow(2)

        if self.use_temporal_weighting:
            tw = self.temporal_weights.to(
                device=per_elem.device, dtype=per_elem.dtype
            )
            per_elem = per_elem * tw[None, :, None]

        return per_elem.mean()

    def _compute_integrated_xy_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        speed_mps: torch.Tensor,
    ) -> torch.Tensor:
        """Compute auxiliary loss after differentiable unicycle-to-XY integration."""
        if self.integrated_xy_integrator is None:
            raise RuntimeError("Integrated XY loss is not initialized")
        temporal_weights = (
            self.temporal_weights if self.use_temporal_weighting else None
        )
        return compute_integrated_xy_loss(
            self.integrated_xy_integrator,
            pred_actions,
            target_actions,
            speed_mps,
            loss_type=self.point_loss_type,
            smooth_l1_beta=self.smooth_l1_beta,
            temporal_weights=temporal_weights,
        )

    def _compute_centerline_attraction_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        speed_mps: torch.Tensor,
        centerline_points: torch.Tensor,
        centerline_point_mask: torch.Tensor,
        centerline_available: torch.Tensor,
    ) -> torch.Tensor:
        """GT-gated pred→centerline attraction after unicycle integration."""
        if self.integrated_xy_integrator is None:
            raise RuntimeError("Centerline attraction loss is not initialized")
        pred_xy = self.integrated_xy_integrator(pred_actions, speed_mps)
        with torch.no_grad():
            gt_xy = self.integrated_xy_integrator(target_actions, speed_mps)
        return compute_centerline_attraction_loss(
            pred_xy,
            gt_xy,
            centerline_points,
            centerline_point_mask,
            centerline_available,
            gate_m=self.centerline_gate_m,
            loss_type=self.point_loss_type,
            smooth_l1_beta=self.smooth_l1_beta,
        )

    # ------------------------------------------------------------------
    # Lane detection head
    # ------------------------------------------------------------------

    def _decode_lanes(self, ld_hidden: torch.Tensor) -> dict[str, Any]:
        """Decode the LD tail hidden states against this step's scene tokens."""
        flex_out = self._last_flex
        scene_tokens = None if flex_out is None else flex_out.scene_tokens
        if scene_tokens is None:
            raise RuntimeError(
                "LD head requires scene tokens from the flex pipeline; none were "
                "produced for this batch (pixel_values / image_grid_thw missing?)."
            )
        head_dtype = next(self.ld_decoder.parameters()).dtype
        return self.ld_decoder(
            ld_hidden.to(head_dtype),
            scene_hidden=scene_tokens.to(dtype=head_dtype, device=ld_hidden.device),
        )

    def _compute_ld_loss(
        self,
        ld_prediction: dict[str, Any],
        ld_points: torch.Tensor,
        ld_point_valid: torch.Tensor,
        ld_valid: torch.Tensor,
        ld_class: torch.Tensor,
        ld_available: torch.Tensor,
    ) -> torch.Tensor:
        """Hungarian-matched, deep-supervised LD loss over all decoder stages."""
        device = ld_prediction["points"].device
        result = compute_ld_loss(
            ld_prediction,
            ld_points.to(device),
            ld_point_valid.to(device),
            ld_valid.to(device),
            ld_class.to(device),
            ld_available.to(device),
            class_weight=self.ld_class_weight,
            point_weight=self.ld_point_weight,
            direction_weight=self.ld_direction_weight,
        )
        self._last_ld_components = {
            name: float(value) for name, value in result.components.items()
        }
        self._last_ld_matched_count = result.matched_count
        return result.total


    def _enrich_tl_with_front_vis(
        self,
        tl_embeds: torch.Tensor,
        *,
        mv_camera_ids: torch.Tensor | None,
        mv_timesteps: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor:
        """Run TlVisCrossAttention on current-frame front cameras; else unused."""
        raw = self._last_vision_image_embeds
        grid = self._last_vision_grid_thw
        if raw is None or grid is None:
            raise RuntimeError("tl_vis_cross_attn=True but raw vision embeds missing")

        from .flex.pipeline.image_embedding_processor import process_image_embeddings
        from .flex.pipeline.camera_timestep_embedder import infer_camera_timestep_ids

        embeds_list = process_image_embeddings(
            image_embeds=raw,
            image_grid_thw=grid,
            merge_size=int(self.flex_pipeline.merge_size),
        )
        cam, ts = infer_camera_timestep_ids(
            embeds_list=embeds_list,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            mv_assume_ordered=bool(self.cfg.mv.mv_assume_ordered),
            mv_num_cameras=int(self.cfg.mv.mv_num_cameras),
            device=tl_embeds.device,
        )
        vis, pad = select_vis_tokens_by_cam_time(
            embeds_list, cam, ts,
            batch_size=batch_size,
            camera_ids=self.tl_vis_camera_ids,
            timestep=self.tl_vis_timestep,
        )
        vis = vis.to(device=tl_embeds.device, dtype=tl_embeds.dtype)
        return self.tl_vis_attn(tl_embeds, vis, vis_key_padding_mask=pad)

    def _compute_tl_loss(
        self,
        *,
        tl_logits: torch.Tensor,
        trafficlight_colors_list: torch.Tensor,
        trafficlight_direction_weight_list: torch.Tensor,
        trafficlight_valid_int: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Q, C = tl_logits.shape
        per = F.cross_entropy(
            tl_logits.reshape(B * Q, C),
            trafficlight_colors_list.reshape(B * Q).long(),
            reduction="none",
        ).view(B, Q)
        w = torch.ones(B, Q, device=per.device, dtype=per.dtype)
        if trafficlight_valid_int is not None:
            w = w * trafficlight_valid_int.to(
                device=per.device, dtype=per.dtype
            ).view(B, 1)
        if trafficlight_direction_weight_list is not None:
            w = w * trafficlight_direction_weight_list.to(
                device=per.device, dtype=per.dtype
            ).view(B, Q)
        return (per * w).sum() / w.sum().clamp(min=1.0)

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mv_camera_ids: torch.Tensor | None = None,
        mv_timesteps: torch.Tensor | None = None,
        geo_meta: Any | None = None,
        actions: torch.FloatTensor | None = None,
        speed_mps: torch.FloatTensor | None = None,
        navi_goal: torch.LongTensor | None = None,
        navi_dist: torch.FloatTensor | None = None,
        prope_K: torch.Tensor | None = None,
        prope_R: torch.Tensor | None = None,
        prope_t: torch.Tensor | None = None,
        prope_src_wh: torch.Tensor | None = None,
        prope_valid: torch.Tensor | None = None,
        ld_points: torch.Tensor | None = None,
        ld_point_valid: torch.Tensor | None = None,
        ld_valid: torch.Tensor | None = None,
        ld_class: torch.Tensor | None = None,
        ld_available: torch.Tensor | None = None,
        centerline_points: torch.Tensor | None = None,
        centerline_point_mask: torch.Tensor | None = None,
        centerline_available: torch.Tensor | None = None,
        trafficlight_valid_int: torch.FloatTensor | None = None,
        trafficlight_colors_list: torch.LongTensor | None = None,
        trafficlight_direction_weight_list: torch.FloatTensor | None = None,
        **kwargs,
    ) -> dict:
        if input_ids is None or attention_mask is None:
            raise ValueError(
                "SeqMVModelWithQueryHead.forward requires input_ids and attention_mask."
            )
        if actions is None:
            raise ValueError(
                "actions ground truth must be provided to SeqMVModelWithQueryHead.forward."
            )
        needs_speed = (
            self.use_integrated_xy_loss or self.use_centerline_attraction_loss
        )
        if needs_speed and speed_mps is None:
            raise ValueError(
                "speed_mps must be provided when integrated XY or centerline "
                "attraction loss is enabled"
            )
        ld_targets = (ld_points, ld_point_valid, ld_valid, ld_class, ld_available)
        if self.use_ld_head and any(target is None for target in ld_targets):
            raise ValueError(
                "ld_head.use_ld_head=True requires ld_points / ld_point_valid / "
                "ld_valid / ld_class / ld_available in the batch. Regenerate the "
                "thoru sidecars with --enable_reward_context so lanes_ego is present."
            )
        cl_targets = (
            centerline_points,
            centerline_point_mask,
            centerline_available,
        )
        if self.use_centerline_attraction_loss and any(
            target is None for target in cl_targets
        ):
            raise ValueError(
                "query_head.use_centerline_attraction_loss=True requires "
                "centerline_points / centerline_point_mask / centerline_available "
                "in the batch. Regenerate thoru sidecars with "
                "--enable_reward_context so lanes_ego centerlines are present."
            )

        self.section_timing.begin_iter()

        prope_inputs = _collect_prope_inputs(prope_K, prope_R, prope_t, prope_src_wh)

        pred = self._predict_actions(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            geo_meta=geo_meta,
            navi_goal=navi_goal,
            navi_dist=navi_dist,
            prope_inputs=prope_inputs,
        )

        loss = self._compute_loss(pred, actions)
        if self.use_integrated_xy_loss:
            assert speed_mps is not None
            integrated_xy_loss = self._compute_integrated_xy_loss(
                pred["mean"], actions, speed_mps
            )
            loss = loss + self.integrated_xy_loss_weight * integrated_xy_loss
        if self.use_centerline_attraction_loss:
            assert speed_mps is not None
            assert centerline_points is not None
            assert centerline_point_mask is not None
            assert centerline_available is not None
            cl_loss = self._compute_centerline_attraction_loss(
                pred["mean"],
                actions,
                speed_mps,
                centerline_points,
                centerline_point_mask,
                centerline_available,
            )
            loss = loss + self.centerline_attraction_loss_weight * cl_loss
        if self.use_ld_head:
            loss = loss + self.ld_loss_weight * self._compute_ld_loss(
                pred["ld"], *ld_targets
            )

        out = {"loss": loss, "logits": pred["mean"]}
        if self.if_parra_tl:
            if trafficlight_colors_list is None:
                raise ValueError(
                    "if_parra_tl=True requires trafficlight_colors_list in the batch."
                )
            loss_tl = self._compute_tl_loss(
                tl_logits=pred["tl_logits"],
                trafficlight_colors_list=trafficlight_colors_list,
                trafficlight_direction_weight_list=trafficlight_direction_weight_list,
                trafficlight_valid_int=trafficlight_valid_int,
            )
            out["loss_parra_tl"] = loss_tl
            out["tl_logits"] = pred["tl_logits"]
            out["loss"] = loss + self.tl_loss_weight * loss_tl
            # print(f"debugdebug loss_tl: {loss_tl} {loss} {self.tl_loss_weight} {out['loss']}")

        # ``logits`` is set to the predicted mean to keep parity with HF
        # Trainer expectations (preds are evaluatable downstream).
        return out

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def inference_action(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mv_camera_ids: torch.Tensor | None = None,
        mv_timesteps: torch.Tensor | None = None,
        geo_meta: Any | None = None,
        navi_goal: torch.LongTensor | None = None,
        navi_dist: torch.FloatTensor | None = None,
        diffusion_steps: int | None = None,  # unused, kept for API parity
        prope_K: torch.Tensor | None = None,
        prope_R: torch.Tensor | None = None,
        prope_t: torch.Tensor | None = None,
        prope_src_wh: torch.Tensor | None = None,
        prope_valid: torch.Tensor | None = None,
        return_attention: bool = False,
        attn_layer_mode: str = "last_full",
        zero_scene_tokens: bool = False,
        return_full: bool = False,
        **_: Any,
    ) -> (
        torch.Tensor
        | dict[str, Any]
        | tuple[torch.Tensor, dict[str, torch.Tensor]]
        | tuple[dict[str, Any], dict[str, torch.Tensor]]
    ):
        """Predict actions deterministically (mean of the predicted distribution).

        Returns:
            actions: (B, chunk_size, action_dim) predicted (accel, curvature)
                waypoints in unicycle coordinates.

            When ``return_full=True``, returns the full prediction dict from
            ``_predict_actions`` (includes ``mean`` and, if the LD head is on,
            ``ld`` with ``points`` / ``class_logits`` / ``valid_logits``).

            When ``return_attention=True``, returns ``(actions_or_full, attn_info)``
            where ``attn_info["query_to_prefix"]`` is ``(B, num_queries, prefix_len)``.
        """
        self.section_timing.begin_iter()
        prope_inputs = _collect_prope_inputs(prope_K, prope_R, prope_t, prope_src_wh)
        result = self._predict_actions(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            geo_meta=geo_meta,
            navi_goal=navi_goal,
            navi_dist=navi_dist,
            prope_inputs=prope_inputs,
            return_attention=return_attention,
            attn_layer_mode=attn_layer_mode,
            zero_scene_tokens=zero_scene_tokens,
        )
        # Integration return-payload fix: the native TL early return previously
        # discarded simultaneously computed LD outputs and attention metadata.
        # Default TL API below stays unchanged; no numerical work is repeated.
        if return_full:
            return result
        if self.if_parra_tl and return_attention:
            raise ValueError("TL attention requires return_full=True")
        if self.if_parra_tl:
            tl_logits = result.get("tl_logits", None)
            if tl_logits is None:
                raise RuntimeError("if_parra_tl=True but tl_logits missing from prediction")
            tl_pred = torch.argmax(tl_logits, dim=-1)
            return result["mean"], tl_pred
        if return_attention:
            pred, attn_info = result
            if return_full:
                return pred, attn_info
            return pred["mean"], attn_info
        if return_full:
            return result
        return result["mean"]

    # ------------------------------------------------------------------
    # Shared prediction core (training + inference)
    # ------------------------------------------------------------------

    def _predict_actions(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        mv_camera_ids: torch.Tensor | None,
        mv_timesteps: torch.Tensor | None,
        geo_meta: Any | None,
        navi_goal: torch.LongTensor | None,
        navi_dist: torch.FloatTensor | None,
        prope_inputs: dict[str, torch.Tensor] | None = None,
        return_attention: bool = False,
        attn_layer_mode: str = "last_full",
        zero_scene_tokens: bool = False,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Build LLM inputs (prefix + navi + queries), run the LLM, decode head."""
        prefix_embeds = self._build_prefix_embeds(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mv_camera_ids=mv_camera_ids,
            mv_timesteps=mv_timesteps,
            geo_meta=geo_meta,
            prope_inputs=prope_inputs,
            zero_scene_tokens=zero_scene_tokens,
        )

        if self.head_fp16:
            prefix_embeds = prefix_embeds.to(dtype=torch.float16)
        elif self.head_bf16:
            prefix_embeds = prefix_embeds.to(dtype=torch.bfloat16)

        batch_size = prefix_embeds.shape[0]
        ref_dtype = prefix_embeds.dtype
        ref_device = prefix_embeds.device

        # ---- Build query block ----
        query_embeds = self.action_queries.to(dtype=ref_dtype, device=ref_device)
        query_embeds = query_embeds.expand(batch_size, -1, -1)  # (B, Q, D)

        navi_tokens = self._build_navi_tokens(
            navi_goal=navi_goal,
            navi_dist=navi_dist,
            ref_dtype=ref_dtype,
            ref_device=ref_device,
            batch_size=batch_size,
        )

        # Tail layout: [navi? | tl? | ld? | action]. Action stays last so its
        # hidden slice and the ActionDecoderHead position embedding are
        # unchanged; LD stays immediately before action.
        tail_parts = []
        if navi_tokens is not None:
            tail_parts.append(navi_tokens)
        if self.if_parra_tl:
            tl_embeds = self.tl_queries.to(dtype=ref_dtype, device=ref_device)
            tl_embeds = tl_embeds.expand(batch_size, -1, -1)
            if self.tl_vis_cross_attn:
                tl_embeds = self._enrich_tl_with_front_vis(
                    tl_embeds,
                    mv_camera_ids=mv_camera_ids,
                    mv_timesteps=mv_timesteps,
                    batch_size=batch_size,
                )
            tail_parts.append(tl_embeds)
        if self.use_ld_head:
            tail_parts.append(
                self.ld_queries.to(dtype=ref_dtype, device=ref_device).expand(
                    batch_size, -1, -1
                )
            )
        tail_parts.append(query_embeds)
        tail_embeds = torch.cat(tail_parts, dim=1) if len(tail_parts) > 1 else query_embeds
        tail_len = tail_embeds.shape[1]

        # ---- Concatenate prefix + tail (navi + queries) ----
        inputs_embeds = torch.cat([prefix_embeds, tail_embeds], dim=1)  # (B, T, D)

        # Padding mask: prefix mask from input attention_mask; tail tokens are
        # always valid (no padding among queries / navi).
        prefix_mask = attention_mask.to(dtype=torch.long, device=ref_device)
        tail_mask = torch.ones(
            batch_size, tail_len, dtype=torch.long, device=ref_device
        )
        full_mask_2d = torch.cat([prefix_mask, tail_mask], dim=1)

        attn_info: dict[str, torch.Tensor] | None = None
        position_ids = self._position_ids_from_mask(full_mask_2d)

        if return_attention:
            layer_indices = self._select_attention_layer_indices(attn_layer_mode)
            if not layer_indices:
                raise RuntimeError(
                    "No full_attention layers found in backbone; cannot compute attention."
                )

            # Capture each target layer's *input* via forward pre-hooks. The
            # decoder forward signature stays identical to the non-viz path
            # (no output_hidden_states), so a turbox / torch.compile graph is
            # reused instead of being recompiled -- which is what caused the
            # long hang when output_hidden_states changed the call signature.
            captured: dict[int, torch.Tensor] = {}
            handles = []

            def _make_capture_hook(idx: int):
                def _hook(module, args, kwargs):
                    hs = kwargs.get("hidden_states") if kwargs else None
                    if hs is None and len(args) > 0:
                        hs = args[0]
                    if hs is not None:
                        captured[idx] = hs.detach()
                return _hook

            for li in layer_indices:
                layer = self._text_decoder.layers[li]
                handles.append(
                    layer.register_forward_pre_hook(
                        _make_capture_hook(li), with_kwargs=True
                    )
                )
            try:
                last_hidden = self._run_text_decoder(inputs_embeds, full_mask_2d)
            finally:
                for h in handles:
                    h.remove()

            if len(captured) == len(layer_indices):
                attn_info = self._attention_from_layer_inputs(
                    layer_inputs=captured,
                    layer_indices=layer_indices,
                    position_ids=position_ids,
                    prefix_mask=prefix_mask,
                    prefix_len=prefix_embeds.shape[1],
                    navi_len=navi_tokens.shape[1] if navi_tokens is not None else 0,
                    tl_len=self.tl_num_queries if self.if_parra_tl else 0,
                    ld_len=self.ld_num_queries,
                )
            else:
                # Hooks didn't fire (decoder ran as one opaque compiled graph):
                # fall back to an explicit output_hidden_states forward.
                attn_info = self._compute_query_to_prefix_attention(
                    inputs_embeds=inputs_embeds,
                    prefix_attention_mask=prefix_mask,
                    prefix_len=prefix_embeds.shape[1],
                    navi_len=navi_tokens.shape[1] if navi_tokens is not None else 0,
                    tl_len=self.tl_num_queries if self.if_parra_tl else 0,
                    ld_len=self.ld_num_queries,
                    layer_mode=attn_layer_mode,
                    full_mask_2d=full_mask_2d,
                    position_ids=position_ids,
                )
            attn_info["input_ids"] = input_ids.detach().cpu()
            attn_info["prefix_attention_mask"] = prefix_mask.detach().cpu()
        else:
            # ---- LLM forward ----
            last_hidden = self._run_text_decoder(inputs_embeds, full_mask_2d)
        # (B, T, D) — extract the last ``num_queries`` positions.
        query_hidden = last_hidden[:, -self.num_queries :, :]

        # Cast the head input to fp32 when actions are kept in fp32 (so the
        # NLL computation is numerically stable).  The head itself stays in
        # whatever dtype its parameters live in.
        head_dtype = next(self.action_decoder.parameters()).dtype
        if query_hidden.dtype != head_dtype:
            query_hidden = query_hidden.to(head_dtype)

        with self.section_timing.forward_region(SECTION_ACTION_DECODER_HEAD):
            pred = self.action_decoder(query_hidden)
        pred["mean"] = self.section_timing.mark_after_section(
            pred["mean"],
            SECTION_ACTION_DECODER_HEAD,
        )

        if self.if_parra_tl:
            # TL sits before LD (if any) and action: ... | tl | ld? | action
            after_tl = self.ld_num_queries + self.num_queries
            tl_hidden = last_hidden[
                :, -(self.tl_num_queries + after_tl) : -after_tl, :
            ]
            tl_hidden = tl_hidden.to(head_dtype)
            pred["tl_logits"] = self.tl_classifier(tl_hidden)

        if self.use_ld_head:
            # LD occupies the tail slots immediately before the action block.
            ld_hidden = last_hidden[
                :, -(self.ld_num_queries + self.num_queries) : -self.num_queries, :
            ]
            pred["ld"] = self._decode_lanes(ld_hidden)

        if return_attention:
            assert attn_info is not None
            return pred, attn_info
        return pred
