from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class QwenLoadConfig:
    """
    Config for loading Qwen3-VL.
    """

    model_name_or_path: str
    freeze_qwen: bool = True
    device: str | None = "cuda"
    init_kwargs: dict | None = None
    hf_config: Any | None = None


@dataclass(frozen=True)
class MVConfig:
    """
    Multi-view encoding config (cam/time embeddings).
    """

    use_mv_cam_time_embedding: bool = False
    mv_num_cameras: int = 6
    mv_assume_ordered: bool = True


@dataclass(frozen=True)
class SceneConfig:
    """
    Scene encoder (Flex) config (placeholder-based injection).
    """

    use_mv_scene_encoder: bool = False
    mv_num_scene_tokens: int = 64
    mv_scene_inject_mode: str = "scene_only"
    mv_flex_depth: int = 4
    mv_flex_num_heads: int = 8
    mv_flex_mlp_ratio: float = 4.0
    mv_flex_dropout: float = 0.0
    mv_flex_attn_dropout: float = 0.0
    mv_flex_norm_first: bool = True
    # Pluggable FlexSceneEncoder attention backend:
    #   "softmax" — default nn.MultiheadAttention stack
    #   "prope"   — geometry-aware PRoPE attention (also via use_prope=True)
    #   "turing"  — Turing Block pattern: [TLA]*tla_per_block + [MHA]
    mv_flex_attn_backend: str = "softmax"
    # Turing Block knobs (used only when mv_flex_attn_backend == "turing").
    # With depth=4 and tla_per_block=3 → exactly one block (3 TLA + 1 MHA).
    mv_flex_turing_tla_per_block: int = 3
    mv_flex_tla_use_output_gate: bool = True
    # ---- PRoPE (Projection-based Rotary Position Embedding) ----
    # When True the scene encoder's self-attention layers split their per-head
    # channels into a projection branch (multiplied by the per-image P = K @
    # [R|t]) and a 2D-RoPE branch (rotated by per-patch (px, py) pixel coords).
    # Requires the PRoPE collator to attach per-image (K, R, t, src_wh) to
    # the batch (see ``llamafactory_integration.prope_collator``).
    # Legacy alias for mv_flex_attn_backend="prope".
    use_prope: bool = False
    # Fraction of each head_dim assigned to the projection branch; the rest
    # is split evenly between the px / py RoPE branches.
    prope_proj_frac: float = 0.5
    # Max period used by the 2D RoPE inverse-frequency vector.
    prope_rope_max_period: float = 10000.0
    # "original" picks the rectified-pinhole fisheye block; "unfold" picks
    # the cylindrical-unfold block.  Defaults to "original" so K matches
    # the camera_scale025/*.jpg images on disk.
    prope_fisheye_type: str = "original"
    # Comma-separated list of camera names, in the order the dataset
    # interleaves them (per-timestep view order).  Defaults to the 7v
    # ordering used by pd_train_0428_7v.
    prope_view_order: str = (
        "camera_fm_wide,camera_fm_narrow,camera_lf_pinhole,camera_lb_pinhole,"
        "camera_rf_pinhole,camera_rb_pinhole,camera_bm_fisheye"
    )
    # How many timesteps each sample has (must equal n_images / n_views).
    prope_num_timesteps: int = 1


@dataclass(frozen=True)
class DepthConfig:
    """
    Depth config (depth predicted from merger tokens inside geometric_adapter).
    """

    use_geometric_adapter: bool = False
    geo_mlp_ratio: float = 4.0
    geo_dropout: float = 0.0
    # depth head type: "dpt" (DPT-based continuous depth) or "bin" (LSS-style discrete bin)
    depth_head_type: str = "bin"
    # DPT head parameters
    depth_output_dim: int = 1
    depth_activation: str = "exp"
    depth_conf_activation: str = "sigmoid"
    # Bin head parameters (for depth_head_type="bin")
    num_depth_bins: int = 112
    depth_min: float = 0.1
    depth_max: float = 60.0
    bin_mode: str = "linear"  # "linear" or "log"
    depth_features: int = 256
    depth_out_channels: list[int] | None = None
    depth_output_resolution: str = "token"
    geo_inject_mode: str = "additive_3d_pe"
    geo_point_source: str = "gt_pointmap"
    depth_target: str | None = None


@dataclass(frozen=True)
class ActionExpertConfig:
    """
    Action expert config (DM0-style flow-matching action head with merged attention).

    Default action_dim=2 and chunk_size=64 correspond to FlexDrive's trajectory
    format: 64 waypoints (6.4s at 0.1s interval), each represented as
    (acceleration, curvature/kappa) in unicycle model coordinates.
    """

    use_action_expert: bool = False
    action_config: dict | str | None = None  # Qwen3 config dict or path for action expert
    action_dim: int = 2       # (accel, curvature) per waypoint
    chunk_size: int = 64      # 64 waypoints = 6.4s at dt=0.1s
    diffusion_steps: int = 10
    bf16: bool = True
    action_only_mode: bool = False  # if True: freeze backbone, strip GPT response, only train action expert
    # If action_only_mode: still train FlexSceneEncoder (flex_pipeline.scene_encoder) for adapter tuning.
    action_only_train_flex_scene_encoder: bool = False
    # --- optimizations ---
    use_temporal_pos_embed: bool = False   # learnable positional embedding for action waypoints
    use_adaln: bool = False               # AdaLN-Zero: per-layer time conditioning (DiT-style)
    use_snr_weighting: bool = False        # min-SNR-γ loss weighting for flow matching
    snr_gamma: float = 5.0                # γ clamp value for min-SNR weighting
    ema_decay: float = 0.0                # EMA decay rate (0 = disabled)
    # If True, share a single (scale, shift, gate) modulation across all transformer
    # layers instead of learning per-layer params. Cuts the AdaLN projection weight
    # from `h × (num_layers·6·h)` down to `h × 6h` (saves ~(num_layers-1)/num_layers
    # of the AdaLN modulation params). Default False keeps previous behavior.
    adaln_share_across_layers: bool = False
    # --- temporal (waypoint-level) loss weighting ---
    use_temporal_weighting: bool = False   # per-waypoint loss weight (boost near-term)
    temporal_weight_near_sec: float = 3.0  # seconds considered "near-term" (high weight)
    temporal_weight_near_scale: float = 2.0  # weight multiplier for near-term waypoints
    temporal_weight_far_scale: float = 0.5   # weight multiplier for far-term waypoints
    # --- multi-layer MLP for action in/out projection ---
    in_proj_hidden_dims: tuple[int, ...] | None = None   # e.g. (256,) → action_dim→256→hidden
    out_proj_hidden_dims: tuple[int, ...] | None = None   # e.g. (256,) → hidden→256→action_dim
    # --- flow matching loss type: "mse" or "smooth_l1" ---
    action_loss_type: str = "mse"
    smooth_l1_beta: float = 1.0   # beta for Smooth L1 (Huber) when action_loss_type="smooth_l1"
    # --- KV cache + multi-t sampling during training ---
    train_multi_t_samples: int = 1  # >1: cache prefix KV, sample K times per prefix (requires action_only_mode)
    # --- weight initialization ---
    init_expert_from_backbone: bool = False  # copy matching weights from Qwen text decoder to action expert
    # --- navigation conditioning tokens (prepended to suffix) ---
    use_navi_conditioning: bool = False     # inject goal_category + distance_remain as 2 suffix tokens
    navi_goal_num_categories: int = 9       # embedding table size (V3 encoding: 0..8, see pd_data/data/gd_navi_info.py:GOAL_CATEGORY_GD_DICT_V3)
    navi_dist_min: float = 0.0              # distance normalization lower bound (meters)
    navi_dist_max: float = 4000.0           # distance normalization upper bound (meters)


@dataclass(frozen=True)
class CascadeExpertConfig:
    """
    Cascade (serial) action expert config.

    The cascade expert runs the backbone fully first, extracts hidden states +
    KV cache, then feeds noisy-trajectory tokens through a separate Qwen3
    text decoder using past_key_values from the backbone.

    Input projection uses PerWaypointActionInProjV2 (Fourier features + MLP).
    Output projection is a single Linear layer.
    Flow matching: Beta(1.5, 1.0) time sampling, MSE velocity loss.
    """

    use_cascade_expert: bool = False
    action_dim: int = 2
    chunk_size: int = 64
    diffusion_steps: int = 10
    freeze_flex_pipeline: bool = True
    # PerWaypointActionInProjV2 hyperparameters
    in_proj_hidden_size: int = 1024
    in_proj_num_layers: int = 4
    num_fourier_feats: int = 20
    fourier_max_freq: float = 100.0


@dataclass(frozen=True)
class QueryHeadConfig:
    """Query-token + decoder-head action config (no flow-matching).

    The model appends ``num_queries`` learnable query tokens to the
    multimodal prefix (text + scene tokens), runs the LLM once, and then
    decodes the per-query hidden state into action waypoints with a small
    Transformer encoder + MLP head.

    Default action_dim=2 and num_queries=64 correspond to FlexDrive's
    trajectory format: 64 waypoints (6.4s at 0.1s interval), each
    represented as (acceleration, curvature/kappa) in unicycle model
    coordinates.

    When ``predict_distribution=True`` (default), the head outputs both a
    mean and a log standard deviation for each (waypoint, dim) and is
    trained with a Gaussian negative log-likelihood loss; this matches the
    "pred a/w mean/sigma" block in the reference architecture diagram. When
    ``predict_distribution=False`` the head only outputs a mean and is
    trained with Smooth L1 / MSE.
    """

    use_query_head: bool = False
    # Number of learnable query tokens appended to the LLM input.
    num_queries: int = 64
    # Per-waypoint action dim (e.g. 2 = (accel, curvature)).
    action_dim: int = 2
    # Output sequence length (waypoints predicted by the head).  Defaults
    # to ``num_queries``.  Setting this smaller than ``num_queries`` lets
    # extra queries act as side-context that does not directly map to
    # waypoints, but the default 1:1 mapping is the simplest setting.
    chunk_size: int = 64
    # Decoder head: Transformer encoder layers stacked on top of the
    # per-query LLM hidden state, before the MLP regressor.
    decoder_num_layers: int = 4
    decoder_num_heads: int = 8
    decoder_ffn_dim: int = 2048
    decoder_dropout: float = 0.0
    # Decoder hidden size; defaults to LLM hidden size when 0.
    decoder_hidden_size: int = 0
    # MLP regressor after the decoder.  ``mlp_hidden_dims`` is the inner
    # widths between ``decoder_hidden_size`` and the final ``2 *
    # action_dim`` (mean+log_sigma) or ``action_dim`` (mean only) output.
    mlp_hidden_dims: tuple[int, ...] = (512, 256)
    # Distributional vs point-estimate prediction (see class docstring).
    predict_distribution: bool = True
    # Min/Max for ``log_sigma`` to keep training stable when distributional.
    log_sigma_min: float = -7.0
    log_sigma_max: float = 2.0
    # Loss weighting on the mean term in NLL ("data" term); typically 1.0.
    nll_data_weight: float = 1.0
    # If ``predict_distribution=False``, choose mean-only loss type.
    point_loss_type: str = "smooth_l1"  # one of {"mse", "smooth_l1"}
    smooth_l1_beta: float = 1.0
    # bf16 head + queries (matches the LLM dtype).
    bf16: bool = True
    # When True, cast the prefix embeds going into the LLM (and the queries /
    # navi tokens that share their dtype) to ``torch.float16`` instead of
    # ``torch.bfloat16``. Use this together with HF training-args
    # ``fp16: true`` / ``bf16: false`` for fp16 finetuning, e.g. a short
    # 1-epoch run to prepare the checkpoint for post-training quantization.
    # When ``fp16`` is True it takes precedence over ``bf16`` (so you do not
    # need to also set ``bf16: false`` in the yaml).
    fp16: bool = False
    # Freeze flex pipeline (scene encoder etc.) when training query head only.
    query_only_mode: bool = False
    query_only_train_flex_scene_encoder: bool = False
    # If True, strip GPT response (no LM loss); only the query-head loss is
    # back-propagated. Defaults to True since the head replaces the LM-head
    # as the action prediction mechanism.
    strip_gpt_response: bool = True
    # Per-waypoint loss weighting (boost near-term horizons).
    use_temporal_weighting: bool = False
    temporal_weight_near_sec: float = 3.0
    temporal_weight_near_scale: float = 2.0
    temporal_weight_far_scale: float = 0.5
    # Optional auxiliary loss on XY trajectories obtained by integrating both
    # predicted and ground-truth normalized unicycle actions.
    use_integrated_xy_loss: bool = False
    integrated_xy_loss_weight: float = 1.0
    # Reuses the top-level Alpamayo config; populated by the LF adapter.
    integrated_xy_action_config_json: str | None = None
    # Optional GT-gated centerline attraction: when GT XY is close to a map
    # centerline, pull pred XY toward that centerline via point-to-polyline
    # distance. Requires reward_context.lanes_ego (type=="centerline") and
    # the same unicycle integrator as integrated_xy_loss.
    use_centerline_attraction_loss: bool = False
    centerline_attraction_loss_weight: float = 0.1
    centerline_gate_m: float = 0.75
    # Navigation conditioning tokens (prepended to query block).  When
    # enabled, ``[goal_token, dist_token]`` are inserted immediately before
    # the learnable query tokens so they participate in causal attention
    # over the prefix while keeping the query positions fixed at the
    # sequence tail.
    use_navi_conditioning: bool = False
    navi_goal_num_categories: int = 9
    navi_dist_min: float = 0.0
    navi_dist_max: float = 4000.0
    # Offline reward / RL+IL mixed training. Kept as a free-form dict so YAML
    # experiments can add knobs without changing the model wrapper every time.
    reward_training: dict[str, Any] | None = None
    # Parallel traffic-light head (if_parra_tl): insert tl_num_queries learnable
    # tokens before LD (if any) and action queries; classify each into
    # tl_num_classes. Tail layout: [navi? | tl? | ld? | action].
    if_parra_tl: bool = False
    tl_num_queries: int = 4
    tl_num_classes: int = 9
    tl_loss_weight: float = 1.0
    # TL × raw front-view vision pure cross-attn (optional).
    # OFF: legacy — tl_queries go straight into LM tail.
    # ON : tl_queries = TlVisCrossAttention(tl, selected raw vis), then same LM layout.
    tl_vis_cross_attn: bool = False
    tl_vis_camera_ids: tuple[int, ...] = (0, 1)  # view_order indices
    tl_vis_timestep: int = -1                    # -1 = current (max) frame
    tl_vis_cross_attn_layers: int = 1
    tl_vis_cross_attn_heads: int = 8
    tl_vis_cross_attn_dropout: float = 0.0
    tl_vis_kv_dim: int = 0  # 0 = same as hidden_size / auto


@dataclass(frozen=True)
class LDHeadConfig:
    """Vectorized lane / map-element detection head (Sparse-MapTR Path A).

    When enabled, ``num_queries`` learnable LD query tokens are inserted into
    the LLM tail immediately *before* the action queries, so causal attention
    lets the action queries read the LD queries but never the reverse. Their
    hidden states are decoded into class-labelled ordered polylines by a
    MapTRv2-style refinement stack that cross-attends to the scene tokens.

    Requires the flex scene encoder (the decoder's cross-attention memory) and
    ``reward_context`` sidecars carrying ``lanes_ego``. See
    ``seq_mv_model/perception/ld/contract.py`` for the target contract.
    """

    use_ld_head: bool = False
    # LLM tail tokens reserved for LD. The decoder's point bank is head-local,
    # so this stays at the 64-token suffix contract.
    num_queries: int = 64
    # Refinement stages; each one runs its own Hungarian assignment and is
    # deep-supervised. Must be 3 or 6.
    num_stages: int = 3
    # Decoder width; defaults to the LLM hidden size when 0.
    decoder_hidden_size: int = 0
    decoder_num_heads: int = 8
    decoder_ffn_dim: int = 2048
    decoder_dropout: float = 0.0
    # Weight of the whole LD term inside the joint loss. The point term is a
    # per-instance sum over all 64 point slots, so an untrained head starts two to
    # three orders of magnitude above the action loss; this default keeps the two
    # gradient contributions in the same order (measured, see the thoru LD YAML).
    loss_weight: float = 0.001
    # Hungarian cost / loss term weights (production Path A defaults).
    class_weight: float = 2.0
    point_weight: float = 5.0
    direction_weight: float = 0.005

    @classmethod
    def from_mapping(cls, raw: Optional[dict]) -> "LDHeadConfig":
        """Decode the ``ld_head`` YAML block; an unknown key is a hard error."""
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise TypeError(f"`ld_head` must be a mapping, got {type(raw).__name__}.")
        try:
            return cls(**raw)
        except TypeError as error:
            raise TypeError(f"Invalid `ld_head` config block {sorted(raw)}: {error}") from error


@dataclass(frozen=True)
class SeqMVModelConfig:
    """
    One-shot config for SeqMVModel.
    """

    qwen: QwenLoadConfig
    mv: MVConfig = MVConfig()
    scene: SceneConfig = SceneConfig()
    depth: DepthConfig = DepthConfig()
    action: ActionExpertConfig = ActionExpertConfig()
    cascade: CascadeExpertConfig = CascadeExpertConfig()
    query_head: QueryHeadConfig = QueryHeadConfig()
    ld_head: LDHeadConfig = LDHeadConfig()

