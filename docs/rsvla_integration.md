# RSVLA FF integration

[Model zoo](1.model_zoo.md) · [Evaluation](5.evaluation.md) · [Back to README](../README.md)

This integration exposes the supplied RSVLA Qwen3.5-0.8B **feed-forward query
head** on PD and Thoru. It includes native network/loss configuration, lossless
PD/Thoru readers, shared training/inference lifecycles, and versioned open-loop
scoring. It does not ship private data, an RSVLA checkpoint, the nominated
Thoru warm-start, or a matched action-space JSON. The public recipes therefore
parse without those assets and fail with an explicit missing-path error until
you supply local overrides.

The [acceptance record](experiments/2026-09-16-rsvla-acceptance.md) documents
the pinned isolated runtime, exact native random-model comparisons, public
PD/Thoru lifecycle checks and noneditable wheel evidence. These generated-data
checks do not establish released pretrained performance or paper reproduction.

## Public routes and source inventory

| Public file | Selected archived source | Purpose |
|---|---|---|
| [pd_train.yaml](../cfgs/rsvla/pd_train.yaml) | `exp8_pddata_ff_qwen3-5/flex_scene_7v3t_pddata0428_with_navi_qwen_openllm_queryhead_39w_stream.yaml` | 100,000-step PD training |
| [pd_eval.yaml](../cfgs/rsvla/pd_eval.yaml) | same PD recipe | PD prediction/resume boundary |
| [thoru_train.yaml](../cfgs/rsvla/thoru_train.yaml) | `exp9_thorudata/flex_scene_7v3t_thoru_v3_heading_5s_newpretrain_integrated_xy_loss_centerline_attr_p03_only.yaml` | 240,000-step P03 Thoru training |
| [thoru_eval.yaml](../cfgs/rsvla/thoru_eval.yaml) | same Thoru recipe | Thoru prediction/resume boundary |

Both recipes preserve the effective Qwen3.5-0.8B FF configuration: seven
cameras in source order, three image frames, 900 scene tokens, 64 query/action
steps with two normalized action channels, four decoder layers, eight heads,
2048 FFN width, MLP widths 512/256, point estimates, BF16, trainable language
backbone, completely frozen vision module including its merger, no navigation
conditioning, and Smooth L1 point loss. The source PD comment says MSE, but its
effective `point_loss_type` is `smooth_l1`; the public recipe follows code.

PD keeps scene depth 8, 3-second near weighting at 2.0, far weighting 0.5,
plain AdamW, LR 3e-5, zero weight decay, cosine warmup ratio 0.03, clipping 5,
batch 4, one accumulation step, buffer 10,000, and 100,000 steps. Its source
24-epoch field is superseded by `max_steps`.

Thoru keeps scene depth 4, 5-second near weighting, integrated-XY weight 0.2,
centerline attraction weight 0.1 with a 0.75 m GT gate, quarter-scale smart
image loading, three frames at 0.5 seconds, native 0.1-second actions, no text
history, slim seven-view prompt, ego heading, fused AdamW, and 240,000 steps.
Its compatible trained-PD warm-start is unavailable and remains an explicit
local checkpoint placeholder.

The 15 Thoru source directories, `*__P03_*.jsonl` filter, bucket order, and
probabilities are copied in full. Directory and file ordering are part of the
sampler identity. If an upstream launcher produced additional physical shards,
point `SOURCE.PATH` at the same ordered effective shard set to reproduce its
order.

## Installation and local assets

Install the repository normally; for the tested Linux SDPA route, use the
[isolated runtime instructions](experiments/2026-09-16-rsvla-acceptance.md#isolated-tested-runtime)
and [package constraints](../scripts/validation/requirements-rsvla-acceptance.txt)
in a dedicated environment. Keep all machine paths in an untracked override
such as `local.yaml`:

```bash
python -m pip install -e ".[rsvla]"
```

The `rsvla` extra installs Torch, einops, and SciPy for the native action-space
decoder used by standalone scoring.

```yaml
MODEL:
  ASSET_ROOT: /local/rsvla-assets
  BACKBONE_PATH: Qwen3.5-0.8B
  ACTION_SPACE_CONFIG: action_space.json
  CHECKPOINT: null
DATA:
  SOURCE:
    PATH: /local/pd/pd_validation.jsonl
    SENSOR_ROOT: /local/pd
TRAINER:
  REPLAY_DATA_ID: pd-validation-content-sha256-or-release-id
```

The backbone directory must contain a complete local HF config, tokenizer,
chat template, processor config, and weight inventory. The action JSON must
contain the complete native `action_space_cfg`; no normalization or integration
constant has a production default. The Thoru training override must additionally
name its compatible PD initializer through `MODEL.CHECKPOINT`.

## Data contracts

Both datasets retain native 64-step, 0.1-second normalized
`(acceleration, curvature)` targets and raw future XY separately. Required
record fields include:

- `id`, `waypoints`, and `waypoints_unicycle`;
- a dataset-owned `bucket` when behavior summaries are wanted;
- prepared PD: `system`, ShareGPT-style `conversations`, and 21 frame-major
  image paths;
- anchor Thoru: `anchor_ts`, `clip_id`, a `frames_index` or configured
  frames-index root, and optional navigation/reward context.

Camera order is
`camera_fm_wide, camera_fm_narrow, camera_lf_pinhole,
camera_lb_pinhole, camera_rf_pinhole, camera_rb_pinhole,
camera_bm_fisheye`. Native horizon or interval changes are rejected; the
reader does not resample unicycle supervision.

The two open-loop protocols are
`pd/planning/rsvla@1` and `thoru/planning/rsvla@1`:

- [PD protocol config](../cfgs/evaluation/pd/planning_rsvla_v1.yaml)
- [Thoru protocol config](../cfgs/evaluation/thoru/planning_rsvla_v1.yaml)

Predictions contain canonical absolute XY. Optional
`candidate_trajectories: [K,T,2]` must include top-1 at index 0. Optional
`native_actions: [T,2]` require the exact action-only
`native_action_normalization_sha256`. A deterministic FF prediction with no
candidate set is scored as actual K=1; it is never repeated to claim K=6.

Ground-truth XY is reconstructed from dataset
`targets.planning.source.waypoints_unicycle` plus the preserved
`decode_context` and the protocol's explicit action JSON. Raw canonical
future XY never silently replaces it. This path allocates no model, loads no
weights, and imports no Transformers runtime.

Top-1 L2 uses selected `PLAN_SECONDS`; 1/2/3-second values are prefix means,
not endpoint errors. `minade`, `minade_3s`, `minade_6p4s`, and action MSE
use full dense native candidates/actions. Public output includes actual
candidate counts and finite availability counts; unavailable horizons are
omitted rather than emitted as NaN/zero. Dataset-owned bucket names are encoded
as UTF-8 hex in flat `bucket_<hex>__<metric>` keys. Duplicate IDs, missing
split IDs, extra IDs, mismatched action hashes, and inconsistent decode
speed/history are hard errors.

## Train, evaluate, and resume

Use local overrides after the maintained recipe:

```bash
python tools/train.py \
  --config cfgs/rsvla/pd_train.yaml \
  --config local.yaml \
  --output-dir output/rsvla-pd

python tools/eval.py \
  --config cfgs/rsvla/pd_eval.yaml \
  --config local.yaml \
  --eval-config cfgs/evaluation/pd/planning_rsvla_v1.yaml \
  --output-dir output/rsvla-pd-eval
```

For Thoru, substitute the two Thoru YAMLs. To rescore saved predictions without
building Qwen, provide the experiment config so the target-only PD/Thoru Dataset
can reconstruct decode context:

```bash
python tools/eval.py \
  --config cfgs/rsvla/pd_eval.yaml \
  --config local.yaml \
  --predictions output/rsvla-pd-eval/predictions.jsonl \
  --eval-config cfgs/evaluation/pd/planning_rsvla_v1.yaml \
  --output-dir output/rsvla-pd-rescore
```

`MODEL.CHECKPOINT` is strict native initialization (including the unavailable
Thoru PD warm-start). `tools/train.py --resume <framework-envelope>` and
`tools/eval.py --checkpoint <framework-envelope>` use the shared lifecycle.
Set `MODEL.CHECKPOINT: null` when the framework envelope already supplies the
trained state.

```bash
python tools/train.py \
  --config cfgs/rsvla/pd_train.yaml --config local.yaml \
  --resume output/rsvla-pd/checkpoint_latest.pt \
  --output-dir output/rsvla-pd
```

Exact replay is enabled for training. Supply an immutable
`TRAINER.REPLAY_DATA_ID`, keep `NUM_WORKERS: 0`, and preserve physical
source/shard order. The source recipes used four workers; zero workers is the
intentional shared exact-replay boundary, not a claim of identical loader
orchestration. Both maintained train recipes set the source-default run seed
42; the native sampler inherits `RUN.SEED`, so a CLI seed override controls
model and data randomness together.

## Optional labels and unsupported routes

The selected Thoru recipe uses `reward_context.lanes_ego` centerlines for its
GT-gated attraction loss. Optional traffic-light supervision requires
`trafficlight_valid_int`, `trafficlight_colors_list` and
`trafficlight_direction_weight_list` in `targets.planning.source`. The latter
two lists must match the configured TL query count; `conversations_tl` text
alone does not supply these labels. Optional lane-detection labels come from typed
`reward_context.lanes_ego`. Enabling the parallel TL or LD heads changes the
architecture and requires a matching checkpoint and labels; neither public
selected recipe enables those heads.

CUDA LD training with `TRAINER.EXACT_REPLAY: true` is rejected before model
allocation: the inherited source linear-interpolation backward is nondeterministic
even with identical state and RNG. Set `TRAINER.EXACT_REPLAY: false` for ordinary
CUDA LD training, or use CPU for exact replay. Evaluation remains supported.
The acceptance record retains the failed CUDA diagnostic and the exact CPU
optional-head pass rather than claiming bitwise CUDA LD reproducibility.

Only the FF query-head route is exposed. Diffusion action expert, cascade,
reward/RL training, non-full finetuning, geometric/depth supervision, and
gradient checkpointing are rejected. Effective gradient checkpointing stays
false: the source wrapper declares no support, so translating its request flag
to a newly enabled inner-Qwen mechanism would be incorrect.

Gradient accumulation values other than 1 and
`average_tokens_across_devices: true` are rejected. The source HF wrapper's
retained token labels/kwargs and streaming tails have scaling behavior not
reproduced by the shared finite loop for larger accumulation values.

DeepSpeed ZeRO-2, Liger, the source distributed launcher, streaming worker
prefetch/persistence, and very-large-scale communication tuning are not
silently emulated. Acceptance tested SDPA and CUDA fused AdamW. The maintained
Thoru recipe still requests source-selected `flash_attention_2`, which requires
an additional compatible kernel installation not validated by the pinned SDPA
environment. Acceptance uses an explicit tiny-model SDPA override; network/loss
parity does not imply source launcher throughput or full-scale run equivalence.

Known source quirks remain visible rather than being presented as repairs:
training and inference use different prompt-template paths; missing navigation
may fall back to an empty mapping; missing-view fill may search a future image
row; and the original evaluator clamps unavailable `PLAN_SECONDS` indices.
The public evaluator intentionally rejects/unreports unavailable horizons
instead of padding or clamping them.
