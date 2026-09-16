# ReCogDrive integration: 2B NAVSIM

Status: candidate integration, not a complete official reproduction. Real-weight
online inference and bounded frozen-VLM IL/resume have passed; upstream numerical
and full NAVSIM PDMS parity remain unproven.
Originally introduced on `feat/recogdrive-minddrive-integration` from `0d2f393`;
the candidate and experiment tools are now migrated onto the v2 baseline.

## Source and scope

- Upstream: <https://github.com/xiaomi-research/recogdrive>
- Pinned source: `6b8d8f5e01346c71094651c81dcaf66405dbc04e`, imported 2026-09-06.
- Paper: <https://arxiv.org/abs/2506.08052>.
- Code license and local changes: `cwmdrivevla/models/recogdrive/{LICENSE,NOTICE}`.
- Native network: `cwmdrivevla/models/recogdrive/native/`. There is no runtime
  dependency on a root-level `third_party` checkout or upstream Lightning runner.

Implemented: released 2B/small-DiT construction, strict planner checkpoint
loading, online frozen-VLM features, cached-feature inference, original planner
IL loss, canonical predictions, and optimizer/scheduler policy. Shared
`BaseTrainer` owns optimization steps, device placement and framework resume.
No central model registration was added. Other model packages are unchanged.

Not integrated: 8B recipes, VLM SFT, DiffGRPO rollout/rewards or Bench2Drive.
Unsupported settings raise errors. Do not call this a complete paper reproduction.

## Assets and environment

Keep weights, NAVSIM data, feature caches and training on the GPU server.
The initial integration downloaded source only. A later
[server preflight](experiments/2026-09-06-recogdrive-server-preflight.md) created
an isolated environment, passed two real input-preparation checks and 32
interface tests. On September 14, both official weight hashes passed and two
real NAVSIM samples produced finite canonical predictions; see the
[readiness record](experiments/2026-09-14-research-readiness.md).
This is a prediction smoke check, not upstream parity or a PDMS result.

| Asset | Official location / purpose |
|---|---|
| `ReCogDrive-VLM-2B/` | <https://huggingface.co/owl10/ReCogDrive-VLM-2B/tree/main>; complete local model directory, including configuration, tokenizer and model-specific Python files |
| `ReCogDrive_Diffusion_Planner_2B_IL.ckpt` | <https://huggingface.co/owl10/ReCogDrive-2B-IL/tree/main>; planner weights, separate from the VLM |
| NAVSIM logs and sensor blobs | Existing licensed dataset; use matching NAVSIM version, split and token list |
| NAVSIM metric cache | Required for PDMS scoring, not just prediction export |

Default weight root is `weights/recogdrive`. Record the downloaded HF revision
and SHA256 of every checkpoint in the actual experiment manifest. The source
pin above does not pin the weights. Retain upstream/base-model and dataset
terms separately from the wrapper's code license.

Use a dedicated server environment with a compatible NAVSIM installation,
Torch/CUDA, transformers, timm, diffusers, accelerate, Pillow and InternVL's
checkpoint-specific dependencies. The original backbone requests BF16 and
FlashAttention. CUDA/FlashAttention compatibility is still a validation gate;
no server environment lock is claimed here. Do not apply `MODEL_DTYPE` to the
whole wrapper: the VLM and planner have different native precision policies.

Checkpoint loading defaults to `weights_only=True`, checks keys/shapes before
mutation and then loads strictly. Only known wrapper prefixes and obsolete
RL/backbone tensors are filtered. For a verified official Lightning file that
needs Python deserialization, explicitly set `MODEL.TRUST_CHECKPOINT: true`.
Never enable it for an unknown file. InternVL also executes checkpoint-local
model code through `trust_remote_code`; inspect and pin that asset first.

## Input and output contract

`processor.py` consumes the shared NAVSIM dataset, not a model-specific dataset:

- Latest `sensors.images.cam_f0`: RGB path or HWC uint8 array. Original dynamic
  tiling uses 448-pixel patches, up to 12 tiles plus thumbnail.
- `ego.history`: four `[x,y,heading]` poses in the current ego frame, ending
  approximately at zero. Coordinates are forward/left, heading counterclockwise.
- `navigation.command`: preserve the four-dimensional NAVSIM one-hot vector.
  The upstream prompt maps only indices 0/1/2 to left/straight/right; index 3
  active is rejected explicitly rather than inventing a fourth instruction.
- `ego.status.velocity` and `acceleration`: concatenated after the command,
  exactly eight status values (4 command + 2 velocity + 2 acceleration) as
  required by the native encoder. The reader must preserve upstream fields;
  missing dimensions are not padded with zeros. See upstream
  `recogdrive_features.py:66`, `recogdrive_diffusion_planner.py:147`, and the
  NAVSIM status layout in `navsim/agents/transfuser/transfuser_model.py:36`.
- Cached mode: `features.navsim.last_hidden_state`, finite `[tokens,1536]`.
  Token lengths must match within a batch.
- Training only: eight valid absolute `[x,y,heading]` target poses at 0.5 s.
  Missing headings or masked future points are rejected because the native
  loss has no equivalent target-mask path.

The prompt and feature order follow upstream `recogdrive_features.py` and
`recogdrive_agent.py`. The original backbone's system message mentions eight
cameras, but this released feature path actually selects only the front camera;
the integration preserves that source behavior rather than changing the prompt.

Native training returns its diffusion loss; native sampling returns `pred_traj`.
Canonical output is `planning.trajectory: [8,3]`, absolute, interval 0.5 s,
`x_forward_y_left_heading_ccw`. Heading is retained for NAVSIM scoring. There
is no fabricated CoT output. Evaluation does not read trajectory ground truth.

## Run in stages

Commands below run from the project root, after environment/asset setup.
Put machine paths in an ignored `cfgs/local/recogdrive.yaml` override:

```yaml
MODEL:
  ASSET_ROOT: /absolute/server/weights/recogdrive
DATA:
  SOURCE:
    LOG_PATH: /absolute/server/navsim/logs/test
    SENSOR_ROOT: /absolute/server/navsim/sensor_blobs/test
DATALOADER:
  MAX_SAMPLES: 2
```

1. Two-sample online prediction smoke, using real weights and data:

```bash
python tools/eval.py --config cfgs/recogdrive/navsim_inference.yaml \
  --config cfgs/local/recogdrive.yaml --predict-only \
  --output-dir output/recogdrive/smoke
```

2. Cached inference uses `cfgs/recogdrive/navsim_cached_inference.yaml` through
the same command. Its override paths belong in `DATA.SOURCE.BASE`, while
`DATA.SOURCE.CACHE_ROOT` points to per-token `{token}.pkl` files containing
`{"last_hidden_state": Tensor[tokens,1536]}`. These must come from this exact
VLM/prompt/preprocessing path, not UniAD. The original upstream gzip/cache
layout is not automatically converted by this integration; exporting and
checking a token-indexed cache remains an asset-preparation step. Only load
trusted pickle data. Set `BASE.LOAD_SENSORS: false` for cached inference.

3. Planner IL smoke, with an override pointing to the **train** logs/sensors:

```bash
python tools/train.py --config cfgs/recogdrive/navsim_il_train.yaml \
  --config cfgs/local/recogdrive-train.yaml --max-steps 1 \
  --output-dir output/recogdrive/il-smoke
```

This trains the actual diffusion planner with a frozen pretrained VLM. The
template omits planner `CHECKPOINT` to initialize it from scratch. A supplied
official planner file initializes weights; `--resume` instead restores a
framework training checkpoint, including optimizer and scheduler state.
The native AdamW policy uses LR/decay 1e-4, betas `(0.9,0.95)`, three warmup
epochs and 200 total epochs. The scheduler maps optimizer updates to epochs;
loader length must divide evenly by gradient accumulation, or provide the
measured `OPTIMIZATION.UPDATES_PER_EPOCH` after distributed partitioning.

4. After 100 matched-token upstream parity passes, score predictions using
`--eval-config cfgs/evaluation/navsim/planning_pdms_v1.yaml`. Configure its
metric-cache path and install the required NAVSIM scorer environment first.
The experiment split must match the metric cache. Remove `MAX_SAMPLES` for a
full run only after recording split/token count, weight hashes and seeds.

`DATA.SPLIT` is not an automatic official NAVSIM scene filter. Formal runs must
also supply the pinned split's log names, tokens and eligibility parameters
under `DATA.SOURCE`; preserve the distinction between filter future-frame
requirements and the planner's eight output poses. A real trainval preflight
failed on unfiltered frames but passed on two official navtrain tokens; see
the [September 14 validation](experiments/2026-09-14-research-readiness.md).
Never replace missing images or silently drop tokens to make a run complete.

## Validation and remaining gates

The [candidate research split](experiments/2026-09-14-navsim-research-split.md)
separates official navtrain by original recording: 92,497 training and 10,791
development tokens. All 103,288 latest-front paths passed file metadata checks;
image decoding, the full loader's additional inputs and development metric-cache
coverage remain unverified. This is not an official split replacement or proof
that released checkpoints have never seen these development samples.

The [real IL/resume validation](experiments/2026-09-14-recogdrive-il-resume.md)
passed on two official navtrain samples: two optimizer updates, fresh-process
checkpoint restoration, then two more updates. Full saved/restored state matched;
planner parameters changed while the frozen VLM did not. The maintainer helper
`scripts/validation/recogdrive_il_smoke.py` uses the shared Trainer APIs and
records gradients, LR, state hashes and checkpoint identity. This is a bounded
engineering check, not convergence, exact RNG resume or official training parity.
Commands, local override, failed-attempt history and server-only artifacts are
in the record; no new public `tools/` entrypoint is introduced.

The [100-token preparation audit](experiments/2026-09-14-recogdrive-parity-preflight.md)
froze official navtest tokens and found three missing front images in the current
server sensor root. Six inputs were processed before the first failure; an
aggregate audit found 97 readable image files out of 100. A later isolated
[reference audit](experiments/2026-09-14-recogdrive-reference-audit.md) resolved
Agent imports, verified 163 pinned source/config files and strictly loaded all
347 released planner state entries on CPU. Full GPU reference execution and
100-token prediction parity are not yet claimed.
Use `scripts/parity/prepare_recogdrive_parity.py` for the bounded CPU audit;
see the record for commands, hashes and missing paths.

See the dated [validation record](experiments/2026-09-06-recogdrive-minddrive-integration.md)
for executed checks, environment and baseline failures.

Run lightweight interface tests with `python -m pytest -q
tests/test_recogdrive_integration.py tests/test_new_vla_checkpoint.py`.
Optional planner tests need timm, transformers and diffusers; inspect the test
summary for skips. Tests use synthetic canonical inputs and injected tiny
modules for interface checks. One test runs the **actual upstream planner at
reduced dimensions** through loss/backward/DDIM sampling on CPU. It does not
load the released 2B VLM or prove checkpoint/PDMS parity.

The released 2B planner strict-load and two online predictions passed on the
server. The next gates are: online/cached hidden-state parity on identical tokens,
audited train/development selection and representative short IL training,
seeded upstream-versus-wrapper trajectories on 100 tokens, then full
NAVSIM PDMS. Set `RUN.SEED` in a local experiment override to seed Python,
NumPy, Torch and DataLoader workers through the shared CLI; seed the reference
runner at matching execution boundaries. Prediction defaults to unseeded;
training uses `--seed`, then `RUN.SEED`, then the v2 default `42`. This
does not guarantee per-token, cross-topology or bitwise CUDA parity; record
sampling order and backend settings as well. See the
[seed scope](7.advanced_usages.md#random-seed-scope).
Do not alter the sampler or substitute a loss to close a gap.
