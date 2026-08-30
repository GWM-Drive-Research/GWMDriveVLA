# OpenStereo-style BaseTrainer refactor verification

Date: 2026-08-30

Merged code under test: `3237a3e` (`codex/integrate-remote-release`)

Server follow-up under test: `49cf32388c795570dd8809aa70618b27c9781b99`

Refactor parent: `7820d3b`; concurrent evaluation-fix parent: `b1c9fbd`

Pre-refactor oracle: `0ffc0359b3691d1551952985d02cafdbb98c59c8`

This record separates dependency-light verification from real official-model
parity. A local unit test or startup smoke is not evidence that a paper metric
has been reproduced.

## Outcome

| Gate | Status | Evidence or blocker |
|---|---|---|
| Clean-checkout tracked test suite | pass | initial local candidate: 322 passed and 1 skipped; `49cf323` local recheck: 323 passed and 1 skipped; server follow-up: 325 passed in 113.66 s |
| Real two-rank Gloo integration subset | pass | 3 tests passed in 14.04 s |
| Package, import, and CLI release gate | pass | editable install, four-model discovery, `train.py`, `inference.py`, `eval.py`, and installed `cwmdrivevla-eval` help all exited 0 |
| Source-containment audit | pass | no obsolete Trainer-dispatch symbols and no runtime repository-level `third_party` imports |
| Server checkout synchronization | pass | the code commit under test, `49cf323`, was synchronized to the server checkout, local clean checkout, and both GitHub release branches before this documentation-only follow-up |
| Server dependency-light suite | pass | 325 passed, 16 warnings in 113.66 s in the OpenDriveVLA environment |
| OpenDriveVLA + nuScenes, 79-sample two-GPU migration smoke | pass | 79/79 current complete framework records match the prior framework artifact; that artifact had 100/100 byte-identical answers and value-identical parsed trajectories against upstream; UniAD and ST-P3 subset evaluation completed |
| OpenDriveVLA + nuScenes, original 100-sample three-way release gate at `49cf323` | not run | the balanced temporal smoke deliberately stopped after two complete scenes (79 samples); current, pre-refactor, and upstream were not rerun together for 100 samples |
| AutoVLA + NAVSIM, two-GPU two-sample pipeline/regression smoke | pass | two-rank inference and PDMS evaluation completed; 2/2 records exactly match the post-camera-fix reference artifact |
| AutoVLA + nuScenes | not run | the public release does not provide a verifiable nuScenes SFT evaluation checkpoint matching this route, so official-weight reproduction cannot be claimed |
| DriveMoE + Bench2Drive open loop | not run | the checkpoint is present, but the server only has 995 compressed route archives; the unpacked data, camera/scenario labels, preprocessed windows, and dedicated runtime are absent |
| UniDriveVLA Stage-3 2B + nuScenes | not run | Stage-1, Stage-3, and OccVAE weights are present, but `nuscenes_infos_val.pkl`, `vad_nuscenes_infos_temporal_val.pkl`, the three K-means anchors, and a dedicated runtime are absent |
| UniDriveVLA + Bench2Drive official result | not run | this is a CARLA 0.9.15 closed-loop gate, not an offline two-GPU info-PKL evaluation |

The earlier OpenDriveVLA 100/100 result is retained in
[`2026-08-29-opendrivevla-nuscenes-online-reader.md`](2026-08-29-opendrivevla-nuscenes-online-reader.md).
The server follow-up below uses 79 ordered samples spanning two complete scenes
and exactly matches the corresponding 79 framework records from the retained
artifact. Because the retained artifact had upstream-identical answers and
parsed trajectories, this provides sampled migration evidence for those output
fields. It does not close the original 100-sample three-way release gate or
claim a full-split paper metric.

## Local evidence

Verification ran from a clean integration worktree at commit `3237a3e`, not
from the development worktree containing local files.

```text
tracked suite:       322 passed, 1 skipped in 40.56s
two-rank Gloo:       3 passed in 14.04s
trainer surface:     4 passed in 2.55s
available models:    ('autovla', 'drivemoe', 'opendrivevla', 'unidrivevla')
compileall:          pass
editable install:    pass
git diff --check:    pass
```

The skip is the OpenDriveVLA Shapely compatibility test when its optional map
stack is unavailable. The test runs normally in the method environment and no
production check was skipped.

The three real-process tests cover AutoVLA's distributed Lightning-service
bridge, prediction gathering/main-rank writing, and UniDriveVLA temporal-state
isolation. The UniDriveVLA device-placement regression additionally constructs
an eval-only distributed `BaseTrainer` on a non-CPU device and verifies that
parameters and buffers are moved by the common lifecycle. This is contract
coverage, not a substitute for CUDA/custom-operator execution.

## Initial server blocker (resolved in the follow-up)

Target checkout and the previously identified OpenDriveVLA environment:

```text
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
```

The configured SSH identity was parsed with its complete user name. At this
initial attempt, a non-interactive check returned `Permission denied
(password)`, and no SSH agent was available. Password material is intentionally
not stored in this record or passed through automation logs. Consequently, no
server state was changed or inventoried during that initial attempt. The later
encrypted local credential helper enabled the follow-up recorded below.

## Original planned OpenDriveVLA parity gate

Before server access was restored, the planned gate used a machine-local
override with the recorded paths plus the gate-only values below:

```yaml
DATALOADER:
  BATCH_SIZE: 1
  NUM_WORKERS: 0
  MAX_SAMPLES: 100
  SHUFFLE: false
  EVAL_SAMPLER: scene_contiguous
TRAINER:
  BROADCAST_MODEL_ON_INIT: false
```

Then run the current candidate on two GPUs:

```bash
REPO=/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
OPENDRIVEVLA_ENV=/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
cd "$REPO"
CUDA_VISIBLE_DEVICES=0,1 "$OPENDRIVEVLA_ENV/bin/torchrun" \
  --standalone --nproc_per_node=2 \
  tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config /path/to/opendrivevla_100_gate.yaml \
  --output-dir output/refactor_opendrivevla_nuscenes_2gpu_100
```

Run `0ffc0359b3691d1551952985d02cafdbb98c59c8` in a separate checkout and the
maintained upstream reference with the same checkpoint, ordered tokens,
precision/backend flags, and devices. Release parity requires all three to
cover the same 100 unique tokens, with 100/100 byte-identical generated answers
and 100/100 value-identical parsed trajectories. Record artifact hashes. Any
other result is a failure, not a tolerable numerical difference.

The public `nuscenes_inference.yaml` deliberately has no `MAX_SAMPLES`; formal
validation therefore defaults to the full split. The 100-sample limit belongs
only in this parity override.

## Remaining conditional two-GPU startup commands

These commands are recorded as construction templates, not validated release
commands. Each needs a local override containing real paths and a small fixed
`DATALOADER.MAX_SAMPLES`, and each must be compared with its maintained official
route before being called parity. The AutoVLA method environment exists, but its
nuScenes route lacks a verifiable matching public evaluation checkpoint. The
DriveMoE and UniDriveVLA environment paths remain explicit placeholders.

```bash
AUTOVLA_ENV=/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla
DRIVEMOE_ENV=/path/to/verified/drivemoe/environment
UNIDRIVEVLA_ENV=/path/to/verified/unidrivevla/environment

# AutoVLA + nuScenes SFT open-loop
"$AUTOVLA_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/autovla/nuscenes_sft_eval.yaml \
  --config /path/to/autovla_nuscenes_smoke.yaml \
  --output-dir output/refactor_autovla_nuscenes_smoke

# DriveMoE + Bench2Drive official open-loop action/router inference
"$DRIVEMOE_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/drivemoe/bench2drive_open_loop_eval.yaml \
  --config /path/to/drivemoe_bench2drive_smoke.yaml \
  --output-dir output/refactor_drivemoe_bench2drive_smoke

# UniDriveVLA final released Stage-3 2B + nuScenes
"$UNIDRIVEVLA_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml \
  --config /path/to/unidrivevla_nuscenes_smoke.yaml \
  --output-dir output/refactor_unidrivevla_nuscenes_smoke
```

AutoVLA NAVSIM no longer belongs in this conditional list: its scene logs,
sensor blobs, exported dataset, checkpoint, codebook/Qwen assets, and NAVSIM
metric runtime were exercised in the server follow-up below. AutoVLA nuScenes
remains blocked by the absence of a verifiable matching public evaluation
checkpoint, not by the common framework entry point.

DriveMoE's checkpoint is present, but it still needs matching
horizon/conditioning, unpacked raw Bench2Drive routes, the required
camera/scenario labels, a generated DriveMoE window export including
`b2d_statistics.json`, and a compatible environment. For UniDriveVLA 2B, the
released Stage-1 snapshot, final `UniDriveVLA_Stage3_Nuscenes_2B.pt` overlay,
and `occvae_latest.pth` were verified on the server. The remaining construction
gates are `kmeans_det_900.npy`, `kmeans_map_100.npy`,
`kmeans_motion_6.npy`, the generated `nuscenes_infos_val.pkl` and
`vad_nuscenes_infos_temporal_val.pkl` files, and a compatible dedicated
environment.

UniDriveVLA Bench2Drive paper parity requires the official CARLA 0.9.15
leaderboard agent, PID controller, 220 route splits, final Bench2Drive Stage-3
weight, Stage-1 VLM snapshot, anchors, and closed-loop metric suite. An offline
framework construction smoke must remain labeled as such.

## Server follow-up at `49cf323`

The server checkout was fast-forwarded without touching its untracked `data/`,
`output/`, `third_party/`, or local experiment documents. The first server test
run exposed one environment-dependent race in UniDriveVLA's transactional
runtime: `_snapshot_package_namespaces()` iterated the live `sys.modules`
mapping while lazy imports could mutate it. A deterministic regression test was
written first, and the runtime now iterates `sys.modules.copy()`. The previously
failing isolated test then passed, followed by the complete server suite:

```text
325 passed, 16 warnings in 113.66s
```

### AutoVLA + NAVSIM two-rank smoke

The run used the released `AutoVLA_PDMS_89.ckpt`, the tracked inference config,
the qian.zhou cluster override, and a final temporary override with
`DATALOADER.MAX_SAMPLES: 2`. Physical GPUs 3 and 6 were exposed to one real
two-rank `torchrun` process group:

The retained 100-sample official comparison is tracked in
[`AUTOVLA_NAVSIM_100_PARITY_20260829.md`](AUTOVLA_NAVSIM_100_PARITY_20260829.md).

```bash
REPO=/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
ENV=/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla
cd "$REPO"

cat > /tmp/autovla_max2.yaml <<'YAML'
DATALOADER:
  MAX_SAMPLES: 2
YAML

CUDA_VISIBLE_DEVICES=3,6 \
"$ENV/bin/torchrun" \
  --standalone --nproc_per_node=2 \
  tools/inference.py \
  --config cfgs/autovla/navsim_inference.yaml \
  --config cfgs/cluster/autovla_navsim_eval.yaml \
  --config /tmp/autovla_max2.yaml \
  --output-dir output/smoke/autovla_navsim_max2_49cf323_preserved/inference

"$ENV/bin/python" tools/eval.py \
  --config cfgs/cluster/navsim_planning_pdms.yaml \
  --predictions output/smoke/autovla_navsim_max2_49cf323_preserved/inference/predictions.jsonl \
  --output output/smoke/autovla_navsim_max2_49cf323_preserved/eval_pdms/metrics.json
```

Evidence:

- duration: 255.798795 seconds;
- manifest: `completed`, NCCL, `world_size=2`, commit `49cf323`, two samples;
- predictions: two unique tokens, ten planning points each;
- prediction SHA-256 for
  `output/smoke/autovla_navsim_max2_49cf323_preserved/inference/predictions.jsonl`:
  `d8fcbedc9973133091b48da0a7898739b6753858d50178425c7ce2f3c747e52f`;
- both complete records exactly match their entries in the retained
  `framework_after_fix` 100-sample artifact; generated answers are equal and
  maximum trajectory absolute error is `0.0`;
- unified NAVSIM evaluation completed on both predictions with PDMS
  `0.8880338478485479`;
- metrics SHA-256 for
  `output/smoke/autovla_navsim_max2_49cf323_preserved/eval_pdms/metrics.json`:
  `ea4eaf0c1d073f9aed4b0a519d700e4d17bb6ec6634a8e8d20f1f43fc7e32cd2`.

The two-sample PDMS value is a pipeline smoke result, not the official navtest
headline metric. The earlier 100-sample official comparison separately records
100/100 matching static input contracts and exact unified-versus-official
scoring for the same trajectories. After the camera fix, framework PDMS was
`0.8958658796`; two independent official generations scored `0.8861497221` and
`0.8859349633`, with per-sample PDMS equality on 94/100 and 95/100 samples,
respectively. That residual end-to-end variation is consistent with the
official `do_sample=True` path without a fixed random seed. Neither record
claims bitwise equality between independent generations.

### OpenDriveVLA + nuScenes two-rank sampled migration smoke

The temporary limit was 79 rather than 100 because the ordered prefix consists
of scenes with 39, 40, and 21 frames. Seventy-nine samples preserve the first
two complete scenes, so the scene-contiguous sampler assigns 39 and 40 frames
to separate ranks. This exercises temporal state on both ranks while avoiding
an imbalanced 39/61 split:

```bash
REPO=/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
ENV=/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
cd "$REPO"

cat > /tmp/opendrivevla_max79.yaml <<'YAML'
DATALOADER:
  MAX_SAMPLES: 79
YAML

CUDA_VISIBLE_DEVICES=3,6 \
"$ENV/bin/torchrun" \
  --standalone --nproc_per_node=2 \
  tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config cfgs/cluster/opendrivevla_nuscenes_eval.yaml \
  --config /tmp/opendrivevla_max79.yaml \
  --output-dir output/smoke/opendrivevla_nuscenes_max79_49cf323

"$ENV/bin/python" tools/eval.py \
  --config cfgs/evaluation/nuscenes/planning_uniad_v1.yaml \
  --predictions output/smoke/opendrivevla_nuscenes_max79_49cf323/predictions.jsonl \
  --output output/smoke/opendrivevla_nuscenes_max79_49cf323/eval_uniad/metrics.json

"$ENV/bin/python" tools/eval.py \
  --config cfgs/evaluation/nuscenes/planning_stp3_v1.yaml \
  --predictions output/smoke/opendrivevla_nuscenes_max79_49cf323/predictions.jsonl \
  --output output/smoke/opendrivevla_nuscenes_max79_49cf323/eval_stp3/metrics.json
```

Evidence:

- duration: 600.939808 seconds;
- manifest: `completed`, NCCL, `world_size=2`, commit `49cf323`, 79 samples;
- predictions: 79 unique tokens, six planning points each;
- prediction SHA-256 for
  `output/smoke/opendrivevla_nuscenes_max79_49cf323/predictions.jsonl`:
  `9aeda8062f6b4d1231f7b048937641476e66de969b2745eb5fd9bce7ac211e14`;
- 79/79 complete records, 79/79 answers, and 79/79 trajectories exactly match
  `opendrivevla_nuscenes_online_2gpu_100_official_backends_20260829`;
- maximum trajectory absolute error against that reference is `0.0`;
- against the upstream official subset harness, the reference artifact was
  independently recorded with 100/100 byte-identical answers and 100/100
  value-identical parsed trajectories. The current 79 answers and parsed
  trajectories therefore match upstream by transitivity through that retained
  artifact.

Both tracked nuScenes planning evaluators completed on the same 79 predictions:

| Protocol | L2 average (m) | Point collision average | Box collision average |
|---|---:|---:|---:|
| UniAD v1 | 12.1706475302 | 13.9240506329% | 19.4092827004% |
| ST-P3 v1 | 7.8736424465 | 2.1097046414% | 2.6722925457% |

Metric hashes:

- UniAD
  (`output/smoke/opendrivevla_nuscenes_max79_49cf323/eval_uniad/metrics.json`):
  `935ee9e46d18421e6c7be97061fc73a36bd51beeaf625cbfe0cb6f9bca761572`;
- ST-P3
  (`output/smoke/opendrivevla_nuscenes_max79_49cf323/eval_stp3/metrics.json`):
  `63b758271813b6c72c264e9376845069b03d0a5369fcee35fe32e748b9a16e24`.

These are ordered 79-sample diagnostics, not full nuScenes validation results
and not paper headline numbers. Their purpose is to prove that inference output
can flow through both metric implementations using the real server assets.

## Release interpretation

The refactor's local and server architecture gates pass. At follow-up commit
`49cf323`, AutoVLA + NAVSIM completes real two-rank official-weight inference
and PDMS evaluation, while the 79-sample OpenDriveVLA + nuScenes migration smoke
retains exact answer/trajectory equivalence to a previously upstream-matched
artifact and completes both tracked planning metrics. The original 100-sample
three-way OpenDriveVLA release gate was not rerun at `49cf323`. This evidence is
limited to the combinations and subsets above. It does not establish full-split
paper metrics for all four models; the remaining AutoVLA nuScenes, DriveMoE,
and UniDriveVLA asset/runtime gates remain as listed in the outcome table.
