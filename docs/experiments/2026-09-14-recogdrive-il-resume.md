# ReCogDrive real IL update and state restoration, 2026-09-14

## Result and scope

**PASS: two real optimizer updates, then a fresh process restoring the saved
state and completing two more updates.** Both manifests have `status: completed`.
Code: `dab16bdb50171f3af43d4915d3eff504f34f2481`, clean tracked server checkout.

This uses the actual released 2B VLM, the full native small-DiT planner and its
original diffusion IL loss. The VLM is frozen; the planner starts **from scratch**,
not from the released planner checkpoint. No model, shared dataset, optimizer,
loss, sampler or training-loop implementation was changed for this check.

The maintainer helper [recogdrive_il_smoke.py](../../scripts/validation/recogdrive_il_smoke.py)
calls the existing `build_dataloader`, `build_trainer`, `train`, `save_checkpoint`
and `load_checkpoint` APIs. Read-only optimizer hooks inspect gradients. This
is not a new public training entrypoint or an invocation of `tools/train.py`;
the public tools remain `tools/train.py` and `tools/eval.py`.

This is an engineering gate, **not** convergence, official training/prediction
parity, NAVSIM PDMS, a representative development experiment, or a new-method
result. Exact RNG, sampler cursor and uninterrupted-run equivalence are not
tested or claimed. AMP is disabled, so scaler restoration checks its empty state.

## Recipe and inputs

Server checkout: `~/GWM-Drive-VLA-research-readiness` on vlaH20, physical H20 GPU 7
exposed as `cuda:0`. Other GPUs and colleagues' checkouts were not modified.
Python 3.10.20, Torch 2.4.1+cu121, Transformers 4.45.2, timm 1.0.12,
diffusers 0.32.2, NumPy 1.26.4. InternVL used eager attention because
FlashAttention2 is absent. No Lightning installation was needed for this check.

Base config: `cfgs/recogdrive/navsim_il_train.yaml`. Server-local override:
`cfgs/local/recogdrive-il-validation.yaml` (ignored, also retained locally):

```yaml
RUN: {MODE: train, SEED: 0}
MODEL:
  ASSET_ROOT: /file_system/goosefsx/whu/users/pinhan.fu/GWM-Drive-VLA-recogdrive-smoke/weights/recogdrive
DATA:
  SOURCE:
    LOG_PATH: /file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_navsim_logs/trainval
    SENSOR_ROOT: /file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_sensor_blobs/trainval
    LOG_NAMES: [2021.06.09.17.37.09_veh-12_04489_04816]
    TOKENS: [84e0560b9f5a5af1, 3c59740acdca5ee5]
    HISTORY_FRAMES: 4
    FUTURE_FRAMES: 10
    FRAME_INTERVAL: 1
    HAS_ROUTE: true
DATALOADER: {BATCH_SIZE: 1, NUM_WORKERS: 0, SHUFFLE: false}
```

Both tokens and the log belong to the official navtrain filter at NAVSIM
`6b8d8f5e01346c71094651c81dcaf66405dbc04e`. Filter SHA256:
`c37fea567a0cfdbc29076cca893d4f5dd32db59baec18ae214527206d6b64e6f`.
These are the previously verified feasibility samples, not a new representative
split. The 10-frame eligibility rule does not change the 8-pose planner target.
Every selected sample passed preprocessing: finite pixels `[9,3,448,448]`,
target `[1,8,3]`. Full native input hashes match across the two successful runs.

VLM safetensors: 4,178,048,344 bytes, SHA256
`79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c`.
The file is checked before model construction; this does not hash every tokenizer
or checkpoint-local code asset. Full loaded VLM tensor state is checked below.
Effective config SHA256:
`4a35a5439602f5aa3015d5fef5e392e5b357558451af2930c1f03c722f6855a4`.

Native AdamW uses LR/weight decay `1e-4`, betas `(0.9,0.95)`, 3 warmup epochs
and 200 total epochs. Two batches mean two optimizer updates per epoch.
Batch size is 1, accumulation is 1, workers are 0 and shuffle is false.
No warmup or learning rate was changed to make the validator pass.

## Executed commands

From the dedicated server checkout, with the existing trusted assets and local
override above. Each invocation was bounded by a 900-second timeout and exited
normally. Output directories must be new; choose different names for a rerun.

```bash
export CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD"
PYTHON="$HOME/miniforge3/envs/recogdrive/bin/python"
FILTER="$HOME/recogdrive-deps/navsim-6b8d8f5/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml"

timeout --signal=TERM --kill-after=30s 900s "$PYTHON" -u \
  scripts/validation/recogdrive_il_smoke.py \
  --config cfgs/recogdrive/navsim_il_train.yaml \
  --config cfgs/local/recogdrive-il-validation.yaml \
  --official-filter "$FILTER" --steps 2 \
  --output-dir output/recogdrive/il-step2-verified-20260914

timeout --signal=TERM --kill-after=30s 900s "$PYTHON" -u \
  scripts/validation/recogdrive_il_smoke.py \
  --config cfgs/recogdrive/navsim_il_train.yaml \
  --config cfgs/local/recogdrive-il-validation.yaml \
  --official-filter "$FILTER" --steps 2 \
  --resume-report output/recogdrive/il-step2-verified-20260914/run_manifest.json \
  --output-dir output/recogdrive/il-resume-step4-20260914
```

## Measurements

| Check | Initial process | Fresh-process continuation |
|---|---|---|
| Global step | 0 to 2 | 2 to 4 |
| Mean IL loss for this invocation | 1.3358309864997864 | 1.9629155993461609 |
| LR used by both updates | 0.000033333333333333335 | 0.00006666666666666667 |
| LR saved after final update | 0.00006666666666666667 | 0.0001 |
| Gradient tensors present per update | 326, 326 | 326, 326 |
| Nonzero gradient tensors per update | 60, 326 | 326, 326 |
| Maximum absolute gradient per update | 2.64202285, 2.65955973 | 6.22354889, 4.16840410 |
| Peak Torch allocated CUDA bytes | 7,542,535,168 | 7,544,967,168 |
| Entire helper duration, seconds | 36.113 | 43.015 |

Losses and gradients were finite. Loss did **not** decrease between these two
invocations; four stochastic updates on two samples do not establish a trend.
Durations include preprocessing, loading, hashing and saving, and are not
steady-state training throughput. CUDA allocation excludes other processes and
is not total device usage or a guarantee for larger batches.

The resumed process verified the checkpoint file hash and strict load, then
compared full tensor/state digests against the first run's saved snapshot:
model, planner, VLM, optimizer, scheduler, scaler, global step and learning rates
all matched (`restored_state_matches: true`). Both runs changed planner state
and left the VLM unchanged, with no VLM gradients. Full VLM state digest:
`c64eef28ff0a3d40f9cab3ee6ac25599f6c3426670196212711b6a1def8b820c`.

## Artifacts and failed-attempt history

All paths below are relative to the dedicated checkout. Both successful
directories contain `checkpoint.pt` and `run_manifest.json` **on the server**.
Only the small manifests were copied to matching local ignored directories;
weights and checkpoints were not downloaded to the Mac or committed to Git.

| Output directory under `output/recogdrive/` | Checkpoint bytes | Checkpoint SHA256 |
|---|---|---|
| `il-step2-verified-20260914` | 4590652054 | `7d0ba371872a539d2692449e35666cd05a4625e3b7324e85ab60d6e1b765cd9b` |
| `il-resume-step4-20260914` | 4590655638 | `a3821502c13d862d681d4e50937a580cab4249bded729ee3ee7c58fbff474d53` |

These are framework training envelopes including the frozen VLM, not small
planner-only exports. The existing loader emitted a `weights_only=False`
warning while reading our own just-created, hash-verified checkpoint. This
does not authorize loading unknown pickle files.

The first attempt at `354e66f`, retained as
`output/recogdrive/il-step2-20260914/run_manifest.json`, failed the new validator
after two updates and saved no checkpoint. Its broad finite-parameter assertion
misclassified native `eta.eta_logit=+inf` as training divergence. Fresh CPU
construction reproduced the same frozen value **before any training**:
[DDIM initialization](../../cwmdrivevla/models/recogdrive/native/recogdrive_diffusion_planner.py#L209)
uses `EtaFixed(base_eta=1.0)`, whose
[parameterization](../../cwmdrivevla/models/recogdrive/native/recogdrive_diffusion_planner.py#L931)
computes `atanh(1)=+inf`, then `tanh` yields the intended finite eta of 1.

Only the validator was corrected. It permits exactly this named, frozen,
shape-one positive-infinity DDIM constant, checks its effective eta equals 1
and verifies its hash is unchanged. Other nonfinite parameters or any nonfinite
gradient still fail. CPU regression tests cover trainable infinity, wrong-sign
infinity and unrelated NaN rejection. The failed attempt is not relabeled a pass.

## Next gate

W1-04's minimum update/state-restoration check is complete; representative
short training and an audited train/development split are still outstanding.
The [100-token parity blockers](2026-09-14-recogdrive-parity-preflight.md)
remain for three missing navtest front images. The initially missing reference
imports and strict planner load were subsequently resolved by an
[independent CPU audit](2026-09-14-recogdrive-reference-audit.md), not full GPU
reference execution. Do not replace those tokens or promote this smoke into
full training, official parity or a paper result.
