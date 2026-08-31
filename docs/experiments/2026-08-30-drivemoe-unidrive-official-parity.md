# DriveMoE and UniDriveVLA official-weight parity

Date: 2026-08-30--2026-08-31 (Asia/Shanghai)

Code-under-test commit: `6e860f1` (the documentation commit is intentionally
later and does not change runtime code)

This record distinguishes a strict, same-sample tensor comparison from a normal
framework inference run and from a paper-metric reproduction. `EXACT_PASS`
means every compared native field is exactly equal. `IN_PROGRESS` means a
process or asset preparation is still running. `NOT_RUN` means that no result
exists and no conclusion may be inferred.

## Outcome

| Gate | Status | Evidence or blocker |
|---|---|---|
| DriveMoE released BF16 checkpoint, one strict same-sample comparison | **EXACT_PASS** | normalized actions, recovered trajectory, camera route, scenario route, action shape, and finite-value check all match exactly after the dtype fix; both numeric maximum absolute errors are `0` |
| DriveMoE official BF16 repeatability under the strict runner | **EXACT_PASS** | two official seed-42 artifacts are byte-identical and have the same SHA-256 |
| DriveMoE default FP32 strict comparison, three adjacent windows | **EXACT_PASS** | on step0, step1, and step2 from the same route, with the same released weight, environment, and seed 42, normalized actions, recovered trajectory, camera route, scenario route, action shape, and finite-value check all match exactly; every numeric maximum absolute error is `0` |
| DriveMoE released-checkpoint paper-metric reproduction | **NOT_RUN** | the released checkpoint records horizon 10, whereas the paper/open-loop training route uses horizon 20 |
| DriveMoE common-runner reproducibility | **NOT_RUN** | the common inference runner does not currently establish a complete random-seed contract |
| UniDriveVLA Stage-3 2B + nuScenes construction assets | **READY** | released Stage-1/Stage-3/OccVAE weights, two validated info files, three K-means anchors, the two-sample scene prefix, and the dedicated runtime all pass the v3 artifact contract |
| UniDriveVLA official-versus-framework native inputs | **EXACT_PASS** | both samples in both independent run pairs have exactly equal inputs, weight/model-state manifests, dtype manifests, backend flags, seed policy, temporal policy, invocation arguments, and execution context |
| UniDriveVLA official-versus-framework bitwise outputs | **NOT_REPRODUCIBLE_UPSTREAM** | zero-tolerance comparison fails at the first temporal cache; two official runs also disagree with each other under the same weight/input/seed because the published default CUDA path is nondeterministic |
| UniDriveVLA two-sample planning output | **WITHIN_OBSERVED_REPEATABILITY_RANGE** | paired official/framework maximum absolute errors are `3.03--11.74 mm`; same-side framework repeats reach `12.78 mm` and official repeats reach `9.27 mm` |
| UniDriveVLA full-split metric / paper-number reproduction | **NOT_RUN** | this experiment is a two-sample native inference comparison, not a statistically powered full-validation evaluation |

No full-split metric or paper-number claim follows from either sampled result.
For UniDriveVLA, `EXACT_PASS` applies to the model-boundary contract only, not
to CUDA outputs. The numerical planning conclusion is limited to the two
ordered samples and the four independent executions recorded below.

## DriveMoE

### Comparison identity

The official and integrated paths used the same released checkpoint, the same
PaliGemma directory, the same generated window, the same environment, and seed
42:

```text
experiment root:
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/output/parity/drivemoe_official_weight_20260830

samples:
NonSignalizedJunctionLeftTurnEnterFlow_Town12_Route949_Weather13/step0
NonSignalizedJunctionLeftTurnEnterFlow_Town12_Route949_Weather13/step1
NonSignalizedJunctionLeftTurnEnterFlow_Town12_Route949_Weather13/step2

checkpoint:
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/DriveMoE/DriveMoE_base_bf16.pt

PaliGemma:
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/DriveMoE/paligemma-3b-pt-224

environment:
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwmdrivevla-drivemoe
```

The samples are the first three adjacent generated windows from the smallest
selected route in the official validation list. Each uses five history steps
and ten prediction steps, matching the released checkpoint metadata. The
checkpoint size is `13,520,189,565` bytes and its SHA-256 is
`af97a1d8f415240320d9f0ac0f8a57cb15ba065cce5d8fbb41f2a90d8f6d6d4f`.

Pinned upstream source: `Thinklab-SJTU/DriveMoE` at
`e39df2f610b8ebc09efaab510abd65d3ebf38e55`.

Actual method environment:

```text
PyTorch       2.5.0+cu124
Transformers  4.42.4
TensorFlow    2.15
Hydra         1.3.4
OmegaConf     2.3.1
Ray           2.56.1
```

All reported runs used physical GPU index `7` through
`CUDA_VISIBLE_DEVICES=7`. Step-specific framework overlays are under the
experiment root as `integrated_fp32_overlay.yaml`,
`integrated_step1_fp32_overlay.yaml`, and
`integrated_step2_fp32_overlay.yaml`. The official and integrated command
templates, concrete output paths, timing, and hashes are recorded below.

### Strict runners and random state

The comparison used these focused entry points rather than the public
multi-sample inference runner:

- official native path: `scripts/parity/verify_drivemoe_official_weight.py`;
- integrated native path: `scripts/parity/verify_drivemoe_integrated_weight.py`;
- official BF16 selects `--bf16`; official FP32 omits it;
- both use batch size 1 and seed 42;
- the integrated path loads
  `cfgs/drivemoe/bench2drive_open_loop_eval.yaml` followed by the experiment
  overlay.

The official runner sets Torch and TensorFlow seed 42, and restores the Torch
seed immediately before `infer_action`. The integrated runner applies the same
Torch/TensorFlow seed boundary before its native call. The two official BF16
runs produced byte-identical artifacts, which verifies repeatability for this
one runner/sample combination.

This is narrower than a global determinism guarantee. These strict scripts do
not establish Python and NumPy seeds, and the common `tools/inference.py` path
does not currently establish a complete Python/NumPy/TensorFlow/Torch seed
contract. Consequently, the strict `EXACT_PASS` must not be generalized to
unseeded multi-sample runs or stochastic diffusion trajectories.

### Initial BF16 mismatch

Before the fix, both paths already agreed exactly on:

- normalized action tensor;
- camera route ID;
- scenario route ID;
- action shape and finite-value check.

Only the recovered trajectory differed. This localized the mismatch after
native model inference and before canonical serialization.

The root cause was an integration dtype change in
`cwmdrivevla/models/drivemoe/normalization.py`. Framework recovery converted
the released BF16 normalized action to FP32 before inverse normalization. The
official `Normalize.infer_traj` performs inverse normalization in the action
tensor's BF16 dtype. Changing the arithmetic dtype changes the rounded recovered
trajectory even when the normalized action is bitwise identical.

### Fix

The bounded fix is committed as `6e860f1`:

1. `normalization.py` preserves dtype and device when the input is already a
   floating-point tensor; integer or non-tensor inputs still become FP32.
2. `drivemoe.py` performs official-dtype inverse normalization first, then
   converts the recovered trajectory to FP32 for the public prediction record.
3. Regression coverage verifies BF16 recovery values and the final FP32 export
   contract.

This keeps the framework artifact dtype stable without changing the official
BF16 arithmetic.

### BF16 exact result

`results/comparison_seed42.json` records:

```text
status                    EXACT_PASS
normalized_actions_exact  true
trajectory_exact          true
camera_route_exact        true
scenario_route_exact      true
actions_shape_exact       true
actions_finite            true
normalized action max abs 0
trajectory max abs        0
```

Artifacts:

| Artifact | SHA-256 |
|---|---|
| `results/official_seed42.json` | `7a2c8eac814a393ae323a2c7dc672c7844d69f26769b34fab0bc7bd8117fcbd4` |
| official BF16 repeat | `7a2c8eac814a393ae323a2c7dc672c7844d69f26769b34fab0bc7bd8117fcbd4` |
| `results/integrated_fixed_seed42.json` | `1bed6efbd32dbbd4c7c042ac2b5be4a870eb4ce3c36989f70a4e467b25bf7f0d` |
| `results/comparison_seed42.json` | `e2f68510acc3615fca78f7c1a7fe2bd8ff3467eb2e66d36fdc790bca8868fc20` |

The official and integrated artifact hashes are not expected to match because
the official artifact also records official-path provenance fields. The
field-aware comparison artifact is the parity verdict.

Focused validation after the fix: `66 passed`. After all DriveMoE and
UniDriveVLA fixes in this record, the full project test directory also completed
on the server with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES= \
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla/bin/python \
  -m pytest -q tests
```

```text
638 passed, 1 skipped, 16 warnings in 171.11s
```

The project test command must explicitly name `tests`. Running bare
`pytest -q` from the repository root also discovers the vendored upstream file
`cwmdrivevla/vendor/mmdetection3d_1_0_0rc6/mmdet3d/datasets/pipelines/test_time_aug.py`.
Importing that upstream implementation as a test can register its components a
second time and produce a registry collision. That is unintended test
collection, not a project-suite failure, and bare `pytest -q` is not the
project's validation command.

### Default FP32 exact result on three adjacent windows

The official launcher-equivalent path is FP32 when `--bf16` is omitted. It and
the framework path with `MODEL_DTYPE: float32` used the same released weight,
the same generated windows, the same environment, and seed 42. The completed
comparison JSON for each of step0, step1, and step2 records:

```text
status                    EXACT_PASS
normalized_actions_exact  true
trajectory_exact          true
camera_route_exact        true
scenario_route_exact      true
actions_shape_exact       true
actions_finite            true
normalized action max abs 0
trajectory max abs        0
```

Step0 artifacts and resource observations:

| Artifact | SHA-256 | Elapsed | Maximum RSS |
|---|---|---:|---:|
| `results/official_fp32_seed42.json` | `d39071f0fa7c963cc2976a8288f5f3934d5decddc7f836edf9dcb28452da6996` | `4:22.79` | `29,288,740 KB` |
| `results/integrated_fp32_seed42.json` | `b6afd167015514f69b57975442ab745f9519cc7d8332ede41f38024ba936f6cf` | `4:00.55` | `29,191,292 KB` |
| `results/comparison_fp32_seed42.json` | `e2f68510acc3615fca78f7c1a7fe2bd8ff3467eb2e66d36fdc790bca8868fc20` | n/a | n/a |

The FP32 and BF16 comparison JSON files have the same SHA-256 because both
serialize the same all-exact field verdict and zero maximum errors. This does
not mean the underlying FP32 and BF16 inference artifacts are byte-identical to
each other; each precision was compared only against its matching official
execution.

Step1 and step2 artifacts and resource observations:

| Window | Side / artifact | SHA-256 | Elapsed | Maximum RSS |
|---|---|---|---:|---:|
| step1 | official | `dfbe3d27e9198bab9f5465044adef3183d28401da2f5147533f59c825c5bdd9e` | `3:55.19` | `29,295,756 KB` |
| step1 | integrated | `ba8239ed99b4dd8f4114bedd126ba960cf0107ef1c98eab2876b2d405d3a91a0` | `3:33.93` | `29,194,416 KB` |
| step1 | comparison | `e2f68510acc3615fca78f7c1a7fe2bd8ff3467eb2e66d36fdc790bca8868fc20` | n/a | n/a |
| step2 | official | `e7bf3aff0c87d16fa1e53e7ed6a9b1d708717aa7a2d413dbed213bbb9b964fc9` | `3:49.75` | `29,292,300 KB` |
| step2 | integrated | `f462b1feaccc4d139c2bec9e7012ea09fad55134e42f398473cdf353b78e3d85` | `3:16.56` | `29,194,452 KB` |
| step2 | comparison | `e2f68510acc3615fca78f7c1a7fe2bd8ff3467eb2e66d36fdc790bca8868fc20` | n/a | n/a |

For all three FP32 windows, `normalized_actions_max_abs` and
`trajectory_max_abs` are exactly `0`. The identical comparison SHA is expected:
the compact verdict has the same keys and all-exact values for every window.

The official command template was
`scripts/parity/verify_drivemoe_official_weight.py --config <upstream-open-loop.yaml>
--checkpoint <released-checkpoint> --pretrained-model <PaliGemma> --work-dir
<one-window-root> --statistics <b2d_statistics.json> --output <official-json>
--split val --seed 42`; the integrated template was
`scripts/parity/verify_drivemoe_integrated_weight.py --config
cfgs/drivemoe/bench2drive_open_loop_eval.yaml --config <window-overlay>
--output <integrated-json> --seed 42`. Both were run in the same environment
with `TF_ENABLE_ONEDNN_OPTS=0` and `PYTHONHASHSEED=42`.

### Released horizon 10 is not the paper horizon 20 result

The released `DriveMoE_base_bf16.pt` metadata and maintained open-loop
evaluation config use `horizon_steps=10` and `cond_steps=5`. The official
open-loop training launchers used for the paper set `horizon_steps=20`.

Therefore the BF16 and FP32 `EXACT_PASS` results prove integration parity for
the released horizon-10 artifact on one matching horizon-10 window. They do not
reproduce the paper's horizon-20 checkpoint, output shape, dataset-wide metric,
or paper number. A horizon-20 paper comparison requires a matching horizon-20
official checkpoint and data preprocessing; changing only the config would
violate the checkpoint contract.

## UniDriveVLA

### Assets, code, and runtime

The target is the released Stage-3 2B checkpoint on nuScenes validation. The
upstream checkout is `xiaomi-research/unidrivevla` at
`a93c175af893b35dc16618e659eca4d18bb1ec86`, and the authoritative native config
has SHA-256
`a32d9ae7bc9ae869e558874cf3f1a276b17487c0308ff0f79bb8273a3c3599e5`.

| Asset | Path | SHA-256 / status |
|---|---|---|
| Raw nuScenes | `/file_system/goosefsx/public_data/nuScenes` | **READY** |
| Stage-1 VLM | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Nusc_Base_Stage1` | main `model.safetensors`: `b811d2a8e4528d10d9d98d1fa414e4873b8f9b8bed07877177e2f8b994d365e7` |
| Stage-3 2B overlay | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Stage3_Nuscenes_2B.pt` | `3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db` |
| OccVAE | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/occvae_latest.pth` | **READY**, identity recorded in each artifact |
| Native two-sample info | `output/parity/unidrive_minimal_scene_20260831/data/infos/nuscenes_infos_val.pkl` | `fbd219ccf8cb6d7c9d2f9dc80ddc9206140597846e7ae9509beacf0c4bee68e5` |
| VAD temporal info | `output/parity/unidrive_minimal_scene_20260831/data/infos/vad_nuscenes_infos_temporal_val.pkl` | `76c232b7567970a2332d1fa192af386d6549f896ea5ea5f17658397442c9d3e7` |
| Detection anchor | `output/parity/unidrive_minimal_scene_20260831/data/kmeans/kmeans_det_900.npy` | `a6c247bc5117804fefdf4340d1f700d8fd5be001f8169dfdd6596e6f7edc2bda` |
| Map anchor | `output/parity/unidrive_minimal_scene_20260831/data/kmeans/kmeans_map_100.npy` | `17a8533d1bf204c81452ed8ec165a8a54bc9e72914df31ee5921f48c28bb72ea` |
| Motion anchor | `output/parity/unidrive_minimal_scene_20260831/data/kmeans/kmeans_motion_6.npy` | `39e9179aaedfafe0d846ca43f0b0aeb3ab2063f719d59d0ca00019e44e14a92c` |

The dedicated environment is
`/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwmdrivevla-unidrivevla`.
The recorded execution stack is Python 3.10.21, NumPy 1.22.4, PyTorch 2.5.1,
CUDA 12.4, cuDNN 9.1, MMCV 1.7.2, MMDetection 2.26.0,
MMDetection3D 1.0.0rc6, Transformers 4.57.1, DeepSpeed 0.14.4, and
FlashAttention 2.7.4.post1. All four runs used the same physical H20 GPU UUID
`1fff7594-bfe7-4a50-b305-93b272af654d`.

### Controlled comparison contract

The ordered scene prefix is scene
`e7ef871f77f44331aefdebc24ec034b7`, samples
`fd8420396768425eabec9bdddf7e64b6` and
`6eb8a3ff0abf4f3a9380a48f2a0b87ef`. Each runner uses batch size 1, base seed
0, resets Python/NumPy/Torch CPU/Torch CUDA RNGs immediately before each native
forward, and invokes the native detector with `return_loss=False` and
`rescale=True`. The first sample starts fresh and the second carries the
official temporal banks.

The v3 artifact contract captures and validates:

- released checkpoint and asset identities, first-load evidence, complete
  parameter/buffer manifests, dtype manifests, and native source identities;
- actual model-boundary image, projection, image-size, timestamp, history,
  command, metadata transforms, ground-truth-only exclusions, and camera order;
- actual invocation arguments and proof that framework-private temporal
  metadata did not reach the official model;
- detection, map, ego temporal-bank calls and cache state;
- raw stage-2 tensors plus decoded planning, detection, map, and motion output.

Both independent official/framework pairs pass the v3 contract. For both
samples, all model-boundary inputs are byte-exact, and the weight state, dtype
state, backend flags, seed policy, temporal policy, invocation, and execution
context are equal.

The framework runs used:

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwmdrivevla-unidrivevla/bin/python \
  scripts/parity/verify_unidrivevla_integrated_weight.py \
  --config cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml \
  --config output/parity/unidrivevla_stage3_2b_20260831/config/paths.yaml \
  --config output/parity/unidrivevla_stage3_2b_20260831/config/fixed_F.yaml \
  --output <F_integrated_output> --seed 0 --samples 2 \
  --scene-token e7ef871f77f44331aefdebc24ec034b7 --batch-size 1
```

The official runs used `scripts/parity/verify_unidrivevla_official_weight.py` with the
same CUDA/RNG environment and sample arguments, plus the upstream root, native
Stage-2 config, released Stage-3 checkpoint, Stage-1 VLM, OccVAE, raw nuScenes,
the two info files, three-anchor directory, and official Qwen overlay listed in
the asset table. The zero-tolerance verdict used
`scripts/parity/unidrivevla_strict_parity.py --atol 0 --rtol 0`.

### Integration defects fixed before the final runs

The comparison found and fixed real integration defects rather than weakening
the comparator:

1. Released nuScenes evaluation now preserves the native float32 future
   trajectory/mask bytes and VAD history instead of reconstructing them from a
   resampled canonical trajectory.
2. The released Stage-3 path supplies the exact official key set, omits
   evaluation-dead `focal`, uses official FP32/mixed-dtype execution, and
   reproduces `return_loss=False, rescale=True`.
3. Temporal sample identity is retained privately by the wrapper, removed at
   the native boundary, and the official fresh/carry sequence is observed by
   hooks rather than inferred from final output.
4. The nuScenes pose conversion now matches `pyquaternion` exactly. The old
   generic converter always renormalized an already-unit quaternion and used a
   different algebraic formula, changing `T_global` by up to
   `2.66e-15` and `T_global_inv` by `1.25e-12`. Those two input fields are now
   byte-exact.
5. Native-extension import state is preserved safely across the isolated
   runtime transaction, the official backend defaults are restored explicitly,
   and the released checkpoint stays on Torch's restricted weights-only loader.

The first four behavior groups are covered by commits `241bc74`, `3f796b5`,
`3b19611`, `81fd2d3`, and `ae86edd`; runtime hardening is `6604ac3`.

### Output result and repeatability boundary

Zero-tolerance output comparison is **not** an `EXACT_PASS`. Both paired
comparisons stop at the first different native temporal-cache digest. Crucially,
the two independent official runs also disagree with each other despite equal
inputs, weights, seed, invocation, and environment. The published default has
`deterministic_algorithms_enabled=False` and `cudnn_deterministic=False`, and its
custom CUDA path does not provide cross-process bitwise reproducibility.

Final planning trajectory differences, in metres:

| Pair | Sample 0 max / mean | Sample 1 max / mean |
|---|---:|---:|
| official run 1 vs official run 2 | `0.007460 / 0.002314` | `0.009269 / 0.001895` |
| framework run 1 vs framework run 2 | `0.012783 / 0.003625` | `0.005298 / 0.001806` |
| official run 1 vs framework run 1 | `0.007777 / 0.001974` | `0.005470 / 0.001624` |
| official run 2 vs framework run 2 | `0.003029 / 0.000776` | `0.011735 / 0.002369` |

The paired official/framework planning errors therefore fall inside the
observed same-side repeatability envelope. Representative raw decoder fields
show the same pattern: for example, sample-0 final detection regression differs
by `0.25--0.50` across official repeats, framework repeats, and paired runs;
sample-1 differs by `98.0--98.5` in all three comparison types after temporal
carry changes the Top-K ordering. Decoded detection/map arrays must not be
compared by row index after such ordering changes; even official-vs-official
does not preserve that order.

This establishes that the repaired framework feeds and invokes the official
model correctly, and that its sampled planning variation is not larger than
the observed implementation self-variation. It does **not** prove bitwise
output equality, a full-split metric tolerance, or a paper-number reproduction.
A metric-level claim requires at least two full official and two full framework
validation runs, with confidence intervals or an agreed metric tolerance. A
deterministic CUDA replacement would be a separate implementation and must not
be presented as the unmodified official evaluation path.

### Retained artifacts

Experiment root:
`/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/output/parity/unidrivevla_stage3_2b_20260831`.

| Artifact | SHA-256 |
|---|---|
| `O_official_v3_run1/parity_tensors.pt` | `0003e76c17817e673cd27c77a94575d6ecd0a29b545879f3d335526a2899daba` |
| `O_official_v3_run2/parity_tensors.pt` | `791030a37a2a5b756ffd7a291ec1c0920daa036f2d6697d12f1cacce501dcc0a` |
| `F_integrated_v3_fix1/parity_tensors.pt` | `cf8efe2a3c50b6eb8d03b2cdf56f5d4df9cc6ebac73096154eba149007fe1721` |
| `F_integrated_v3_fix2/parity_tensors.pt` | `2a0dfde29fc795e4a10b277eef461d5e4733b5c03ffe5a59b82b1ae9bd3f858e` |
| `comparison_v3_fix1.json` | `c90e67c307fd54b970306fa5ab5cb1d61e7881a21173b91a4446c3c435c86cf0` |
| `comparison_v3_fix2.json` | `c90e67c307fd54b970306fa5ab5cb1d61e7881a21173b91a4446c3c435c86cf0` |

The two strict comparison JSON files are identical because both correctly
report the same first failing condition: sample-0 temporal observation differs.
The tensor artifacts and their independent hashes are the detailed evidence.

## Remaining evidence checklist

- [x] Record the DriveMoE checkpoint SHA-256, physical GPU, exact overlay path,
      and command templates.
- [x] After committing the BF16 dtype regression fix, rerun the project suite
      explicitly with `python -m pytest -q tests` at the resulting commit.
- [x] Commit the DriveMoE fix (`6e860f1`).
- [x] Produce/hash the two UniDriveVLA info files and three K-means anchors.
- [x] Finish and record the dedicated UniDriveVLA environment.
- [x] Run two independent official/framework UniDriveVLA same-scene native
      comparisons and retain all four tensor artifacts.
- [x] Record the upstream nondeterminism boundary instead of claiming a false
      bitwise pass.
- [ ] Run repeated full-split UniDriveVLA evaluation before claiming metric or
      paper-number parity.

No credentials are stored in this record.
