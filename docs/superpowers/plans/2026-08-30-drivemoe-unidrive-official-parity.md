# DriveMoE and UniDriveVLA Official-Weight Parity Plan

**Goal:** Determine, with saved same-sample evidence, whether the framework and
the released upstream implementations produce the same inference results from
the released DriveMoE and UniDriveVLA weights.

**Architecture:** Use each upstream repository as the oracle, but feed the
upstream and framework paths the same ordered native sample and the same random
state.  Compare the native tensors before serialization and then compare the
framework prediction artifact.  Keep downloads, extracted routes, generated
metadata, logs, and tensor dumps under `output/parity/`; do not modify the raw
public datasets or third-party source trees.

## Task 1: Freeze the comparison contract

**Files:**

- Inspect: `third_party/DriveMoE/src/agent/drivemoe/eval.py`.
- Inspect: `cwmdrivevla/models/drivemoe/`.
- Inspect: `third_party/unidrivevla/nuScenes/projects/mmdet3d_plugin/`.
- Inspect: `cwmdrivevla/models/unidrivevla/`.
- Add: `docs/experiments/2026-08-30-drivemoe-unidrive-official-parity.md`.

- [ ] Record repository commit, checkpoint SHA-256, environment/package
      versions, CUDA devices, sample identifiers, and every launch command.
- [ ] Seed Python, NumPy, TensorFlow where applicable, and Torch CPU/CUDA.
- [ ] Use batch size 1 and one process for the strict tensor comparison so both
      stochastic diffusion heads consume an identical random stream.
- [ ] Compare native outputs first; JSON/JSONL equality is only a secondary
      serialization check.

## Task 2: Build a minimal official DriveMoE validation slice

**Files:**

- Source archive:
  `/file_system/goosefsx/public_data/dataset/Bench2Drive-Base/NonSignalizedJunctionLeftTurnEnterFlow_Town12_Route949_Weather13.tar.gz`.
- Download from:
  `https://huggingface.co/rethinklab/DriveMoE/tree/main/labels`.
- Generate under:
  `output/parity/drivemoe_official_weight_20260830/`.

- [ ] Verify the selected route belongs to upstream `VAL_LIST`.
- [ ] Download the matching camera and scenario label JSON files and save their
      hashes.
- [ ] Extract only that 76 MB validation route into the parity workspace.
- [ ] Run upstream `generate_action.py` and `window.py` with history 5 and
      horizon 10, matching the released checkpoint metadata.
- [ ] Validate that the generated window references seven ordered camera inputs
      and the same camera/scenario route IDs expected by both paths.

## Task 3: Run DriveMoE upstream-versus-framework inference

**Files:**

- Checkpoint:
  `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/DriveMoE/DriveMoE_base_bf16.pt`.
- PaliGemma:
  `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/DriveMoE/paligemma-3b-pt-224`.
- Upstream config: `third_party/DriveMoE/config/eval/DriveMoE/open_loop.yaml`.
- Framework config: `cfgs/drivemoe/bench2drive_open_loop_eval.yaml`.

- [ ] Prepare an isolated DriveMoE environment without altering the existing
      OpenDriveVLA or AutoVLA environments.
- [ ] Load one generated official window once, snapshot the complete RNG state,
      and invoke the upstream and framework-native model paths from that same
      process after restoring the snapshot.
- [ ] Compare normalized action, denormalized/recovered trajectory, camera ID,
      and scenario ID.  Report exact equality plus maximum absolute error.
- [ ] Repeat on at least three windows from the route; run a two-GPU framework
      smoke test separately to verify distributed launch, not strict RNG parity.

## Task 4: Supply the official UniDriveVLA nuScenes assets

**Files:**

- Raw data: `/file_system/goosefsx/public_data/nuScenes`.
- Upstream instructions: `third_party/unidrivevla/docs/data_preparation.md`.
- Generate/link under: `third_party/unidrivevla/nuScenes/data/` or a parity
  workspace symlinked to the raw dataset.

- [ ] Download the official evaluation metadata from the Google Drive folder
      linked by upstream, including temporal validation information and
      planning/segmentation ground truth when supplied.
- [ ] Run upstream `scripts/create_data.sh` only for missing info files.
- [ ] Run upstream `scripts/kmeans.sh` to create
      `kmeans_det_900.npy`, `kmeans_map_100.npy`,
      `kmeans_motion_6.npy`, and `kmeans_plan_6.npy` when they are not present
      in the official bundle.
- [ ] Hash every generated/downloaded asset and verify sample count, token
      ordering, timestamps, and scene boundaries.

## Task 5: Run UniDriveVLA upstream-versus-framework inference

**Files:**

- Stage-3 checkpoint:
  `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Stage3_Nuscenes_2B.pt`.
- Stage-1 VLM:
  `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Nusc_Base_Stage1`.
- OccVAE:
  `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/occvae_latest.pth`.
- Upstream config:
  `third_party/unidrivevla/nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py`.
- Framework config: `cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml`.

- [ ] Clone a dedicated environment and install the exact upstream package
      versions; do not upgrade shared environments in place.
- [ ] Select an ordered complete-scene prefix and verify official/framework
      token order before model loading.
- [ ] With batch size 1, restore the same Torch RNG state before each native
      forward and reset temporal state at the same scene boundary.
- [ ] Compare final planning, detection boxes/scores/labels, map
      vectors/scores/labels, and any motion trajectories/scores present in
      upstream `img_bbox`.  Report shapes, exact equality, allclose tolerances,
      and maximum absolute errors field by field.
- [ ] Run a separate two-GPU framework smoke test on the same complete-scene
      prefix to validate distributed scheduling and artifact merging.

## Task 6: Diagnose only verified mismatches

- [ ] If a field differs, first localize the earliest divergence among reader,
      preprocessing, model input, RNG consumption, weight loading, temporal
      state, native decoder, and serialization.
- [ ] Add a failing focused regression test before changing framework code.
- [ ] Keep any model-specific fix inside its reader/processor/model adapter;
      do not special-case it in the generic inference runner.
- [ ] Re-run the same upstream/framework tensor comparison after each fix.

## Task 7: Verify and deliver evidence

- [ ] Run focused parity tests and the complete lightweight local test suite.
- [ ] Save logs, hashes, raw comparison summaries, GPU/process layout, runtime,
      and peak memory under `output/parity/`.
- [ ] Complete
      `docs/experiments/2026-08-30-drivemoe-unidrive-official-parity.md` with a
      separate conclusion for each model: strict parity, tolerance parity, or
      blocked, and the exact reason.
- [ ] Commit only reusable code/tests/docs; do not commit checkpoints, datasets,
      generated caches, credentials, or large inference outputs.

