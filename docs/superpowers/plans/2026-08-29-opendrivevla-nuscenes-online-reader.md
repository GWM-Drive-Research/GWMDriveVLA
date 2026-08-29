# OpenDriveVLA nuScenes Online Reader Implementation Plan

**Goal:** Make raw/online nuScenes inference the default OpenDriveVLA path and
keep pre-generated UniAD feature files as an optional cache.

**Architecture:** `OpenDriveVLAReader` selects `online` or `cache`.  A
model-scoped adapter builds the official native UniAD batch in online mode and
returns it through the existing `uniad_feature -> features.uniad` contract.
The processor and model forward interfaces remain unchanged.

## Task 1: Lock the reader contract with tests

**Files:**

- Modify: `tests/test_nuscenes_readers.py` or add a focused reader test file.
- Test: online is the default, cache is explicit, invalid modes fail early,
  and cache missing-file behavior is preserved.

Run the focused tests and confirm they fail before implementation.

## Task 2: Add the online native-data adapter

**Files:**

- Add: `cwmdrivevla/models/opendrivevla/data/` inference-only data modules.
- Modify: `cwmdrivevla/datasets/nuscenes/readers/opendrivevla.py`.

Port only the released test-time UniAD data path needed to construct `img`,
`img_metas`, `l2g_r_mat`, `l2g_t`, timestamp, map/occupancy, and planning
fields.  Keep imports within the framework namespace.  Validate the native
mapping before returning it as `uniad_feature`.

## Task 3: Update the official inference configuration

**Files:**

- Modify: `cfgs/opendrivevla/nuscenes_inference.yaml`.
- Modify: `docs/2.prepare_dataset.md` and/or `docs/5.evaluation.md`.

Make `FEATURE_MODE: online` the documented official path.  Document the cache
mode as optional and list required temporal/context metadata and evaluation GT.

## Task 4: Local verification

Run focused reader/processor tests, then the complete lightweight test suite.
Check that cached OpenDriveVLA and NAVSIM behavior is unchanged.

## Task 5: Development-machine parity and smoke tests

Sync the branch to the qian.zhou checkout.  In the cloned OpenDriveVLA
environment:

1. Compare official and framework-native input for the same validation token.
2. Launch deterministic two-GPU inference on 100 validation samples.
3. Run official scoring once the released ground-truth bundle is present.
4. Record commands, versions, sample IDs, logs, and comparison results under
   `docs/experiments/`.

## Task 6: Deliver

Review the diff, commit the verified changes, push
`codex/fix-release-readiness`, and synchronize the development-machine checkout.

