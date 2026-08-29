# OpenDriveVLA nuScenes Online Reader Design

## Goal

Run the official OpenDriveVLA nuScenes validation path through the unified
`tools/inference.py` entry point without requiring pre-generated per-sample
`uniad_results_for_vlm/*.pth` files, while retaining those files as an optional
acceleration path.

## Current gap

The framework already has a generic `NuScenesRawReader`, and the OpenDriveVLA
processor already accepts either raw native `uniad_data` or cached
`result_track`/`result_seg` features.  The missing link is in the
OpenDriveVLA-specific reader: it always resolves `uniad_feature` from
`FEATURE_ROOT` and therefore cannot reproduce the official default online
inference path.

## Design

`OpenDriveVLAReader` will expose an explicit `FEATURE_MODE`:

- `online` (default): build the native UniAD input for the current sample using
  the official nuScenes test pipeline in memory.
- `cache`: retain the existing `{sample_id}.pth` loader and validation rules.

The reader owns mode selection and produces the existing field
`uniad_feature`.  A small OpenDriveVLA data module owns the model-specific
online preprocessing so that the generic `NuScenesRawReader` remains
dataset-neutral.  `DatasetTemplate` continues mapping `uniad_feature` to
`features.uniad`, and `OpenDriveVLAProcessor` continues distinguishing native
input from cached features without a new public sample schema.

The online implementation is copied from the released OpenDriveVLA/UniAD
inference data path and namespaced under `cwmdrivevla.models.opendrivevla`.
Runtime inference must not add the external `third_party/OpenDriveVLA` checkout
to `sys.path`; that checkout remains the parity oracle used by tests on the
development machine.

## Configuration

Official online inference uses:

```yaml
SOURCE:
  TYPE: opendrivevla
  FEATURE_MODE: online
  ANN_FILE: /path/to/nuscenes_infos_temporal_val.pkl
  CONTEXT_CACHE: /path/to/cached_nuscenes_info.pkl
```

Optional cached inference uses:

```yaml
SOURCE:
  TYPE: opendrivevla
  FEATURE_MODE: cache
  FEATURE_ROOT: /path/to/uniad_results_for_vlm/val
  FEATURE_TEMPLATE: "{sample_id}.pth"
  FEATURE_REQUIRED: true
```

`FEATURE_ROOT` is invalid in online mode when paired with
`FEATURE_REQUIRED: true`, because silently switching data semantics would make
parity failures hard to diagnose.

## Error handling

- Unsupported `FEATURE_MODE` values fail during reader construction.
- Online mode reports missing OpenDriveVLA/MMDetection dependencies with an
  actionable environment message.
- Cache mode preserves the current missing-file error and never falls back to
  the upstream private rsync path.
- Online output is checked for the keys required by the UniAD vision tower
  before it reaches the model.

## Verification

1. Unit tests cover default online selection, explicit cache selection,
   missing cache behavior, and canonical `features.uniad` propagation.
2. On the development machine, compare one sample produced by the unified
   reader with the official `LLaVANuScenesDataset`: keys, tensor shapes, dtypes,
   metadata, and numeric values.
3. Run the same deterministic 100-sample shard through official code and the
   unified framework on two GPUs, then compare parsed trajectories and official
   planning metrics.

