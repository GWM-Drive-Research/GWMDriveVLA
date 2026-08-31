# UniDriveVLA Lossless Native-Input Parity Design

## Status

Proposed on 2026-08-31 after the user approved continuing with the recommended
canonical-plus-lossless-source approach.  Written review is required before
implementation.

## Objective

Make the maintained UniDriveVLA Stage-3 nuScenes inference route invoke the
pinned official native model with the same ordered samples, native batch
values, call flags, precision policy, weights, and temporal-state transitions,
while preserving the framework's existing canonical reader/Processor boundary.

The normal custom-model path remains unchanged: model authors consume canonical
samples and do not need to understand official nuScenes info-PKL conventions.
Only an adapter that requires bit-exact reproduction uses the optional lossless
source evidence.

## Verified upstream contract

The pinned upstream `unidrivevla_stage2_2b.py` validation pipeline collects:

- `img`, `timestamp`, `projection_mat`, and `image_wh`;
- `ego_status`, `gt_ego_fut_cmd`, `gt_ego_fut_trajs`,
  `gt_ego_fut_masks`, and `hist_traj`;
- `T_global`, `T_global_inv`, and `timestamp` in `img_metas`.

It does not collect `focal` for validation.  The detector is invoked with
`return_loss=False, rescale=True`.

The upstream converter writes `gt_ego_fut_trajs` as a `(6, 2)` float32
per-step offset in the nuScenes lidar convention `x_right_y_forward`, and
`gt_ego_fut_masks` as `(6,)` float32.  The upstream dataset, annotation loader,
and Sparse4D adaptor preserve those values and only tensorize/stack them, so
the native model receives `[1, 6, 2]` and `[1, 6]` float32 tensors with the
original payload bytes.

The current framework reader converts that trajectory through cumulative
positions and a coordinate swap, casts the mask to bool, and later differences
the positions again.  That route is mathematically close but not reversible at
the bit level; a real sample already measured a `9.313225746154785e-10` maximum
round-trip error.  The current UniDrive processor also targets the wrong native
coordinate convention, sends a validation-only `focal` value that upstream
does not collect, and omits the future trajectory.

The official UniDrive dataset uses the VAD info only to obtain
`gt_ego_his_trajs`.  The current generic `merged.update(context)` can instead
replace cameras, pose, status, command, future labels, and other primary
record fields.  That broad overlay is not an equivalent implementation.

The public Stage-3 framework config currently enables global BF16 model casting
and AMP.  The official route retains its native mixed parameter dtypes and has
no outer inference autocast.  The already-tested parity override
`AMP: false, MODEL_DTYPE: null` is the required public default for this
experiment.

## Considered approaches

### 1. Canonical values plus optional lossless source evidence — selected

Keep normalized absolute/forward-left planning values for ordinary consumers,
and retain the original self-described trajectory and mask under an optional
planning `source` object.  A model-specific Processor may use that object only
when it remains valid and exactly matches the native contract.

This keeps dataset conventions out of normal models, avoids another runtime
dependency on the upstream checkout, and gives strict adapters a lossless path.

### 2. Run the complete upstream dataset pipeline inside the adapter — rejected

This would align inputs quickly, but it would make `third_party` a runtime
dependency and duplicate dataset ownership outside the framework reader.  It
contradicts the accepted unified-model architecture.

### 3. Ignore inference-dead GT and extra arguments — rejected

The pinned Stage-3 head currently reads the GT trajectory only inside a
constant-false oracle branch, and validation `focal` does not affect its output.
Ignoring them could demonstrate output equivalence but could not support a
claim that the official invocation surface is reproduced.

## Data contract

`targets.planning` keeps its existing canonical fields and may additionally
contain:

```text
source:
  format: nuscenes_info.gt_ego_fut_trajs
  trajectory: float32[T, 2]
  mask: float32[T]
  representation: offset
  coordinate_system: x_right_y_forward
  interval_seconds: 0.5
```

Absence of `source` means that no lossless source claim is available.  There is
no mutable `valid` boolean that can accidentally remain true.

The nuScenes info reader creates the source object before canonical conversion.
`PlanningTask` copies it only when it does not resample or otherwise change the
trajectory horizon.  Any transform that changes the canonical trajectory or
mask, including `RandomTrajectoryJitter`, removes `source`.  This makes stale
source evidence fail closed.

The generic trajectory converter gains an identity fast path only when source
and target representation and coordinate-system names are already identical.
It returns a dtype-preserving copy and performs no cumulative sum, coordinate
swap, or differencing.  Non-identity conversion retains the existing canonical
conversion behavior.

No new top-level canonical sample section is introduced, and consumers that do
not inspect `targets.planning.source` remain unaffected.

## Context overlay

`NuScenesInfoReader` accepts an optional `SOURCE.CONTEXT_FIELDS` list.  When it
is present, only those keys are copied from the token-matched context row.
Missing selected keys do not delete primary values.  Invalid or non-string
field names fail during reader construction.

The UniDriveVLA Stage-3 experiment declares:

```yaml
SOURCE:
  CONTEXT_FIELDS: [gt_ego_his_trajs]
```

This reproduces the official VAD merge.  Existing OpenDriveVLA configurations
without `CONTEXT_FIELDS` retain their current context behavior, so this change
does not silently alter a separate integration.

## UniDriveVLA Processor contract

For released Stage-3 nuScenes evaluation, the Processor:

1. requires an unmodified planning source with the expected format,
   representation, coordinate system, interval, shape, and float32 payload;
2. passes the source trajectory and mask without numeric conversion;
3. emits only the keys collected by the pinned official test pipeline, plus
   the framework-private temporal identity before the wrapper removes it;
4. omits `focal` during evaluation;
5. preserves the already-characterized official image resize/crop, projection,
   history, command, status, camera order, timestamp, and temporal behavior.

Training and non-release smoke configurations may fall back to conversion from
canonical planning values.  Their native target is explicitly
`x_right_y_forward` with `offset` representation, and the mask is float32.
The released Stage-3 evaluation route never silently falls back: missing or
stale lossless evidence raises an actionable error before model execution.

## Model invocation and precision

The maintained UniDriveVLA wrapper calls the native detector with
`return_loss=False, rescale=True` during evaluation.  The strict evidence
runner records and compares these invocation flags in addition to the native
batch.

Framework-only temporal identity is carried in
`img_metas._cwmdrivevla_temporal` until the wrapper decides whether to reset or
carry state, then removed before the native call.  The strict runner resolves
sample/scene/token-chain identity from that private object when the official
metadata surface has no corresponding outer fields.  If both representations
exist, any conflict is an error.  Captured native-call metadata must prove that
the private object itself did not reach upstream code.

The public Stage-3 inference config uses `TRAINER.AMP: false` and
`TRAINER.MODEL_DTYPE: null`.  It keeps the official model's mixed parameter and
buffer dtypes.  Backend flags, actual loaded state tensors, CUDA extension,
source inventories, and per-sample RNG resets remain part of the existing
strict parity contract.

## Pose precision

The framework already retains the relevant transforms in float64 until the
official native conversion boundary.  Mathematical equivalence is not assumed
to imply byte equality: real-record tests compare `T_global`, `T_global_inv`,
projection matrices, and timestamps against the official pipeline.

No second raw-pose provenance path is added speculatively.  If the real-record
test identifies a byte mismatch, the earliest differing pose construction is
fixed narrowly and documented before another model run.

## Error handling

- Released Stage-3 evaluation rejects missing, stale, wrong-shape, wrong-dtype,
  wrong-coordinate, wrong-representation, or wrong-interval source evidence.
- Selective context overlay rejects malformed `CONTEXT_FIELDS` configuration.
- The Processor rejects unexpected evaluation keys instead of forwarding an
  accidental superset to the native model.
- Strict comparison rejects different invocation flags, input fields, tensor
  dtypes/bytes, model state, temporal cache chains, or raw/final outputs.
- Diagnostic tolerance results never become a passing exit status;
  `EXACT_PASS` remains the only success state.

## Verification

### Dependency-light tests

- the info reader preserves both canonical planning values and exact source
  payloads;
- `PlanningTask` retains source only without resampling and drops it when the
  horizon changes;
- trajectory jitter invalidates source evidence;
- identity conversion preserves float32 payload bytes, including signed zero;
- selective context overlay changes only `gt_ego_his_trajs` for UniDrive;
- released Stage-3 eval emits the exact official key set, dtypes, shapes, and
  values, with no `focal`;
- missing or stale source evidence fails closed;
- the wrapper passes `return_loss=False, rescale=True`;
- strict identity extraction accepts the private wrapper identity only as a
  fallback, rejects outer/private conflicts, and verifies its removal before
  the native call;
- the public config preserves official mixed precision;
- strict artifacts compare invocation flags as well as native tensors.

### Server-backed gate

On one fixed H20 GPU, run the pinned upstream and maintained framework paths
with the same Stage-3 checkpoint, Stage-1 VLM, supplied OccVAE, native/VAD info,
anchors, seed, and two consecutive real nuScenes samples.  Require:

- identical artifact contracts and asset/state/source identities;
- byte-identical native inputs and invocation flags;
- byte-identical raw Stage-2 decoder outputs and final `img_bbox` outputs;
- byte-identical pre/post state for every active temporal-bank slot and a valid
  cross-frame cache chain;
- comparator status `EXACT_PASS` with `atol=0, rtol=0`.

Repeat both sides once to distinguish framework divergence from nondeterminism.
This gate proves sampled official-weight inference parity, not full-validation
metric parity or independent provenance of the externally supplied OccVAE.

## Files in scope

- `cwmdrivevla/datasets/nuscenes/readers/_shared.py`
- `cwmdrivevla/datasets/nuscenes/readers/info.py`
- `cwmdrivevla/datasets/tasks/planning.py`
- `cwmdrivevla/datasets/transforms/trajectory.py`
- `cwmdrivevla/models/unidrivevla/processor.py`
- `cwmdrivevla/models/unidrivevla/unidrivevla.py`
- `cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml`
- strict parity tools and focused reader/processor/model tests
- the existing DriveMoE/UniDriveVLA experiment record

## Non-goals

- importing the upstream dataset pipeline at framework runtime;
- changing BaseTrainer or adding a UniDrive-specific trainer;
- changing evaluator ownership or claiming full nuScenes metric parity;
- reproducing UniDrive training, DeepSpeed, EMA, co-training, or Bench2Drive;
- weakening the canonical sample contract for models that do not require
  source evidence.
