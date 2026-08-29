# Unified Model Adapter Architecture Design

## Status

Approved in chat on 2026-08-29. This document defines the architecture for
replacing model-specific lifecycle implementations with one shared training
runner, one shared inference runner, and thin model adapters.

## Context

The repository already has useful shared boundaries for configuration,
datasets, distributed execution, canonical prediction records, and protocol
evaluation. The remaining lifecycle boundary is inverted: the model registry
selects a model-specific `Trainer`, and `tools/inference.py` also constructs
that trainer. Consequently each model trainer owns model construction,
upstream runtime activation, official checkpoint import, batch conversion,
forward execution, loss extraction, prediction decoding, optimizer policy,
and scheduler policy.

At the approved baseline, the shared trainer contains 529 lines while the four
model trainers contain 338 to 446 lines each. OpenStereo demonstrates the
desired default path: the common trainer owns the lifecycle, while ordinary
model trainers only construct a model that satisfies a stable computation
contract. GWMDriveVLA cannot use OpenStereo's exact `disp_pred` contract because
the four VLA integrations have heterogeneous inputs, outputs, tasks, and
upstream runtimes. It can use the same architectural principle through a
canonical adapter contract.

## Goals

1. Make training and inference lifecycle code independent of model identity.
2. Replace the four complex trainer subclasses with thin model adapters and
   isolated runtime/checkpoint helpers.
3. Preserve existing `tools/train.py`, `tools/inference.py`, and `tools/eval.py`
   command-line interfaces.
4. Preserve existing experiment YAML meaning and composition. A compatibility
   alias may accept existing `TRAINER` fields while the implementation moves to
   shared runners.
5. Preserve official checkpoint loading semantics and canonical prediction
   output for all four models.
6. Keep evaluation model-independent: evaluation consumes canonical prediction
   records and selects behavior by dataset, task, protocol, and version.
7. Migrate one model at a time behind regression tests so every intermediate
   commit remains usable.

## Non-goals

- Reimplementing upstream model architectures.
- Replacing the existing dataset Reader hierarchy.
- Changing metric formulas or adding a new GPU evaluation backend.
- Changing checkpoint file formats produced by the shared training runner.
- Removing model-specific dependency environments.
- Making mutually incompatible upstream packages coexist in one Python
  process.
- Renaming public commands or rewriting experiment configurations merely for
  style.

## Design Principles

### One lifecycle owner

Shared runners exclusively own iteration, device placement policy, autocast,
distributed synchronization, gradient accumulation, optimizer stepping,
checkpoint save/resume, record gathering, coverage validation, and output
writing. Model code must not reimplement those operations.

### Thin model boundary

A model adapter translates between canonical framework values and one native
model. It does not own epochs, dataloaders, distributed initialization, output
directories, logging, or metric orchestration.

### Preserve semantics, not upstream lifecycle

Official model construction, checkpoint mapping, native preprocessing, native
forward calls, and output decoding must retain their official semantics. The
upstream training or evaluation driver is not copied into the adapter.

### Explicit exceptional behavior

Model-specific optimizer groups and schedulers are represented as an optional
policy returned to the shared trainer. Process-level compatibility activation
and official checkpoint conversion live in named helper modules rather than
being hidden inside trainer constructors.

## Public Contracts

The shared adapter contract will be declared in
`cwmdrivevla/models/contracts.py`.

```python
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import torch

from cwmdrivevla.engine.contracts import LossResult, TaskPrediction


class ModelAdapter(Protocol):
    @property
    def module(self) -> torch.nn.Module: ...

    @property
    def native_device(self) -> torch.device: ...

    def training_step(
        self, canonical_batch: Mapping[str, Any]
    ) -> LossResult: ...

    def prediction_step(
        self, canonical_batch: Mapping[str, Any]
    ) -> list[TaskPrediction]: ...

    def optimizer_policy(self) -> "OptimizerPolicy | None": ...
```

`ModelAdapter` is the only model-specific object consumed by shared runners.
The adapter may internally compose a processor, native-forward callable, loss
adapter, and output adapter. Those internal pieces are not runner extension
points.

`OptimizerPolicy` is a small value object or callable that creates optimizers
and schedulers from the already constructed module. It cannot step gradients,
advance schedulers, or own training state.

The model registry will expose:

```python
def build_model_adapter(
    config: Mapping[str, Any],
    *,
    distributed: DistributedContext,
) -> ModelAdapter: ...
```

The registry maps canonical model names to adapter factories, not trainer
classes.

## Components

### Shared execution

- `cwmdrivevla/engine/trainer.py`: shared training lifecycle only.
- `cwmdrivevla/engine/predictor.py`: shared inference lifecycle, canonical
  record gathering, ordering, validation, and writing.
- `cwmdrivevla/engine/checkpoint.py`: framework checkpoint save/resume for
  module, optimizers, schedulers, scaler, and global step.
- `cwmdrivevla/engine/optim.py`: generic optimizer construction plus the
  `OptimizerPolicy` contract.

The current prediction methods in `Trainer` move to `Predictor`. Training and
inference may share focused record/device helpers, but neither runner inherits
from the other.

### Model integration

Each model package uses the same responsibility layout:

```text
cwmdrivevla/models/<model>/
  adapter.py          canonical ModelAdapter implementation
  runtime.py          idempotent upstream package/environment activation
  checkpoint.py       official checkpoint discovery and state mapping
  processor.py        canonical batch to native input conversion
  output_adapter.py   native output to canonical task predictions, when needed
```

Existing copied model implementation files remain in place. A package may omit
`output_adapter.py` when decoding is small enough to remain focused inside the
adapter. Runtime modules must expose explicit functions and must not mutate
process state at import time.

### Compatibility facade

Existing imports such as `AutoVLATrainer` may remain temporarily as deprecated
facades no larger than a small constructor that builds the corresponding
adapter and delegates to the shared `Trainer`. Public tools will not use these
facades. No model-specific trainer may contain native forward, loss, prediction,
optimizer, scheduler, checkpoint conversion, or compatibility-patch logic.

### Evaluation

`tools/eval.py` and `cwmdrivevla/evaluation` remain independent of model
adapters. They consume canonical records. A future online evaluation command
may connect `Predictor` output directly to the same evaluation suite, but that
is outside this refactor.

## Data Flow

### Training

```text
tools/train.py
  -> load merged config
  -> initialize distributed context
  -> build canonical dataloader
  -> build_model_adapter(config, distributed)
  -> Trainer(adapter, loader, distributed)
  -> adapter.training_step(canonical_batch)
  -> shared backward/step/scheduler/checkpoint lifecycle
```

### Inference

```text
tools/inference.py
  -> load merged config
  -> initialize distributed context
  -> build canonical dataloader
  -> build_model_adapter(config, distributed)
  -> Predictor(adapter, loader, distributed)
  -> adapter.prediction_step(canonical_batch)
  -> gather, validate, order, and write predictions.jsonl
```

### Evaluation

```text
tools/eval.py
  -> read predictions.jsonl
  -> select evaluator by dataset/task/protocol/version
  -> compute and write metrics.json
```

Evaluation never imports a model adapter or trainer.

## Model-specific Boundaries

### AutoVLA

- `runtime.py` resolves and scopes the official working directory and config.
- `checkpoint.py` selects the native or prediction submodule by maximum valid
  key/shape matches and reports matched, missing, and unexpected keys.
- `adapter.py` preserves SFT versus GRPO batch behavior, official prediction,
  loss extraction, generated language, and trajectory decoding.
- The official optimizer return shapes are normalized into `OptimizerPolicy`.

### DriveMoE

- `runtime.py` owns Hydra target rewriting, arithmetic resolver registration,
  and scoped working-directory behavior.
- `checkpoint.py` owns `_orig_mod` prefix handling and strict official state
  loading.
- `adapter.py` preserves native forward, action/language decoding, and loss.
- Parameter groups and cosine warmup behavior become an optimizer policy.

### OpenDriveVLA

- `runtime.py` owns the vendored MMDetection3D activation, Hugging Face local
  environment, matplotlib/lightning compatibility aliases, and official test
  mode activation.
- `checkpoint.py` owns official model loading without depending on Trainer.
- `adapter.py` preserves native autocast requirements, model inputs, official
  prompt/text path, and trajectory decoding.
- Inference must continue to match the already validated official temporal
  sample mapping and ordering.

### UniDriveVLA

- `runtime.py` owns project-flavor activation, MMCV/DeepSpeed compatibility,
  Qwen overlay activation, official config loading, and process isolation.
- `checkpoint.py` owns MMCV official checkpoint import.
- `adapter.py` preserves flavor-specific processing, native forward/loss, and
  `UniDriveVLAOutputAdapter` decoding.
- Parameter-wise learning-rate/decay groups and cosine scheduling become an
  optimizer policy.

## Distributed and Device Behavior

The refactor preserves the existing distributed algorithm. The shared runner
is the only owner of model placement, initialization broadcast, buffer
broadcast, gradient synchronization, record gathering, rank-zero validation,
and output writing. Adapters may inspect `native_device` but may not initialize
or finalize distributed process groups.

Every rank builds the same adapter from the same normalized config. Official
checkpoint import completes before the shared initialization synchronization.
Inference returns rank-local canonical predictions; only the shared predictor
gathers and orders records.

## Checkpoint Compatibility

Two checkpoint domains remain explicit:

1. **Official checkpoint**: imported by the model package's `checkpoint.py`
   while constructing the adapter.
2. **Framework checkpoint**: saved and resumed by shared engine code with the
   existing module/optimizer/scheduler/scaler/global-step payload.

The CLI meanings remain unchanged: a model config's `MODEL.CHECKPOINT` denotes
an official checkpoint, while `tools/train.py --resume` and
`tools/inference.py --checkpoint` denote framework checkpoints.

## Error Handling

- Missing or incompatible official assets raise `ModelConfigError` from the
  model factory before a runner starts iteration.
- An adapter returning a non-scalar loss or a non-list prediction fails at the
  adapter boundary with the model name in the error.
- Incompatible process-global runtimes fail explicitly and instruct the caller
  to run models in separate processes.
- Distributed rank errors continue to be broadcast so other ranks do not hang.
- Prediction coverage and duplicate IDs remain shared predictor errors.
- Official checkpoint reports remain available for manifests and diagnostics.

## Migration Strategy

Migration is incremental and keeps one behavior-preserving commit per stage:

1. Introduce adapter contracts, a fake adapter test fixture, shared Predictor,
   and registry support without migrating a production model.
2. Migrate OpenDriveVLA first because its current official temporal inference
   has a validated 100-sample parity reference.
3. Migrate AutoVLA and validate NAVSIM canonical predictions and PDMS scorer
   input compatibility.
4. Migrate DriveMoE and validate official checkpoint/action decoding behavior.
5. Migrate UniDriveVLA last because its two project flavors and process-global
   overlays carry the highest environment risk.
6. Change public tools to construct adapters directly, reduce legacy trainer
   files to compatibility facades, and update documentation.

No migration stage deletes the old implementation before the replacement has
passed its focused tests and parity check.

## Verification Gates

### Architecture tests

- The model registry returns an object satisfying `ModelAdapter`.
- `tools/inference.py` does not import or construct `Trainer`.
- `Predictor` performs distributed record gathering, coverage validation,
  deterministic ordering, and rank-zero writing with a fake adapter.
- Model-specific compatibility facades contain no lifecycle overrides.

### Existing regression tests

All existing dataset, processor, distributed, checkpoint, output-adapter,
evaluation, and manifest tests must remain green after every migration.

### Model parity tests

- Official checkpoint key-match reports remain identical before and after each
  migration.
- Fixed canonical batches produce the same decoded task records before and
  after migration.
- OpenDriveVLA retains the existing 100/100 temporal prediction parity result.
- AutoVLA retains official token-to-sample mapping and PDMS-compatible
  trajectories.
- DriveMoE retains action and language output values for fixed inputs.
- UniDriveVLA retains task keys, coordinates, intervals, and flavor-specific
  output filtering.

### Server smoke tests

For every environment that currently has its dependencies and official assets,
run a two-GPU `torchrun` smoke test through the unchanged public command. Verify
both ranks process disjoint samples, rank zero writes a complete deterministic
prediction file, and no model-specific Trainer is instantiated.

## Rollback

The pre-refactor committed baseline is fixed by branch
`codex/backup-pre-unified-adapter-refactor-20260829` at commit
`0ffc0359b3691d1551952985d02cafdbb98c59c8`. A complete working-tree archive,
including uncommitted cluster scripts and configuration, is stored outside the
repository at
`C:\Users\liyier\Desktop\GWMDriveVLA\backups\GWMDriveVLA-pre-unified-adapter-refactor-20260829.tar.gz`
with SHA-256
`0BBCB8B02785EF00749862D38583331944632C1AC0AC24F83AE8B37FB3F98989`.

Each migration commit is independently revertible. Rollback never requires
resetting or deleting the preserved worktree.

## Alternatives Considered

### Extract helper functions but retain complex trainers

This reduces duplication but leaves inference coupled to Trainer and permits
new lifecycle logic to accumulate in each model subclass. It does not solve the
root cause.

### Copy OpenStereo's model API exactly

Requiring every upstream VLA module to implement the same native `forward` and
`get_loss` signatures would modify or wrap large quantities of official model
code and would conflate heterogeneous tasks. The adapter boundary achieves the
same lifecycle uniformity without changing upstream implementations.

### Build a fully dynamic plugin platform

Entry-point discovery, third-party package installation, and cross-process
runtime negotiation are unnecessary for four repository-owned integrations.
An explicit lazy registry is easier to audit and sufficient for this release.
