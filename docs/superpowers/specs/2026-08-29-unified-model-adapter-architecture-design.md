# Unified BaseTrainer and Model Contract Architecture Design

## Status

Accepted on 2026-08-29.

This document supersedes the earlier mandatory model-adapter design. The
untracked implementation plan named
`2026-08-29-unified-model-adapter-refactor.md` was written for that rejected
design and must not be executed unchanged.

## Objective

Build an OpenStereo-style framework that integrates existing driving VLA
methods while also making new-model development simple:

> A normal custom model should only need to implement its model definition.
> The framework owns routine training, checkpointing, inference, distributed
> execution, and experiment plumbing. Model-specific processors or trainers
> exist only when the method genuinely requires them, and remain small.

## Context

The current framework has a useful set of boundaries for datasets, readers,
tasks, canonical predictions, and protocol evaluators. Those boundaries must
be preserved. The main architectural problem is the model integration layer:
each of the four methods currently carries a large trainer that repeats model
construction, device movement, precision handling, optimizer setup, checkpoint
loading, inference flow, and prediction conversion.

That duplication makes the framework hard to reason about and makes a new
model author learn framework internals before they can run an experiment. It
also increases the risk that framework inference silently diverges from the
official implementation.

The desired design follows OpenStereo's division of responsibility: a capable
base trainer owns common lifecycle behavior; a model owns model computation;
small optional extensions cover genuine algorithm-specific behavior.

## Goals

1. A conventional model can be added without editing a central registry.
2. A conventional model needs only `forward()` and, for training, `get_loss()`.
3. `BaseTrainer` owns the common train, inference, distributed, precision,
   optimizer, scheduler, logging, checkpoint, and prediction-output lifecycle.
4. Model-specific trainers override only narrow, documented hooks.
5. Existing official/internal model modules are reused rather than copied into
   large framework wrappers.
6. Full, model-grouped experiment configurations remain the reproducible unit.
7. Evaluation remains independent from model implementation and consumes only
   canonical predictions.
8. Official checkpoint compatibility and official inference behavior are
   preserved and explicitly tested.

## Non-goals

- Rewriting the official model architectures.
- Forcing all four methods into an identical native input or output schema.
- Hiding protocol-specific ground-truth or metric semantics inside a trainer.
- Claiming full-dataset metric parity before it has been measured.
- Removing an exceptional trainer when the official optimization algorithm
  genuinely needs one.
- Making `third_party` repositories runtime dependencies. They remain parity
  references and test or migration aids; maintained runtime code lives under
  `cwmdrivevla`.

## Design Principles

### Framework defaults first

The default path must be complete enough for a normal model. Optional extension
points are escape hatches, not required ceremony.

### Thin model entries

Each model entry composes the existing maintained modules. It must not become a
second copy of the official architecture. In particular, OpenDriveVLA code must
continue to reuse its `llava` and `projects` modules; DriveMoE must reuse its
nested native model packages; UniDriveVLA must reuse its existing flavor and
Qwen modules; AutoVLA must reuse its current SFT/GRPO/inference modules.

### Canonical boundaries

Readers produce canonical samples. A Processor may convert canonical samples
to a model's native batch. A Model performs computation and converts its native
output back to canonical task predictions. BaseTrainer pairs them with canonical
sample IDs to form prediction records. Protocol evaluators own metric semantics;
ground-truth providers or official devkits own ground-truth access.

### Exactness before cleanup

Behavior that affects official parity is migrated before it is simplified.
Checkpoint key domains, prompt formatting, temporal sampling, precision flags,
generation parameters, and output parsing must be covered by characterization
tests.

## Package Naming and Lazy Discovery

Every maintained model uses a deterministic package convention:

```text
cwmdrivevla/models/<model_name>/
  __init__.py
  <model_name>.py
  processor.py       # optional
  trainer.py         # optional
```

Examples:

```text
cwmdrivevla/models/opendrivevla/opendrivevla.py
cwmdrivevla/models/autovla/autovla.py
cwmdrivevla/models/drivemoe/drivemoe.py
cwmdrivevla/models/unidrivevla/unidrivevla.py
```

Generic names such as `model.py` and personal names such as `my_model.py` are
not used for integration entries.

Discovery is convention-based and lazy. `MODEL.NAME` accepts
`^[A-Za-z][A-Za-z0-9_]*$`; discovery lowercases it without deleting or
rewriting other characters. This preserves all four existing names while
rejecting dots, hyphens, path separators, and ambiguous punctuation instead of
silently mapping several inputs to one package.

The discovery sequence is:

1. Normalize `MODEL.NAME` to a safe canonical package name.
2. Import `cwmdrivevla.models.<name>.<name>` and resolve the exported
   `Model`, which must be a `BaseModel` subclass.
3. If `processor.py` exists, resolve its exported `Processor`.
4. If `trainer.py` exists, resolve its exported `Trainer`; otherwise use
   `BaseTrainer`.

There is no central `TRAINER_SPECS` table to edit. Package `__init__.py` files
must remain lightweight so importing one model does not import all model stacks.
Only a genuinely absent optional module is treated as absent. An import failure
inside an existing optional module is a real error and must propagate with its
cause; it must never be silently converted into “no processor” or “no trainer.”

External or intentionally non-standard packages may be registered at process
startup with string import specifications:

```python
register_model(
    "external_model",
    model="external_package.entry:Model",
    processor="external_package.processor:Processor",  # optional
    trainer="external_package.trainer:Trainer",        # optional
)
```

This is an escape hatch, not a registry edit required by built-in or
conventionally laid-out models. Duplicate normalized names fail explicitly.
`available_models()`, `trainer_class()`, and `build_trainer()` remain public;
`build_trainer()` keeps the signature consumed by the current train and
inference tools. `TRAINER_SPECS` is a temporary legacy implementation detail and
is removed after all four maintained integrations pass the convention path.

## BaseModel Contract

`cwmdrivevla.models.base.BaseModel` defines the minimal model-facing contract.
It stores the normalized framework config and model config, and is a normal
`torch.nn.Module`.

Construction uses the complete experiment config and the already-created
runtime context:

```python
@classmethod
def from_config(
    cls,
    config,
    *,
    device: torch.device,
    distributed: DistributedContext,
) -> "BaseModel":
    return cls(config)
```

This concrete default keeps ordinary models simple. OpenDriveVLA may use the
local rank/device for its Hugging Face device map, and UniDriveVLA may validate
the runtime world size, by overriding only `from_config`. BaseTrainer calls this
method before Processor construction, model device movement, and the initial
broadcast. Direct `Model(model_config)` guessing is not part of discovery.

Required for all models:

```python
def forward(self, batch):
    """Run native model computation and return a native output."""
```

Required only for training:

```python
def get_loss(self, output, batch):
    """Return the framework's scalar LossResult (with optional log terms)."""
```

`get_loss` is a concrete method that raises an actionable `NotImplementedError`
when the shared training path calls it. Therefore an inference-only model does
not implement a fake loss, while every trainable model still has a checked
contract.

Optional recipe bridge:

```python
def get_trainer_defaults(self) -> Mapping[str, Any]:
    return {}
```

Ordinary models ignore this concrete method. An official integration may expose
runtime-derived defaults that only become known after native construction, such
as UniDriveVLA `runner.max_iters`/grad clipping, AutoVLA precision/accumulation,
or OpenDriveVLA model-device ownership. BaseTrainer deep-merges these defaults
under the explicit `TRAINER` section: experiment YAML values always win. Runtime
limit precedence is `call/CLI max_steps`, then `call/CLI epochs` (which disables
an inherited max-step limit), then explicit `TRAINER.MAX_STEPS`, then a
model-provided max-step default. The method cannot change metric, dataset,
reader, task, or distributed-process ownership.

Default, non-abstract inference helper:

```python
def get_predictions(self, output, batch, canonical_batch=None):
    """Return one canonical TaskPrediction payload per input sample."""
```

In evaluation mode, a conventional model makes `forward()` return either
`list[TaskPrediction]` or `{"predictions": list[TaskPrediction]}`. The default
accepts those two forms. A method whose evaluation forward returns native text,
tokens, trajectories, or other outputs overrides only this method.

The model never creates JSONL records or owns sample IDs:

```text
Model.get_predictions -> list[TaskPrediction]
BaseTrainer + canonical samples -> list[PredictionRecord]
ProtocolEvaluator -> consumes PredictionRecord
```

Official pretrained weights are constructed or loaded by the model entry using
its maintained native loader before BaseTrainer moves or broadcasts the model.
This refactor does not introduce an underspecified generic pretrained loader.
Framework resume checkpoints remain the trainer's responsibility.

The wrapper must not unintentionally change official state-dict keys. A model
entry should subclass or directly own the native module where practical. When
composition is required, it must deliberately proxy `state_dict()` and
`load_state_dict()` or explicitly translate keys, with tests proving the result.
The proxy preserves the installed PyTorch-compatible forms of
`state_dict(destination=None, prefix="", keep_vars=False)` and
`load_state_dict(state_dict, strict=True, assign=False)`; it must not add a
wrapper prefix, and optimizer construction must operate on the native model so
parameter-to-optimizer-state identity remains stable.

Optional framework-checkpoint metadata uses two concrete, no-boilerplate model
hooks:

```python
def get_checkpoint_metadata(self) -> Mapping[str, Any]:
    return {}

def validate_checkpoint_metadata(
    self, metadata: Mapping[str, Any] | None, *, context: str
) -> None:
    return None
```

BaseTrainer stores a non-empty mapping under the reserved top-level
`model_metadata` key and calls the validator before changing model, optimizer,
scheduler, scaler, or step state. Before that hook, BaseTrainer verifies the
framework envelope contains mapping `model`, list/tuple `optimizers` and
`schedulers`, mapping `scaler`, and integer `global_step`; an official native
checkpoint cannot be passed accidentally to `--resume`. Empty metadata is
omitted, so existing models and checkpoints remain checkpoint-schema
compatible. A directly injected `torch.nn.Module` that does not inherit
BaseModel and has neither hook keeps no-op metadata behavior. Model-specific
official loaders may also accept their native checkpoint metadata layout, but
they must not confuse an official initializer/overlay with framework
`--resume`.

## Optional Processor Contract

A Processor exists only when canonical samples cannot be passed to the model
directly. It owns deterministic canonical-to-native conversion such as image
preprocessing, prompt construction, tokenization, and model-specific collation.

A Processor may be built from configuration alone or, when its tokenizer or
image processor belongs to the constructed model, through this explicit
classmethod convention:

```python
Processor.from_model(config, model)
```

Construction order is fixed: build the Model; discover the optional Processor;
call `Processor.from_model(full_config, model)` when the class overrides that
classmethod, otherwise call `Processor(model_config)`; if no Processor module
exists, use the identity `BaseProcessor`. This is class-based dispatch, not
signature introspection. Processor output is a native batch; it does not choose
metrics, load evaluation ground truth, or own distributed lifecycle behavior.

## BaseTrainer

`cwmdrivevla.engine.trainer.BaseTrainer` is the normal trainer and the common
lifecycle owner. `Trainer = BaseTrainer` remains temporarily available as a
compatibility alias during migration.

### Responsibilities

- consume the distributed context and train/eval loaders constructed by the
  public tools;
- model and optional processor construction in the fixed order above;
- device movement, initial parameter/buffer broadcast, and the existing manual
  distributed gradient synchronization;
- AMP/autocast and gradient scaling;
- gradient accumulation, clipping, and optimizer stepping; clipping operates on
  the ordered, identity-deduplicated union of parameters actually owned by the
  configured optimizer(s), so excluded/unoptimized model gradients cannot alter
  the norm;
- scheduler stepping;
- train/eval mode transitions;
- the existing loss/progress summaries;
- framework checkpoint save/resume;
- distributed prediction gathering and canonical JSONL output;

Distributed process initialization/finalization, device-context construction,
dataset/reader/task/DataLoader construction, and sampler selection remain owned
by the public tools and data layer in this refactor. The current broadcast plus
manual gradient-sync implementation is preserved; changing it to DDP is a
separate behavioral project. New seed management, richer logging, epoch resume,
and RNG-state resume are also out of scope here.

### Default training path

```text
canonical batch
  -> optional Processor
  -> device transfer
  -> Model.forward
  -> Model.get_loss
  -> shared backward/step lifecycle
```

### Default prediction path

```text
canonical batch
  -> optional Processor
  -> device transfer
  -> Model.forward
  -> Model.get_predictions
  -> task prediction payloads paired with canonical sample IDs
  -> PredictionRecord values
  -> distributed gather/write
```

### Narrow override hooks

The only stable model-specific trainer hooks are:

- `build_optimizer`
- `build_scheduler`

Their exact contracts are:

```python
def build_optimizer(self) -> Optimizer | Iterable[Optimizer]: ...
def build_scheduler(self) -> Scheduler | Iterable[Scheduler] | None: ...
```

`build_optimizer()` reads `self.model` and the normalized config. BaseTrainer
normalizes its result into ordered `self.optimizers`, then calls
`build_scheduler()`; the latter may read `self.optimizers` and is normalized into
ordered `self.schedulers`. All schedulers step once after each real optimizer
step, not on gradient-accumulation micro-steps.

The public naming follows OpenStereo: `build_optimizer` and `build_scheduler`,
not `configure_*`. Compatibility shims may call old `configure_*` methods only
during migration and must be removed once all maintained integrations are moved.

Model computation differences belong in `forward`, `get_loss`, and
`get_predictions`; input conversion belongs in Processor. No public
`train_one_epoch` escape hatch is added. AutoVLA's preserved GRPO
`training_step` currently calls Lightning-only `all_gather` and `log` services;
the AutoVLA model entry must adapt those two services to the framework's
distributed context and `LossResult` metrics before delegating to the native
method. That bridge stays model-local and tested, and does not add another
Trainer hook or reproduce the reward/policy-loss algorithm.

A model-specific trainer must not duplicate checkpoint I/O, generic AMP or
manual distributed synchronization, prediction writing, common data loading,
logging, or evaluator selection.

## Configuration

The reproducible unit remains one complete, model-grouped experiment YAML:

```text
cfgs/autovla/
cfgs/drivemoe/
cfgs/opendrivevla/
cfgs/unidrivevla/
cfgs/evaluation/
```

Each model experiment locks the model, dataset, reader, task, Trainer settings,
and method-specific behavior needed to reproduce the run. Its metric protocol
does not live in the model experiment. A separate complete
`cfgs/evaluation/<dataset>/...yaml` locks one exact evaluation protocol and
version. Framework defaults may
remove repeated optimizer, scheduler, AMP, and logging fields, but the user must
not assemble a routine experiment from a fragile set of tiny config fragments.

Machine-specific data roots, checkpoint roots, output paths, and cluster values
belong in local override files. Model discovery derives from `MODEL.NAME`; no
trainer registry entry is needed.

## Evaluation and One-Command Orchestration

Evaluation remains keyed by dataset, task, protocol, and version—not by model.
It consumes `PredictionRecord` values. `ProtocolEvaluator` owns metric semantics;
an official devkit or `GroundTruthProvider` owns ground-truth loading/access;
the runner/CLI wires the provider into the evaluator. Models and trainers never
see metric ground truth. This keeps two models on the same protocol directly
comparable.

The following independent commands remain first-class:

- `tools/inference.py`: pure inference and canonical prediction export;
- `tools/eval.py --predictions ...`: repeatable offline scoring.

For cluster convenience, a public CLI or shell orchestrator may later pair one
model experiment with one or more independently loaded evaluation configs after
all ranks complete prediction. Only rank zero prints and writes final metrics;
all ranks synchronize around the transition. This orchestration is not owned by
BaseTrainer and is not required for the BaseModel/BaseTrainer migration. The
existing compatibility `Trainer.evaluate()` facade may remain while callers are
moved, but no metric choice or ground-truth semantics may enter the model or
trainer contracts.

An evaluator may expose an accelerated NumPy or GPU tensor backend when it is
mathematically equivalent and useful at scale. Official scorer backends remain
available as the parity reference. Device choice is an evaluator capability,
not a model-trainer responsibility.

## Distributed and Prediction Behavior

The default inference route supports `torchrun` and produces the same canonical
record ordering and de-duplication as a single-process run. The initial migration
may retain object gathering for behavioral safety. A later streaming or sharded
writer is allowed only behind ordering, completeness, duplicate, and parity
tests.

Temporal models require semantically valid sampling. OpenDriveVLA nuScenes
inference must use scene-contiguous partitioning; ordinary strided distributed
sampling is not equivalent because recurrent temporal state crosses samples.

## Checkpoint Domains

Two checkpoint domains stay explicit:

1. **Official pretrained weights** are loaded during model construction by the
   model entry (or its native modules), before BaseTrainer device movement and
   initial broadcast, with model-specific key matching and validation.
2. **Framework resume checkpoints** are saved and restored by BaseTrainer and
   preserve the current schema: model, optimizer(s), scheduler(s), scaler, and
   global step. Adding epoch or RNG state requires a separately versioned schema
   change and is out of scope.

Each existing official loader preserves its current diagnostics and strictness.
Where a loader performs prefix or shape matching, its matched, missing,
unexpected, and shape-mismatched behavior is characterized before migration. A
load that matches no meaningful model weights fails loudly. Each integration has
tests for its official prefix/key behavior so the refactor cannot silently alter
the loaded parameter set.

## Existing Official Integrations

### OpenDriveVLA

- Add a thin `opendrivevla/opendrivevla.py` entry that composes the maintained
  `llava` and `projects` modules.
- Move model construction, runtime activation, native forward/generation,
  official-weight loading, and output decoding out of the large trainer and
  into the model/processor boundary.
- Repoint the online reader's reverse import of trainer runtime helpers to the
  model entry or a stable model-local runtime module.
- Scope and restore only temporary cwd/Hugging Face environment values; the
  successful `llava`/`projects` module bindings and CUDA backend parity flags are
  process-persistent and idempotent because the online reader imports through
  them after activation returns. Resolve both bundled modules and validate both
  public aliases before applying any persistent shim/vendor/backend mutation or
  binding either alias, so a conflict cannot leave partially activated process
  state.
- Resolve an existing local relative checkpoint path before entering the
  official package cwd; keep remote Hugging Face identifiers unchanged.
- Preserve the official training collator details as well as inference: exact
  prompt/conversation order, `model_max_length` truncation for input IDs and
  labels, pad-token fallback, label dtype, attention-mask behavior, and inverse
  target/prediction coordinate transforms.
- Use BaseTrainer unless a small, evidenced inference hook remains necessary.
- Preserve the already measured 100-sample generation parity conditions:
  scene-contiguous sampler, cuDNN benchmark, matmul/cuDNN TF32, BF16,
  deterministic generation, vision tower test mode, SDPA, official prompt,
  max-token/beam settings, and local-rank device mapping.
- Treat the measured gate's 100-sample selection and eval-only disabled initial
  model broadcast as required reproducibility settings, not optional tuning.
- The existing 100/100 byte-identical generated-answer and parsed-trajectory
  result is a migration gate, not proof of full-validation metric parity.

### AutoVLA

- Keep and reuse the existing `autovla.py`, action tokenizer, processor, and
  official config modules.
- Keep the preserved native Lightning SFT/GRPO classes behind an explicit lazy
  `lightning_modules.py` boundary. Same-name model discovery must not attempt a
  discoverable-but-broken Lightning import; real construction raises an
  actionable dependency error.
- Compose existing SFT, GRPO, and inference behavior rather than reproducing it
  inside the framework entry.
- BaseTrainer handles ordinary inference and the common SFT/GRPO lifecycle; the
  model entry still delegates computation to the selected native
  `training_step`.
- A small trainer remains only for strict normalization of the native
  `configure_optimizers()` result. Training must fail clearly when that native
  recipe is unavailable rather than silently falling back to BaseTrainer's
  generic optimizer.
- The model entry provides the tested model-local bridge for Lightning-only
  services used by the delegated SFT/GRPO methods. Matching Lightning 2.2.1,
  `all_gather` preserves dtype/device and input shape at world size one, and
  returns rank-ordered stacked values with a leading rank dimension only for
  multi-rank execution; multi-rank use requires an initialized process group
  consistent with `DistributedContext`. `log(sync_dist=True)` mean-reduces
  scalar values before exposing detached `LossResult.metrics`, while
  `sync_dist=False` remains local.
- Preserve the native GRPO reward normalization. Because its unbiased standard
  deviation is non-finite for one reward, reject full single-rank GRPO training
  clearly instead of silently changing the algorithm. Do not claim the separate
  Lightning `on_after_backward()` grad-norm callback is reproduced by
  BaseTrainer.
- Preserve official checkpoint prefix matching and prove that the wrapper does
  not introduce a new framework state-dict prefix.
- Synchronize the inference core's stored device after BaseTrainer moves model
  parameters, because the preserved `AutoVLA.predict` uses that stored device.

### DriveMoE

- Add a thin `drivemoe/drivemoe.py` entry and reuse the existing nested
  `model/DriveMoE`, `model/DrivePi0`, and `model/paligemma` packages.
- Keep model-specific tokenizer/input conversion in the Processor.
- A small trainer may override `build_optimizer` and `build_scheduler` for the
  official conditional ordered policy: action-only uses one optimizer and its
  scheduler, while action+VLM uses ordered action/VLM optimizers with matching
  ordered schedulers.
- Expose official `n_updates` and `max_grad_norm` through model trainer defaults
  instead of retaining a model-specific Trainer constructor.
- Preserve native parameter-list identity/order, official effective-setting
  precedence, strict `_orig_mod` handling, and mode-specific checkpoint/tie/
  freeze behavior. Stage-2 training consumes a stage-1 initializer; evaluation
  requires a compatible stage-2 checkpoint and never falls through to random
  weights. Official checkpoints carry top-level `stage`, `horizon_steps`, and
  `cond_steps`; framework checkpoints carry exactly
  `{schema_version: 1, model: "drivemoe", stage: int, horizon_steps: int,
  cond_steps: int}` under `model_metadata`. If both schemas are present, their
  stage/horizon/conditioning values must agree.
  Stage-2 initialization accepts only Stage 1; evaluation accepts only Stage 2
  and requires exact horizon/conditioning lengths. A metadata-free legacy
  framework checkpoint may resume only through the framework compatibility
  path, never serve as an official initializer or evaluation checkpoint.
- Require a PaliGemma initializer to contain complete, shape-compatible
  safetensor coverage of every expected target key for embeddings, vision
  tower, projector, and the VLM language mixture (excluding LoRA-only keys),
  rather than accepting an empty, partial, or irrelevant directory.
- The pinned official source leaves `LoRALinear`, `Linear4bit`, and
  `LoRALinear4bit` undefined while all released configs set both model LoRA and
  quantization false. Reject effective model `LORA=true` or `QUANTIZE=true`
  before native construction instead of claiming an unverified implementation.
  This does not disable the separate `USE_8BIT_OPTIMIZER` option.
- Keep action statistics and recovery in one lightweight shared normalization
  helper used by Model and Processor; prediction decoding must not depend on a
  Processor construction side effect.
- Keep discovery dependency-light. Native/Hydra/Transformers imports occur only
  in model construction, and bitsandbytes is imported only when the official
  training optimizer is requested; eval-only construction does not require it.

### UniDriveVLA

- Add a thin `unidrivevla/unidrivevla.py` entry and reuse the existing nuScenes,
  Bench2Drive, Qwen-VL, and output-adapter modules.
- Keep native input conversion in the Processor and canonical output conversion
  in the model/output adapter.
- Treat the published stage name and native downstream config name as separate
  fields named `MODEL.PUBLISHED_STAGE`, `MODEL.NATIVE_CONFIG_STAGE`, and
  `MODEL.CHECKPOINT_ROLE`. Published Stage 1 is the VLM directory, published
  Stage 2 uses the native `stage1` config with checkpoint role `none`, and final
  published Stage 3 uses the native `stage2` architecture config with a
  `released_stage2_initializer` for training. Final inference instead uses
  checkpoint role `released_stage3_overlay`. The released Stage-3 checkpoint is
  an official partial `planning_head.*` overlay applied after construction from
  the matching released-Stage-1 VLM directory; it is neither a self-contained
  model nor a framework/optimizer resume checkpoint.
- Restore scoped cwd/environment values after construction, while keeping a
  successful flavor-specific `projects` binding and Qwen overlay process-local,
  idempotent, and incompatible with switching flavor in the same process; clean
  incomplete overlay state when construction fails.
- Perform a mutation-free runtime and asset preflight before installing any
  package aliases, vendor shims, Qwen overlay, or backend state. Resolve native
  config, checkpoint, Stage-1 VLM directory, and only the OccVAE/anchors
  referenced by the selected native config to absolute paths while still inside
  the official working root. OccVAE is required for nuScenes and must not be
  imposed on Bench2Drive. Support MMCV state dicts
  and DeepSpeed `module` dictionaries, require a non-zero key match, and report
  prefix/shape incompatibility before inference.
- A small trainer overrides `build_optimizer` and `build_scheduler`; the
  supported official non-DeepSpeed/MMCV compatibility path must call MMCV's
  optimizer builder on the native model with a deep copy of the official
  optimizer config, preserving longest custom-key and `bypass_duplicate`
  semantics. Missing MMCV is an explicit dependency error, not a handwritten
  approximation.
- Match the pinned MMCV iteration-based cosine/warmup trace and hook timing for
  optimizer/scheduler compatibility. Preserve official `runner.max_iters` as a
  default when the CLI does not explicitly override it, and preserve official
  checkpoint key domains.
- Final nuScenes inference requires `ego_history`, the VAD temporal context
  cache, batch size one, no shuffle, and scene-contiguous rank assignment. The
  VAD cache exposes `gt_ego_his_trajs` as raw per-step offsets. Before native
  forward, reproduce official `LoadAnnotations3D_E2E(hist_steps=4,
  use_cumsum=True)`: keep at most the first four offsets, take their cumulative
  sum, and subtract the final cumulative position from every row. The resulting
  at-most-four-step, current-ego-relative tensor is `hist_traj`; never pass the raw
  offsets directly or apply the transform twice. Reset native temporal
  banks/queues on scene or batch-slot discontinuity so state is preserved only
  within one continuous scene. The default official-result task set is planning,
  detection, map, and motion; tracking is opt-in because no official number is
  published, and occupancy is training-only because native inference does not
  export it.
- The supported official-result claim is final Stage-3 nuScenes open-loop
  inference/evaluation. Bench2Drive's reported result is a CARLA 0.9.15
  closed-loop route/PID/leaderboard pipeline; a generic info-PKL pass is only an
  offline construction smoke and must never be labeled official metric parity.
- Optimizer/scheduler compatibility is not full training reproduction. The
  released configs enable DeepSpeed and then use the upstream handwritten
  `build_optimizer_manual`, whose frozen-parameter filtering, first-insertion
  substring matching, and unconditional deduplication differ from MMCV's
  constructor. Do not claim parity for that manual parameter selection, the
  separate VLM pretrain, co-training mixtures, DeepSpeed/ZeRO, gradient
  checkpointing, sequence-slot sampling, EMA, or the complete MMCV hook
  lifecycle unless those systems receive their own measured runtime
  integration.

## Error Handling

- Unknown model names report the expected package and entry file.
- Unsafe or ambiguous model names are rejected before import.
- Missing required `Model` exports fail with an actionable message.
- Existing optional modules with failed imports preserve the original exception
  as the cause.
- Non-canonical predictions fail at the model boundary with sample context.
- Unsupported training modes fail before the first optimizer step.
- Official checkpoint incompatibility fails before inference begins.

## Migration Strategy

1. Add characterization tests for current model discovery, checkpoint loading,
   processors, loss, prediction conversion, and OpenDriveVLA parity-critical
   runtime settings.
2. Make all four model-package `__init__.py` files lightweight before the first
   convention import, then introduce BaseModel, deterministic lazy discovery,
   and the BaseTrainer default path without changing maintained behavior.
   During migration, the four names still present in `LEGACY_TRAINER_SPECS`
   deliberately use their legacy trainer path first. A model migration adds its
   valid `Model` export and removes only that name from the temporary table in
   the same reviewed change; it then uses convention discovery. This avoids
   misclassifying the already-existing `autovla/autovla.py`, which does not yet
   export the new entry contract. New/external models never receive this
   fallback: a missing or invalid `Model` export is an immediate error.
3. Add a toy conventional model proving no registry, processor, or trainer is
   required.
4. Migrate AutoVLA and OpenDriveVLA, preserving their official inference and
   checkpoint behavior.
5. Migrate DriveMoE and UniDriveVLA, retaining only their evidenced optimizer or
   algorithm hooks.
6. For each model, prove old/new checkpoint key sets, native outputs, and
   canonical task predictions match before deleting that model's duplicated
   trainer path. After all four pass, remove the central trainer registry.
7. Update user-facing architecture, integration, training, inference, and
   evaluation documentation.
8. Run local structural/unit tests, then the available server smoke/parity gates.

Each model migration is independently reviewable and reversible. Compatibility
aliases remain only while callers are moved; they are not the final public API.

## Verification Gates

### Minimal custom-model acceptance test

A toy model package whose only author-written Python integration logic is:

```text
cwmdrivevla/models/toy/toy.py
```

The package also contains a lightweight/empty `__init__.py`, and the experiment
has one complete YAML. It must, without a processor, a dedicated trainer, or a
central registry edit:

1. be discovered and instantiated;
2. execute a training step through BaseTrainer;
3. save and resume a framework checkpoint;
4. emit canonical predictions;
5. run a model-independent evaluator.

This is the primary proof that the framework helps users develop new models.

### Framework gates

- lazy discovery imports only the selected model stack;
- two-rank prediction has complete, unique, deterministically ordered samples;
- AMP and gradient accumulation semantics match the previous common path;
- generic optimizer/scheduler defaults and override hooks are covered;
- official and framework checkpoint domains round-trip correctly;
- existing `tools/train.py`, `tools/inference.py`, and offline `tools/eval.py`
  public wiring remains compatible;

### Integration gates

The unconditional release gates are dependency-light and run locally:

- the toy model acceptance route;
- public train/inference/eval wiring;
- BaseTrainer train, predict, distributed-record, and framework-checkpoint tests;
- all four models' construction-boundary, official-checkpoint-key,
  native-output, and canonical-task-prediction characterization tests using
  controlled dependency fakes or small fixtures;
- the existing dataset/reader/processor/evaluator regression suite.

The server-backed gate is mandatory when the already documented server data,
environment, and official checkpoint remain accessible:

- OpenDriveVLA + nuScenes validation,
  `cfgs/opendrivevla/nuscenes_inference.yaml`: repeat the corrected two-GPU
  100-sample byte-level generated-answer and parsed-trajectory comparison among
  the new framework path, the immutable pre-refactor integration commit, and
  the official reference before release. The old trainer may be deleted from
  the development branch only after its implementation commit, runnable command,
  and small characterization fixture are fixed; its immutable checkout remains
  the migration oracle until the server comparison passes.

The following official-paper/code-supported routes are conditional smoke gates.
Each is run when its named experiment config, official checkpoint, dataset, and
model-specific runtime assets are all available:

- AutoVLA + NAVSIM using `cfgs/autovla/navsim_inference.yaml`;
- AutoVLA + nuScenes using `cfgs/autovla/nuscenes_sft_eval.yaml`;
- DriveMoE + Bench2Drive using
  `cfgs/drivemoe/bench2drive_open_loop_eval.yaml`;
- UniDriveVLA + nuScenes using
  `cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml` (or the maintained 8B
  counterpart), a released final Stage-3 checkpoint, its matching released
  Stage-1 VLM directory, OccVAE, VAD temporal context, and all referenced
  anchors. The conditional parity comparison covers the official open-loop
  planning/detection/map/motion route, never occupancy;
- UniDriveVLA + Bench2Drive only through the official CARLA closed-loop agent,
  route runner, PID conversion, and complete leaderboard metric suite. A generic
  framework offline smoke is recorded separately and cannot satisfy this gate.

OpenDriveVLA + NAVSIM is not an official-upstream metric-parity gate; the
framework's feature-cache route may remain a compatibility experiment but cannot
be cited as reproduction of an official OpenDriveVLA result.

For every skipped conditional gate, the experiment record states the exact
missing checkpoint, dataset artifact, environment dependency, or unavailable
official reference; records “not run” rather than “pass”; and includes the
command/config that becomes runnable once the asset is supplied.

Full-dataset metric parity remains a separate empirical result and is never
inferred from unit or smoke tests.

## Rollback

The pre-refactor state is preserved in:

- branch `codex/backup-pre-unified-adapter-refactor-20260829`;
- commit `0ffc0359b3691d1551952985d02cafdbb98c59c8`;
- archive
  `C:\Users\liyier\Desktop\GWMDriveVLA\backups\GWMDriveVLA-pre-unified-adapter-refactor-20260829.tar.gz`;
- archive SHA256
  `0BBCB8B02785EF00749862D38583331944632C1AC0AC24F83AE8B37FB3F98989`.

Untracked cluster configs, scripts, tests, and other user work that predated the
refactor must be preserved and excluded from cleanup or rollback operations.
