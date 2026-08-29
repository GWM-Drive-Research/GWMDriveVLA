# OpenStereo-Style BaseTrainer Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a conventional driving VLA model runnable by defining only its same-name model entry and one complete experiment YAML, while preserving official behavior for AutoVLA, DriveMoE, OpenDriveVLA, and UniDriveVLA.

**Architecture:** A convention-based lazy resolver finds `Model`, optional `Processor`, and optional `Trainer` exports. `BaseTrainer` owns the existing common train/predict/checkpoint lifecycle and calls `Model.forward`, `Model.get_loss`, and `Model.get_predictions`; only optimizer/scheduler policy may remain in small model trainers. Readers, tasks, prediction records, and protocol evaluators keep their existing independent boundaries.

**Tech Stack:** Python 3.10+, PyTorch, PyYAML, pytest, torchrun; model-specific official dependencies remain optional and lazily imported.

**Spec:** `docs/superpowers/specs/2026-08-29-unified-model-adapter-architecture-design.md`

## Global Constraints

- Work only in the existing linked worktree on `codex/fix-release-readiness`.
- Preserve the pre-refactor backup branch `codex/backup-pre-unified-adapter-refactor-20260829`, commit `0ffc0359b3691d1551952985d02cafdbb98c59c8`, and the recorded archive.
- Do not modify, delete, or stage the pre-existing untracked cluster artifacts unless a later explicit task names them: `cfgs/autovla/navsim_inference.yaml`, `cfgs/cluster/`, `scripts/`, and `tests/test_cluster_eval_scripts.py`.
- Use test-first red/green/refactor for every production-code change. Run local tests with `%TEMP%\gwmvla-py312\Scripts\python.exe -m pytest -q tests` on this Windows host; on Linux use the selected environment's Python.
- A model integration entry is `cwmdrivevla/models/<name>/<name>.py`; do not introduce `model.py`, `my_*.py`, or a mandatory Adapter/Runtime/Checkpoint file lattice.
- `Model` must be a `BaseModel` subclass. `Processor` and `Trainer` exports are optional. A dedicated Trainer may expose only `build_optimizer` and `build_scheduler` in the final architecture.
- Model-specific compatibility for a preserved native algorithm stays behind the Model contract. In particular, AutoVLA's Lightning-only GRPO `all_gather`/`log` services are adapted inside `AutoVLAModel`; they do not create another BaseTrainer hook.
- Keep complete model experiment YAMLs under `cfgs/<model>/` and exact metric protocols under `cfgs/evaluation/<dataset>/`; never merge metric ground truth or protocol choice into a model trainer.
- Keep `tools/train.py`, `tools/inference.py`, and `tools/eval.py` as independent public entry points. This refactor does not add inference-plus-evaluation orchestration to BaseTrainer.
- Preserve current tool ownership of distributed initialization and DataLoader construction, and preserve the current initial broadcast plus manual gradient synchronization. Do not introduce DDP in this refactor.
- Official pretrained weights load inside the model/native builder before BaseTrainer device movement and broadcast. Framework resume checkpoints retain the current state schema.
- Preserve official/native state-dict key domains. Composition wrappers must proxy `state_dict(destination=None, prefix="", keep_vars=False)` and `load_state_dict(state_dict, strict=True, assign=False)` to the native module (with installed-PyTorch-compatible handling of `assign`), must not emit a `native_model.` prefix, and optimizer hooks must receive the native model. Characterization tests prove no silent prefix or optimizer-state drift.
- Maintained runtime code must not import repository-level `third_party`; official repositories are parity references only. The pinned MMDetection3D source under `cwmdrivevla/vendor` remains allowed.
- Keep dependency direction acyclic: BaseTrainer receives resolved classes and does not import `ModelComponents` at runtime; BaseModel imports engine-only typing under `TYPE_CHECKING` where possible so eager `engine.__init__` exports cannot create an `engine <-> models` cycle.
- OpenDriveVLA nuScenes parity must preserve scene-contiguous sampling, local-rank device mapping, BF16/autocast behavior, TF32/cuDNN flags, deterministic generation, vision-tower test mode, prompt formatting, SDPA, beam/max-token settings, and trajectory coordinate conversion.
- Do not claim full-validation metric parity from unit tests, startup smokes, or the existing 100-sample generation comparison.

## Execution Precondition

This plan and its architecture spec are committed together in a dedicated precursor commit before Task 1 starts. If implementation exposes a factual mismatch later, Task 8 stages both exact document paths with the correction; neither document is left as an untracked or unstaged artifact.

---

### Task 1: BaseModel contract and deterministic lazy discovery

**Files:**
- Create: `cwmdrivevla/models/base.py`
- Create: `cwmdrivevla/models/discovery.py`
- Modify: `cwmdrivevla/models/__init__.py`
- Modify: `cwmdrivevla/models/autovla/__init__.py`
- Modify: `cwmdrivevla/models/drivemoe/__init__.py`
- Modify: `cwmdrivevla/models/opendrivevla/__init__.py`
- Modify: `cwmdrivevla/models/unidrivevla/__init__.py`
- Modify: `cwmdrivevla/utils/config.py`
- Test: `tests/test_base_model_contract.py`
- Test: `tests/test_model_discovery.py`

**Interfaces:**
- Produces: `BaseModel.from_config(config, *, device, distributed) -> BaseModel`.
- Produces: `BaseModel.get_loss(output, batch) -> LossResult`, with a concrete inference-only failure.
- Produces: `BaseModel.get_predictions(output, batch, canonical_batch=None) -> list[TaskPrediction]`.
- Produces: optional `BaseModel.get_trainer_defaults() -> Mapping[str, Any]`, defaulting to `{}`.
- Produces: `ModelComponents(model_class, processor_class, trainer_class)`.
- Produces: `resolve_model_components(name)`, `register_model(...)`, `available_models()`, and `_load_symbol(spec)`.
- Preserves: public `trainer_class(name)` and `build_trainer(config, **kwargs)` on the legacy path until Task 3 switches their implementation.

- [ ] **Step 1: Write failing BaseModel behavior tests**

Add tests that define a two-line concrete model and independently assert both allowed prediction forms and the training-only failure:

```python
class DirectPredictionModel(BaseModel):
    def forward(self, batch):
        return [{"planning": {"trajectory": [[1.0, 2.0]]}}]


def test_default_predictions_accept_direct_task_payloads():
    model = DirectPredictionModel({"MODEL": {"NAME": "toy"}})
    output = model({})
    assert model.get_predictions(output, {}) == output


def test_inference_only_model_fails_only_when_loss_is_requested():
    model = DirectPredictionModel({"MODEL": {"NAME": "toy"}})
    with pytest.raises(NotImplementedError, match="get_loss"):
        model.get_loss({}, {})
```

- [ ] **Step 2: Run the BaseModel tests and verify RED**

Run: `python -m pytest -q tests/test_base_model_contract.py`

Expected: collection fails because `cwmdrivevla.models.base.BaseModel` does not exist.

- [ ] **Step 3: Implement the minimal BaseModel contract**

Implement `BaseModel(torch.nn.Module)` with normalized full/model configs, the concrete runtime-aware `from_config`, concrete `get_loss` failure, empty `get_trainer_defaults`, and a strict default `get_predictions` that accepts only a list or a mapping containing a list under `predictions`.

- [ ] **Step 4: Run the BaseModel tests and verify GREEN**

Run: `python -m pytest -q tests/test_base_model_contract.py`

Expected: all BaseModel tests pass.

- [ ] **Step 5: Write failing safe-name and lazy-discovery tests**

Cover these observable behaviors:

```python
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("AutoVLA", "autovla"), ("DriveMoE", "drivemoe"),
     ("OpenDriveVLA", "opendrivevla"), ("UniDriveVLA", "unidrivevla"),
     ("new_model", "new_model")],
)
def test_model_names_normalize_without_deleting_characters(raw, expected):
    assert canonical_model_name(raw) == expected


@pytest.mark.parametrize("raw", ["my-model", "my.model", "../model", "9model", ""])
def test_unsafe_model_names_are_rejected(raw):
    with pytest.raises(ModelConfigError):
        canonical_model_name(raw)
```

Use a temporary convention package to prove that importing `cwmdrivevla.models` does not import the model entry, resolving it imports only that entry, an absent optional module selects the default class, and an internal `ModuleNotFoundError` from an existing `processor.py` is preserved as the exception cause.

- [ ] **Step 6: Run discovery tests and verify RED**

Run: `python -m pytest -q tests/test_model_discovery.py`

Expected: failures show permissive punctuation deletion and missing discovery APIs.

- [ ] **Step 7: Implement discovery and make model packages lightweight**

Implement exact package imports, string-spec external registration, duplicate-name rejection, and optional-module detection that distinguishes a missing optional file from a failure inside it. Replace all four package `__init__.py` files with lightweight docstrings/exports so importing a package does not import its trainer or optional dependencies.

Keep a temporary `LEGACY_TRAINER_SPECS` table in `models/__init__.py`; the four existing names continue to use it first until each migration task removes its one entry.

- [ ] **Step 8: Run focused and baseline tests**

Run: `python -m pytest -q tests/test_base_model_contract.py tests/test_model_discovery.py tests`

Expected: new tests pass and the baseline remains at least 28 passed with only dependency-based skips.

- [ ] **Step 9: Commit Task 1**

```bash
git add cwmdrivevla/models/base.py cwmdrivevla/models/discovery.py cwmdrivevla/models/__init__.py cwmdrivevla/models/autovla/__init__.py cwmdrivevla/models/drivemoe/__init__.py cwmdrivevla/models/opendrivevla/__init__.py cwmdrivevla/models/unidrivevla/__init__.py cwmdrivevla/utils/config.py tests/test_base_model_contract.py tests/test_model_discovery.py
git commit -m "refactor: add lazy model contract discovery"
```

### Task 2: BaseTrainer common model lifecycle and optimizer hooks

**Files:**
- Modify: `cwmdrivevla/engine/trainer.py`
- Modify: `cwmdrivevla/engine/processor.py`
- Modify: `cwmdrivevla/engine/__init__.py`
- Test: `tests/test_base_trainer_model_contract.py`
- Test: `tests/test_optimizer_scheduler_hooks.py`
- Test: `tests/test_trainer_distributed_init.py`
- Test: `tests/test_trainer_distributed_records.py`

**Interfaces:**
- Consumes: `BaseModel` and `ModelComponents` from Task 1.
- Produces: `BaseTrainer`, with temporary `Trainer = BaseTrainer` alias.
- Produces: optional constructor inputs `model_class` and `processor_class`, while preserving existing injected `model`/`processor` support.
- Produces: stable `build_optimizer()` and `build_scheduler()` hooks.
- Preserves temporarily: `forward_native`, `compute_loss`, `decode_predictions`, and `configure_*` compatibility only for entries still in `LEGACY_TRAINER_SPECS`.

- [ ] **Step 1: Write failing construction-order and default-path tests**

Use event-recording real classes, not mocks, to prove this order:

```text
Model.from_config(full_config, device, distributed)
Processor.from_model(full_config, model)
processor.prepare(canonical_batch, training=...)
model(native_batch)
model.get_loss(...) or model.get_predictions(...)
```

Also prove that absence of a Processor class uses identity conversion; a raw injected `torch.nn.Linear` contributes empty trainer defaults; callable model trainer defaults are deep-merged with nested explicit `TRAINER` values winning; `get_predictions` returns one payload per sample; and BaseTrainer pairs canonical sample IDs into `PredictionRecord` objects rather than asking the model to own IDs. Add a two-process CPU/Gloo test that gives each rank disjoint records, runs the real gather/order path, and asserts on rank zero that every sample appears exactly once in deterministic dataset order while the non-main rank does not write predictions.

- [ ] **Step 2: Run the BaseTrainer contract tests and verify RED**

Run: `python -m pytest -q tests/test_base_trainer_model_contract.py`

Expected: failures show processor-before-model construction and abstract legacy computation hooks.

- [ ] **Step 3: Introduce BaseTrainer and the shared computation path**

Rename the common class to `BaseTrainer`, export `Trainer = BaseTrainer`, build the model before the processor, and implement the common train/predict route. Read trainer defaults only when `getattr(model, "get_trainer_defaults", None)` is callable; raw/legacy injected modules use `{}`. Deep-merge defaults below the explicit `TRAINER` section with the existing `deep_merge` utility. Keep the existing distributed context, loader ownership, initial broadcast, manual gradient synchronization, AMP, accumulation, clipping, gathering, ordering, writing, and checkpoint code unchanged except where the new model calls require it.

The compatibility methods must delegate to the model by default:

```python
def forward_native(self, native_batch, *, training):
    return self.model(native_batch)

def compute_loss(self, output, native_batch, canonical_batch):
    return self.model.get_loss(output, native_batch)

def decode_predictions(self, output, native_batch, canonical_batch):
    return self.model.get_predictions(output, native_batch, canonical_batch)
```

Legacy subclasses that override these methods remain functional until their migration task.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python -m pytest -q tests/test_base_trainer_model_contract.py tests/test_trainer_distributed_init.py tests/test_trainer_distributed_records.py`

Expected: construction, train/predict calls, sample-ID pairing, broadcast behavior, and the real two-rank record gather/order behavior pass.

- [ ] **Step 5: Write failing optimizer/scheduler normalization tests**

Cover one optimizer, an ordered pair of optimizers, no scheduler, one scheduler, two schedulers, scheduler stepping only after a real accumulated optimizer step, and rejection of empty/non-optimizer returns. Assert observable parameter/LR changes rather than private lists alone. Lock training-limit precedence as `call max_steps > call epochs (which disables inherited MAX_STEPS) > explicit TRAINER.MAX_STEPS > model-provided MAX_STEPS`, with explicit `TRAINER.EPOCHS` used only when neither step limit exists.

- [ ] **Step 6: Run optimizer tests and verify RED**

Run: `python -m pytest -q tests/test_optimizer_scheduler_hooks.py`

Expected: failures show missing `build_optimizer`/`build_scheduler` hooks.

- [ ] **Step 7: Implement the new hook names with temporary compatibility**

Normalize ordered optimizer/scheduler returns and implement the tested training-limit precedence. During migration only, call an overridden legacy `configure_optimizers`/`configure_schedulers` when the corresponding new hook is not overridden. Do not expose additional stable trainer hooks.

- [ ] **Step 8: Run focused and full local tests**

Run: `python -m pytest -q tests/test_optimizer_scheduler_hooks.py tests/test_base_trainer_model_contract.py tests`

Expected: all tests pass.

- [ ] **Step 9: Commit Task 2**

```bash
git add cwmdrivevla/engine/trainer.py cwmdrivevla/engine/processor.py cwmdrivevla/engine/__init__.py tests/test_base_trainer_model_contract.py tests/test_optimizer_scheduler_hooks.py tests/test_trainer_distributed_init.py tests/test_trainer_distributed_records.py
git commit -m "refactor: centralize model lifecycle in BaseTrainer"
```

### Task 3: Convention build path and minimal custom-model acceptance

**Files:**
- Modify: `cwmdrivevla/models/__init__.py`
- Create: `tests/fixtures/model_packages/toy/__init__.py`
- Create: `tests/fixtures/model_packages/toy/toy.py`
- Create: `tests/fixtures/configs/toy_train.yaml`
- Create: `tests/fixtures/configs/toy_eval.yaml`
- Create: `tests/fixtures/evaluation/toy_ground_truth.json`
- Create: `tests/test_minimal_custom_model.py`
- Create: `tests/test_public_runner_wiring.py`

**Interfaces:**
- Consumes: `resolve_model_components` and `BaseTrainer`.
- Produces: convention `build_trainer(config, **kwargs)` that passes resolved model/processor classes into the resolved trainer class.
- Preserves: legacy-first behavior only for names still in `LEGACY_TRAINER_SPECS`.

- [ ] **Step 1: Write the fixture model and failing acceptance test**

The fixture's only authored integration logic is `toy.py`:

```python
class ToyModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        values = batch["features"]["value"].float() * self.scale
        if self.training:
            return {"values": values}
        return [{
            "planning": {
                "trajectory": [[float(value), 0.0]],
                "interval_seconds": 0.5,
                "coordinate_system": "ego_x_forward_y_left",
                "representation": "absolute",
            },
            "action_prediction": {
                "action": [[float(value), 0.0]],
                "trajectory": [[float(value), 0.0]],
                "camera_route": 0,
                "scenario_route": 0,
            },
        } for value in values.detach().cpu()]

    def get_loss(self, output, batch):
        loss = torch.square(
            output["values"] - batch["targets"]["target"].float()
        ).mean()
        return LossResult(loss, {"loss": loss.detach()})


Model = ToyModel
```

The test temporarily extends the model package search path to the fixture and proves, with no registry/Processor/Trainer edit: discovery, one training step, framework checkpoint save/load, and deterministic canonical prediction records containing all required planning metadata. Its controlled loaders emit exactly the framework's six canonical batch sections (`meta`, `sensors`, `ego`, `navigation`, `features`, and `targets`); the fixture does not add a Processor or weaken/change that common contract. `toy_train.yaml` contains no `EVALUATION` section. The separate `toy_eval.yaml` selects the maintained Bench2Drive action protocol and uses `toy_ground_truth.json`, allowing the real offline evaluation CLI to consume the exported records.

- [ ] **Step 2: Run the acceptance test and verify RED**

Run: `python -m pytest -q tests/test_minimal_custom_model.py`

Expected: `build_trainer` still knows only legacy trainers.

- [ ] **Step 3: Switch public build_trainer to the dual-path resolver**

For a legacy name, load its old trainer. Otherwise resolve the convention components, default missing Processor to identity and missing Trainer to BaseTrainer, and instantiate the trainer with `model_class` and `processor_class`.

- [ ] **Step 4: Run the acceptance test and verify GREEN**

Run: `python -m pytest -q tests/test_minimal_custom_model.py`

Expected: train/checkpoint/predict/evaluator acceptance passes.

- [ ] **Step 5: Write and run failing public tool wiring tests**

Exercise `tools.train.main` and `tools.inference.main` at their owned boundaries with the real toy model YAML, controlled in-memory DataLoaders, and the real convention `build_trainer`. Assert train writes a framework checkpoint, inference writes `predictions.jsonl`, inference does not construct an optimizer, the model YAML has no metric protocol, and `tools.eval` runs independently with the separate evaluation YAML, predictions path, and output path.

Run: `python -m pytest -q tests/test_public_runner_wiring.py`

Expected: failures identify any constructor or config plumbing that still assumes a model-specific trainer.

- [ ] **Step 6: Make only the minimal resolver correction**

No public tool change is expected in this task. Fix failures in the resolver/bundle construction while keeping distributed initialization and DataLoader construction in the tools. Do not add metric configuration to inference or BaseTrainer; a genuine tool-contract defect is a plan defect to record before expanding the file list.

- [ ] **Step 7: Run focused and full tests**

Run: `python -m pytest -q tests/test_minimal_custom_model.py tests/test_public_runner_wiring.py tests`

Expected: all tests pass.

- [ ] **Step 8: Commit Task 3**

```bash
git add cwmdrivevla/models/__init__.py tests/fixtures/model_packages/toy tests/fixtures/configs/toy_train.yaml tests/fixtures/configs/toy_eval.yaml tests/fixtures/evaluation/toy_ground_truth.json tests/test_minimal_custom_model.py tests/test_public_runner_wiring.py
git commit -m "feat: support trainer-free custom models"
```

### Task 4: Migrate AutoVLA to the model contract

**Files:**
- Modify: `cwmdrivevla/models/autovla/autovla.py`
- Create: `cwmdrivevla/models/autovla/lightning_modules.py`
- Modify: `cwmdrivevla/models/autovla/processor.py`
- Modify: `cwmdrivevla/models/autovla/trainer.py`
- Modify: `cwmdrivevla/models/__init__.py`
- Create: `tests/test_autovla_model_entry.py`
- Create: `tests/test_autovla_optimizer_parity.py`
- Create: `tests/test_autovla_grpo_runtime.py`
- Modify: `tests/test_base_trainer_model_contract.py`
- Modify: `tests/test_optimizer_scheduler_hooks.py`
- Create before migration: `tests/fixtures/checkpoints/autovla_legacy.pt`
- Create before migration: `tests/fixtures/checkpoints/autovla_legacy.sha256`
- Preserve: `tests/test_autovla_navsim_camera_parity.py`

**Interfaces:**
- Produces: `Model = AutoVLAModel` in `autovla.py`.
- Produces: `Processor = AutoVLAProcessor` with `from_model(full_config, model)`.
- Produces: `Trainer = AutoVLATrainer`, limited to `build_optimizer` and `build_scheduler`.
- Removes: only the `autovla` entry from `LEGACY_TRAINER_SPECS` after parity tests pass.

- [ ] **Step 1: Write failing AutoVLA characterization tests**

Use injected lightweight native SFT/GRPO/inference modules through explicit wrapper constructor arguments to lock these current behaviors before moving them: official config normalization and scoped environment restoration; checkpoint prefix candidate selection plus maximum key/shape matching with zero-match failure and exact matched/missing/unexpected diagnostics; GRPO batch-size-one rejection and successful `input_features[0]` plus `sample_id[0] -> token` payload; training delegation to the native `training_step`; inference delegation to `AutoVLA.predict`; canonical planning/language payloads; and unchanged native state-dict keys/values. Make dependency-light collection explicit by installing controlled import-time fakes before resolving the entry, or by making heavy imports lazy with actionable errors; constructor injection alone is insufficient. In `tests/test_autovla_grpo_runtime.py`, characterize the native SFT and GRPO `training_step` calls: the model-local bridge must provide Lightning services without a Lightning Trainer; matching Lightning 2.2.1, `all_gather` preserves dtype/device and input shape for one rank, while multi-rank execution returns rank-ordered `torch.stack` output with a leading rank dimension and requires an initialized process group whose rank/world size exactly matches `DistributedContext`; `log(sync_dist=True)` mean-reduces scalars before capture and `sync_dist=False` stays local. Exercise two ranks with distinguishable values and identical rank order on both ranks. Test the one-rank gather service separately, but reject full one-rank GRPO training clearly because the preserved native unbiased reward `std()` is non-finite for one reward; do not change the native normalization. State explicitly that BaseTrainer does not invoke Lightning's separate `on_after_backward()` grad-norm callback and do not claim parity for that metric. Before changing the old trainer, save and hash a small legacy framework checkpoint fixture. Lock the exact native key set (including GRPO reference-model/buffer keys), no wrapper prefix, full `state_dict(destination, prefix, keep_vars)` and installed-PyTorch-compatible `load_state_dict(strict, assign)` signatures, strict wrapper load, and BaseTrainer save/resume. Seed distinguishable optimizer moments by native parameter name and prove optimizer/scheduler/scaler/global-step restoration without parameter reassociation; do not invoke Lightning `on_save_checkpoint()` or change the framework schema.

- [ ] **Step 2: Run characterization tests and verify RED for the new entry**

Run: `python -m pytest -q tests/test_autovla_model_entry.py`

Expected: `Model`/new entry APIs are absent while old trainer characterization helpers establish the baseline.

- [ ] **Step 3: Add the thin AutoVLAModel entry without copying official algorithms**

Move construction/checkpoint/forward/loss/prediction ownership out of the trainer by composing the existing `GRPOAutoVLA`, `SFTAutoVLA`, and `AutoVLA` classes without reimplementing reward, SFT token loss, prompt creation, or generation. Keep the native Lightning SFT/GRPO class bodies intact in `lightning_modules.py` and import them only inside real native construction (or explicit compatibility access); importing/resolving the same-name `autovla.py` entry must not attempt Lightning, even when an installed Lightning distribution is discoverable but broken. Test that case in an isolated process rather than relying on Lightning being absent. Before delegating either preserved native `training_step`, install the model-local Lightning-service bridge: `all_gather` uses the active framework process group with the exact shape/order rules above, and `log` performs the requested distributed scalar reduction before exposing detached `LossResult.metrics`; fail clearly when configured distributed state and the live process group disagree, including backend mismatch for a disabled one-rank context. Reject full one-rank GRPO training before entering its non-finite native normalization, while leaving the single-rank gather service testable. Proxy the full framework state-dict method signatures to the selected native module. Override/synchronize model movement so, after BaseTrainer moves parameters, the inference core's `.device` used by `AutoVLA.predict()` matches the real parameter device; test this with the injected core.

- [ ] **Step 4: Add Processor.from_model and shrink the trainer**

`from_model` receives the wrapper's exposed native core, official config, and scoped official-environment helper, then constructs its own `AutoVLASFTBatchBuilder` and `AutoVLAActionEncoder`; keep codebook-relative-path resolution inside the official cwd and do not make the model retain Processor-only objects. `AutoVLAModel.get_trainer_defaults()` exposes the official precision, accumulation, and clipping defaults without overriding explicit experiment values. The remaining trainer calls the selected native SFT/GRPO module's `configure_optimizers()` exactly once, normalizes that result through `build_optimizer`, and exposes its schedulers through `build_scheduler`; it must not silently use BaseTrainer's generic optimizer if the native method is absent and contains no model build, checkpoint, forward, loss, or decode code.

- [ ] **Step 5: Run AutoVLA entry and existing parity tests**

Run: `python -m pytest -q tests/test_autovla_model_entry.py tests/test_autovla_grpo_runtime.py tests/test_autovla_navsim_camera_parity.py`

Expected: native and canonical outputs plus camera routing pass.

- [ ] **Step 6: Write failing optimizer-parity tests, then implement minimal normalization**

Cover a bare optimizer, a non-empty ordered `list[Optimizer]`, a Lightning optimizer mapping, and `([optimizers], [schedulers])`. Accept scheduler dictionaries only for `interval: step`, `frequency: 1`, a valid scheduler, and the matching optimizer identity; reject epoch intervals, non-unit frequency, metric-dependent plateau schedulers, invalid scheduler values, empty optimizer lists, and scheduler/optimizer mismatches. Verify stable optimizer/scheduler order, exactly one scheduler step per real optimizer step (not per accumulation micro-step), explicit `TRAINER` precedence over model defaults, both SFT and GRPO freeze sets/native parameter identity, hand-checked initial LambdaLR values, and actual SFT/GRPO parameter updates. Require exactly one native `configure_optimizers()` call and no generic fallback.

Run RED then GREEN: `python -m pytest -q tests/test_autovla_optimizer_parity.py`

- [ ] **Step 7: Isolate the legacy-compatibility tests, remove the AutoVLA legacy registry entry, and run all local tests**

First change the two generic live-legacy tests to install/remove their own synthetic legacy name and trainer identity instead of assuming any maintained model remains in `LEGACY_TRAINER_SPECS`. Then remove only `autovla` from the live mapping. Assert convention resolution and both public `trainer_class()`/`build_trainer()` select AutoVLA's `Model`, `Processor`, and thin `Trainer`; assert `autovla` is absent from both the live mapping and compatibility alias, all other maintained legacy entries are unchanged, and the thin trainer defines only `build_optimizer` and `build_scheduler` (no build/checkpoint/forward/loss/decode methods).

Run: `python -m pytest -q tests/test_autovla_model_entry.py tests/test_autovla_grpo_runtime.py tests/test_autovla_optimizer_parity.py tests/test_base_trainer_model_contract.py tests/test_optimizer_scheduler_hooks.py tests`

Expected: convention discovery selects the thin AutoVLA model/trainer and all tests pass.

- [ ] **Step 8: Commit Task 4**

```bash
git add cwmdrivevla/models/autovla/autovla.py cwmdrivevla/models/autovla/lightning_modules.py cwmdrivevla/models/autovla/processor.py cwmdrivevla/models/autovla/trainer.py cwmdrivevla/models/__init__.py tests/test_autovla_model_entry.py tests/test_autovla_grpo_runtime.py tests/test_autovla_optimizer_parity.py tests/test_base_trainer_model_contract.py tests/test_optimizer_scheduler_hooks.py tests/fixtures/checkpoints/autovla_legacy.pt tests/fixtures/checkpoints/autovla_legacy.sha256
git commit -m "refactor: move AutoVLA computation into its model"
```

### Task 5: Migrate OpenDriveVLA and preserve the measured nuScenes path

**Files:**
- Create: `cwmdrivevla/models/opendrivevla/opendrivevla.py`
- Create: `cwmdrivevla/models/opendrivevla/official_runtime.py`
- Modify: `cwmdrivevla/models/opendrivevla/processor.py`
- Delete: `cwmdrivevla/models/opendrivevla/trainer.py`
- Modify: `cwmdrivevla/datasets/nuscenes/readers/opendrivevla_online.py`
- Modify: `cwmdrivevla/models/__init__.py`
- Modify: `cfgs/opendrivevla/nuscenes_inference.yaml`
- Modify: `docs/experiments/2026-08-29-opendrivevla-nuscenes-online-reader.md`
- Replace: `tests/test_opendrivevla_trainer_mode.py` with `tests/test_opendrivevla_model_mode.py`
- Create: `tests/test_opendrivevla_model_entry.py`
- Create: `tests/test_opendrivevla_official_runtime.py`
- Modify: `tests/test_autovla_model_entry.py`
- Modify: `tests/test_opendrivevla_prompt_parity.py`
- Modify: `tests/test_opendrivevla_reader_modes.py`
- Modify: `tests/test_dataloader_max_samples.py`
- Create before migration: `tests/fixtures/checkpoints/opendrivevla_legacy.pt`
- Create before migration: `tests/fixtures/checkpoints/opendrivevla_legacy.sha256`

**Interfaces:**
- Produces: `Model = OpenDriveVLAModel`.
- Produces: `Processor = OpenDriveVLAProcessor` with `from_model`.
- Uses: default `BaseTrainer`; no `trainer.py` remains.
- Produces: stable official-package activation helpers in `official_runtime.py`, shared by the model and online reader.
- Removes: only the `opendrivevla` legacy registry entry after characterization passes.

- [ ] **Step 0: Generate the deterministic legacy checkpoint oracle before migration**

Using the unchanged legacy trainer, create and hash `opendrivevla_legacy.pt` from a deterministic trainable native fixture with a named parameter, named buffer, and distinguishable optimizer state. Characterization must lock the exact native key set with no `native_model.` prefix, strict load, identical `strict=False` missing/unexpected results, full `state_dict(destination, prefix, keep_vars)` behavior, installed-PyTorch-compatible `load_state_dict(..., assign=...)`, and BaseTrainer model/optimizer/scheduler/scaler/global-step resume without parameter reassociation.

- [ ] **Step 1: Write separate failing injection, builder/runtime, and processor parity tests**

Constructor-injection tests must assert exact native train kwargs, model-local autocast, loss, deterministic generation arguments (`do_sample=False`, `temperature=0`, `num_beams=1`, configured max tokens), exclusion of only `sample_id` and `question`, native-parameter-device `input_ids`, `batch_decode(..., skip_special_tokens=True)`, decoded text, parsed trajectory metadata, inverse target/prediction coordinate conversion, and exact state keys/values. Do not use constructor injection to claim builder/runtime behavior. In separate `from_config` tests with a patched official loader, lock `model_base=None`, `multimodal=True`, image aspect ratio `pad`, configured SDPA/attention implementation, package-root cwd, local-only Hugging Face scoping, vision-tower test mode, and device-map policy: distributed `"auto"` becomes the exact local rank, while non-distributed construction preserves the configured map. Resolve an existing local relative `MODEL_PATH` to an absolute path before changing cwd; remote Hugging Face IDs remain unchanged. Add dependency-light discovery assertions proving `Model`, `Processor`, default `BaseTrainer`, no `trainer.py`, and no eager `llava.model.builder`, `projects.*`, MMCV, or Transformers import.

Processor tests must lock exact prompt bytes and conversation `copy -> clear -> user append -> assistant None append` order; `Processor.from_model(full_config, model)`; official training truncation of both `input_ids` and `labels` to `tokenizer.model_max_length`; `pad_token_id = 0` fallback; long-label dtype and attention masks; and the canonical forward/left target to official right/forward text plus inverse decoded prediction conversion.

- [ ] **Step 2: Run the new tests and verify RED**

Run: `python -m pytest -q tests/test_opendrivevla_model_entry.py tests/test_opendrivevla_model_mode.py tests/test_opendrivevla_official_runtime.py tests/test_opendrivevla_prompt_parity.py`

Expected: the same-name model entry and stable runtime module are absent.

- [ ] **Step 3: Move compatibility/runtime helpers atomically as one coherent unit**

Move—not copy—the scoped working directory, local Hugging Face environment (including cached Hugging Face offline flags), Matplotlib/Lightning compatibility aliases, official package activation, vendor MMDetection3D activation, CUDA backend flags, and vision-tower mode helper into stable public helpers in `official_runtime.py`. In a mutation-free preflight, resolve both bundled `llava` and `projects` modules and validate both public aliases; only after every check succeeds may the helper install persistent shims, activate the vendor stack/backend flags, and bind either alias. Thus either foreign-alias conflict leaves all persistent process state untouched. Successful bundled aliases, shims, vendor activation, cuDNN benchmark, and matmul/cuDNN TF32 flags remain process-persistent and idempotent. Only cwd and temporary Hugging Face environment/cache values restore, on both success and exception. Test repeated activation and each foreign-alias conflict, including absence of every partial persistent mutation. Change the online reader's reverse import from `.trainer` to lazily called public runtime helpers.

- [ ] **Step 4: Implement the thin OpenDriveVLAModel**

Use `from_config(..., device, distributed)` only for the real official build, applying the path and device-map rules from Step 1. Reuse `llava/model/builder.py`, native `forward/generate`, and the processor's existing trajectory parser. Expose `MOVE_MODEL_TO_DEVICE=false` through model trainer defaults so Hugging Face retains device-map ownership. Preserve all three BF16 controls (`MODEL.AUTOCAST_DTYPE`, `TRAINER.AMP_DTYPE`, and `TRAINER.MODEL_DTYPE`) and model-local native autocast even though BaseTrainer also wraps inference. Keep every backend/generation flag byte-for-byte equivalent to the old trainer path. Proxy the full state-dict/load signatures to the native model.

- [ ] **Step 5: Add Processor.from_model, delete the trainer, and switch discovery**

Export `Processor = OpenDriveVLAProcessor` and build it through `from_model` from wrapper-exposed tokenizer/train/eval formatters while preserving every collator behavior in Step 1. Delete `trainer.py`, remove only the `opendrivevla` legacy mapping, and let convention discovery select BaseTrainer.

- [ ] **Step 6: Run all dependency-light OpenDrive regression tests**

Run: `python -m pytest -q tests/test_opendrivevla_model_entry.py tests/test_opendrivevla_model_mode.py tests/test_opendrivevla_official_runtime.py tests/test_opendrivevla_prompt_parity.py tests/test_opendrivevla_reader_modes.py tests/test_dataloader_max_samples.py tests/test_nuscenes_planning_parity.py`

Expected: all pass; the 100-sample characterization for three scenes of 39, 40, and 21 frames yields an exact 39/61 rank allocation, complete coverage, no scene overlap, within-scene order, and deterministic dataset-order gathering. Online/cache reader behavior remains unchanged.

- [ ] **Step 7: Lock the immutable integration oracle and exact parity override**

Update the experiment record with pre-refactor commit `0ffc0359b3691d1551952985d02cafdbb98c59c8` and its exact runnable separate-checkout command. Mark `MAX_SAMPLES: 100`, `NUM_WORKERS: 0`, and eval-only `BROADCAST_MODEL_ON_INIT: false` as required gate settings, not optional. Put `BROADCAST_MODEL_ON_INIT: false` in the tracked inference YAML while preserving the existing scene-contiguous sampler and BF16 settings. Do not turn the sampled 100/100 output match into a full-metric-parity claim.

- [ ] **Step 8: Run the full local test suite**

Run: `python -m pytest -q tests`

Expected: all tests pass.

- [ ] **Step 9: Commit Task 5**

```bash
git add -A cwmdrivevla/models/opendrivevla cwmdrivevla/datasets/nuscenes/readers/opendrivevla_online.py cwmdrivevla/models/__init__.py cfgs/opendrivevla/nuscenes_inference.yaml docs/experiments/2026-08-29-opendrivevla-nuscenes-online-reader.md tests/test_autovla_model_entry.py tests/test_opendrivevla_model_entry.py tests/test_opendrivevla_model_mode.py tests/test_opendrivevla_trainer_mode.py tests/test_opendrivevla_official_runtime.py tests/test_opendrivevla_prompt_parity.py tests/test_opendrivevla_reader_modes.py tests/test_dataloader_max_samples.py tests/fixtures/checkpoints/opendrivevla_legacy.pt tests/fixtures/checkpoints/opendrivevla_legacy.sha256
git commit -m "refactor: run OpenDriveVLA through BaseTrainer"
```

### Task 6: Migrate DriveMoE and retain only conditional optimizer policy

**Files:**
- Create: `cwmdrivevla/models/drivemoe/drivemoe.py`
- Create: `cwmdrivevla/models/drivemoe/normalization.py`
- Modify: `cwmdrivevla/models/drivemoe/processor.py`
- Rewrite: `cwmdrivevla/models/drivemoe/trainer.py`
- Modify: `cwmdrivevla/models/base.py`
- Modify: `cwmdrivevla/models/__init__.py`
- Modify: `cwmdrivevla/engine/trainer.py`
- Modify: `tests/test_autovla_model_entry.py`
- Modify: `tests/test_drivemoe_processor_parity.py`
- Create: `tests/test_drivemoe_model_entry.py`
- Create: `tests/test_drivemoe_optimizer_semantics.py`
- Modify: `tests/test_base_trainer_model_contract.py`
- Modify: `tests/test_optimizer_scheduler_hooks.py`
- Create before migration: `tests/fixtures/checkpoints/drivemoe_action_legacy.pt`
- Create before migration: `tests/fixtures/checkpoints/drivemoe_action_legacy.sha256`
- Create before migration: `tests/fixtures/checkpoints/drivemoe_action_vlm_legacy.pt`
- Create before migration: `tests/fixtures/checkpoints/drivemoe_action_vlm_legacy.sha256`

**Interfaces:**
- Produces: `Model = DriveMoEModel`, reusing nested `model/DriveMoE`, `model/DrivePi0`, and `model/paligemma` packages.
- Produces: `Processor = DriveMoEProcessor` with `from_model`.
- Produces: `Trainer = DriveMoETrainer`, implementing only `build_optimizer` and `build_scheduler`.
- Produces: shared lightweight action statistics/recovery in `normalization.py`; Model prediction does not depend on Processor side effects.
- Preserves: conditional ordered one-or-two optimizer/scheduler policy and clips only their identity-deduplicated parameter union.
- Produces: optional versioned framework `model_metadata` without changing native state-dict keys or metadata-free checkpoints for other models.
- Rejects: model LoRA/quantization requested through the pinned official source because its referenced layer classes are absent; this is distinct from the supported lazy 8-bit optimizer option.
- Removes: only the `drivemoe` legacy registry entry after parity tests pass.

- [ ] **Step 0: Generate both deterministic legacy checkpoint oracles before migration**

Using the unchanged legacy trainer, generate and hash committed action-only and action+VLM fixtures with named native parameters, exact native key sets, distinguishable optimizer moments, matching one/two scheduler states, scaler state, and global step. Reproduce each file twice, stage only the four fixture paths, and commit them as `test: lock DriveMoE checkpoint oracles` before any migration production edit:

```bash
git add -- tests/fixtures/checkpoints/drivemoe_action_legacy.pt tests/fixtures/checkpoints/drivemoe_action_legacy.sha256 tests/fixtures/checkpoints/drivemoe_action_vlm_legacy.pt tests/fixtures/checkpoints/drivemoe_action_vlm_legacy.sha256
git commit -m "test: lock DriveMoE checkpoint oracles"
```

The migrated code must load both fixtures before the legacy mapping is removed and prove optimizer/scheduler cardinality/order plus name-to-state association.

- [ ] **Step 1: Write failing DriveMoE model/config/checkpoint characterization tests**

Lock dependency-light discovery first: resolving the entry imports none of Hydra, OmegaConf, Transformers, Einops, bitsandbytes, or the native model stack; those dependencies are lazy and eval-only construction never imports bitsandbytes. For official config handling, rewrite only nested strings starting with `src.model.`; preserve `src.agent.*`, unrelated strings, and unresolved interpolations. Test permitted numeric `+ - * / // %` and unary arithmetic plus rejection of names, calls, attributes, powers, and booleans. If a foreign global OmegaConf `eval` resolver already exists, fail clearly before construction and leave it unchanged rather than trusting/replacing it. Restore cwd on success and every error, and resolve config, checkpoint, tokenizer/pretrained assets, and statistics against the package/`WORKING_DIRECTORY` to absolute paths before leaving the scope.

Characterize checkpoint roles separately from framework `--resume`: stage-2 training requires a stage-1 initializer; open-loop evaluation requires a stage-2 checkpoint from explicit `MODEL.CHECKPOINT` or the official eval `checkpoint_path`, validates matching `horizon_steps` and `cond_steps`, and never constructs random eval weights. Official checkpoints use top-level `stage`/`horizon_steps`/`cond_steps`; new framework checkpoints use exactly `{schema_version: 1, model: "drivemoe", stage: int, horizon_steps: int, cond_steps: int}` under `model_metadata`; either is accepted, but simultaneous schemas must agree on the three numeric fields. For `context="framework"`, BaseTrainer first requires the full framework envelope (`model`, `optimizers`, `schedulers`, `scaler`, `global_step`) so an official checkpoint cannot be mistaken for resume, then DriveMoE accepts absent metadata only for committed legacy framework fixtures; present metadata must use schema version 1, name DriveMoE, and match the current stage/horizon/conditioning configuration. For `context="initializer"`, require source Stage 1 but follow upstream by not comparing source horizon/conditioning to the destination config. For `context="evaluation"`, require source Stage 2 and exact configured horizon/conditioning. Reject bools/non-integers, missing fields, unknown schema versions/models, and cross-schema conflicts. Every validation runs before any model/optimizer/scheduler/scaler/step mutation. A PaliGemma initializer must map complete, shape-compatible coverage for every expected target key in embeddings, vision tower, projector, and the VLM language mixture (excluding LoRA-only keys); any missing target or shape mismatch fails before weights change. Lock mode-sensitive sequences: Stage 1 training constructs -> loads exactly one PaliGemma/explicit initializer -> ties action/proprio -> freezes unused; Stage 2 training constructs -> loads the Stage-1 initializer -> ties -> freezes unused; eval constructs -> loads the Stage-2 checkpoint -> freezes all weights without tying. Assert exactly one selected loader and failure when none is valid.

The pinned official `model/lora.py` references undefined `LoRALinear`, `Linear4bit`, and `LoRALinear4bit`; released configs keep model `lora=false` and `quantize=false`. Add real-config fail-fast tests proving effective `MODEL.LORA=true` or `MODEL.QUANTIZE=true` fails before importing/constructing the native stack. Do not use synthetic optimizer-only fixtures to claim these model paths work. Keep `USE_8BIT_OPTIMIZER` as a separate supported training-optimizer choice.

Finally lock train native `forward` versus eval `infer_action`; four-part losses with total as `LossResult.loss`, unconditional `action_loss`, and router metrics only when non-`None`; independently float32 normalized actions and recovered trajectories; both camera and final scenario router IDs; exact planning metadata/interval; exact `_orig_mod.` stripping and native keys with no `native_model.` prefix; full `state_dict(destination, prefix, keep_vars)` and installed-PyTorch-compatible `load_state_dict(strict, assign)` proxy; and exact `strict=False` diagnostics/native parameter identity.

- [ ] **Step 2: Run characterization tests and verify RED**

Run: `python -m pytest -q tests/test_drivemoe_model_entry.py`

Expected: no same-name `Model` export exists.

- [ ] **Step 3: Implement DriveMoEModel by composing the preserved native package**

Move construction/config/checkpoint/forward/loss/prediction ownership from the old trainer into the same-name entry and implement the exact mode-sensitive behavior from Step 1. Normalize explicit `MODEL.TRAIN_VLM`, `MODEL.LORA`, `MODEL.QUANTIZE`, learning rates, and weight-decay values over official defaults before validation, native construction/freezing, and optimizer selection so both layers consume one effective setting; an override must not change only the optimizer. Reject unsupported effective LoRA/quantization before importing the native stack. Preserve native parameter identity and proxy the full state/load signatures. Implement `get_checkpoint_metadata`/`validate_checkpoint_metadata` for the versioned DriveMoE schema without putting metadata into the native state dict. Expose official `n_updates` as `TRAINER.MAX_STEPS` plus official `max_grad_norm` as `TRAINER.MAX_GRAD_NORM` below explicit config/CLI values. Only after all construction/load/tie/freeze work may `Processor.from_model` run.

- [ ] **Step 4: Add Processor.from_model and update the existing processor parity test**

Move statistics loading, standardization, and recovery without duplication into lightweight `normalization.py`. Build the Processor from wrapper-exposed native model/model processor plus the same resolved statistics. The Model owns the recovery data it needs at construction and `get_predictions` never reads Processor state. Change the old decode test to call `DriveMoEModel.get_predictions` and keep normalized action and recovered trajectory dtype/value assertions independent.

- [ ] **Step 5: Write failing conditional optimizer/scheduler and clipping tests**

Prove action/VLM groups are disjoint and preserve the native parameter-list order without filtering `requires_grad`. The action list is identity-deduplicated in first-occurrence order across action encoder, decoder, proprio encoder, action mixture, action router, then any remaining identity-distinct proprio-mixture parameters; duplicated tied parameters are not repeated. `TRAIN_VLM=false` returns only the action optimizer and action scheduler; true returns ordered action then non-LoRA VLM optimizers and identically ordered/cardinal schedulers. Any cross-group identity overlap, missing scheduler configuration, identity mismatch, or wrong cardinality fails. Lock effective override precedence and explicit model LoRA/quantization rejection. Bitsandbytes imports only inside official training optimizer construction; `USE_8BIT_OPTIMIZER=false` explicitly selects Torch AdamW, while missing bitsandbytes never triggers an automatic fallback. Verify each scheduler steps once per real optimizer step (not accumulation micro-step), including the final partial accumulation step, and both committed checkpoint fixtures restore scheduler and name-mapped optimizer states.

In `tests/test_base_trainer_model_contract.py`, add common BaseModel/BaseTrainer regressions for optional `model_metadata`: empty defaults and directly injected non-BaseModel modules preserve the old checkpoint shape; non-empty metadata is saved under the reserved key; the full framework envelope is validated; non-mapping hook results or malformed checkpoint metadata are actionable; and model metadata validation happens before any state mutation. In `tests/test_optimizer_scheduler_hooks.py`, prove gradient clipping uses the ordered identity-deduplicated union of all optimizer parameters, so any unoptimized model gradient cannot change the action clip norm in either action-only or action+VLM modes.

- [ ] **Step 6: Rewrite the Trainer to only build optimizer/scheduler policy**

First add the concrete default metadata hooks to BaseModel and make the minimal common metadata-save/validate plus clipping corrections in BaseTrainer, keeping all other lifecycle behavior unchanged. Then remove config/model/checkpoint/forward/loss/decode code from DriveMoETrainer. Export the thin class as `Trainer`; its class body contains only `build_optimizer` and `build_scheduler`, returning the exact ordered conditional sequences consumed by BaseTrainer.

- [ ] **Step 7: Remove the legacy entry and run DriveMoE plus full tests**

Run: `python -m pytest -q tests/test_drivemoe_model_entry.py tests/test_drivemoe_optimizer_semantics.py tests/test_drivemoe_processor_parity.py tests/test_optimizer_scheduler_hooks.py tests/test_autovla_model_entry.py tests`

Expected: `drivemoe` is absent from both live legacy mapping aliases; `trainer_class()`/`build_trainer()` conventionally select exported `Model`, `Processor`, and thin `Trainer`; all other legacy entries remain unchanged and all tests pass.

- [ ] **Step 8: Commit Task 6**

```bash
git add -- cwmdrivevla/models/drivemoe/drivemoe.py cwmdrivevla/models/drivemoe/normalization.py cwmdrivevla/models/drivemoe/processor.py cwmdrivevla/models/drivemoe/trainer.py cwmdrivevla/models/base.py cwmdrivevla/models/__init__.py cwmdrivevla/engine/trainer.py tests/test_autovla_model_entry.py tests/test_drivemoe_model_entry.py tests/test_drivemoe_optimizer_semantics.py tests/test_drivemoe_processor_parity.py tests/test_base_trainer_model_contract.py tests/test_optimizer_scheduler_hooks.py
git commit -m "refactor: isolate DriveMoE optimizer policy"
```

### Task 7: Migrate UniDriveVLA and remove all legacy trainer dispatch

**Files:**
- Create: `cwmdrivevla/models/unidrivevla/unidrivevla.py`
- Create: `cwmdrivevla/models/unidrivevla/official_runtime.py`
- Modify: `cwmdrivevla/models/unidrivevla/processor.py`
- Modify: `cwmdrivevla/models/unidrivevla/output_adapter.py`
- Rewrite: `cwmdrivevla/models/unidrivevla/trainer.py`
- Modify: `cwmdrivevla/models/__init__.py`
- Modify: `cwmdrivevla/engine/trainer.py`
- Modify: `tools/train.py`
- Modify: `tools/inference.py`
- Modify: all six existing `cfgs/unidrivevla/*stage*.yaml` training-compatibility recipes
- Create: `cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml`
- Create: `cfgs/unidrivevla/nuscenes_stage3_8b_inference.yaml`
- Create: `tests/test_unidrivevla_model_entry.py`
- Create: `tests/test_unidrivevla_official_runtime.py`
- Create: `tests/test_unidrivevla_batching.py`
- Create: `tests/test_unidrivevla_temporal_state.py`
- Create: `tests/test_unidrivevla_optimizer_semantics.py`
- Create: `tests/test_framework_checkpoint_compatibility.py`
- Modify: `tests/test_autovla_model_entry.py`
- Modify: `tests/test_minimal_custom_model.py`
- Modify: `tests/test_base_trainer_model_contract.py`
- Modify: `tests/test_optimizer_scheduler_hooks.py`
- Create before migration: `tests/fixtures/checkpoints/unidrivevla_legacy.pt`
- Create before migration: `tests/fixtures/checkpoints/unidrivevla_legacy.sha256`

**Interfaces:**
- Produces: `Model = UniDriveVLAModel`.
- Produces: `Processor = UniDriveVLAProcessor` with `from_model`.
- Produces: `Trainer = UniDriveVLATrainer`, implementing only `build_optimizer` and `build_scheduler`.
- Removes: the final `LEGACY_TRAINER_SPECS`, `configure_*`, `forward_native`, `compute_loss`, and `decode_predictions` compatibility paths.
- Supports as an official-result route: final Stage-3 nuScenes open-loop inference with the native repository `stage2` architecture config. Bench2Drive construction may be smoke-tested, but its paper result is CARLA closed-loop and is not a generic offline-evaluation claim.
- Does not claim official distributed-training parity: the official VLM pretrain, co-training, DeepSpeed/ZeRO, sequence sampler, gradient checkpointing, EMA, and MMCV hook lifecycle remain outside BaseTrainer.

- [ ] **Step 0: Record the official stage map and make checkpoint roles unambiguous**

Lock upstream source revision `xiaomi-research/unidrivevla@a93c175` and the naming mismatch in tests/comments: released/paper Stage 1 is VLM pretraining; released Stage 2 uses the repository `stage1` downstream config; final released Stage 3 uses the repository `stage2` config. The user's `UniDriveVLA_Stage3_Nuscenes_2B.pt` is a final DeepSpeed/MMCV dictionary whose model state lives under `module`, contains only the official `planning_head.*` subset, and omits optimizer/scheduler state; it is an official overlay for construction/evaluation, not a framework resume checkpoint or a self-contained model. Native repository `stage2` training (released Stage 3) requires the previous released Stage-2 checkpoint through `load_from`; released Stage 2/native `stage1` does not. Final evaluation first constructs from the matching released Stage-1 HF directory and then requires a compatible released Stage-3 overlay with a non-zero meaningful key match; it never falls through to random parameters.

- [ ] **Step 1: Write failing runtime, construction, checkpoint, and output tests**

Before changing the old trainer, generate and hash a small committed legacy Uni checkpoint fixture with named parameters, named buffers, and distinguishable optimizer/scheduler/scaler/global-step state. Use controlled fake official modules to prove construction-mode checkpoint selection, including MMCV `.pth`, DeepSpeed `module`, framework checkpoint separation, prefix normalization, shape diagnostics, strict and `strict=False` results, and a mandatory non-zero matched-key count. Proxy full `state_dict(destination, prefix, keep_vars)` and installed-PyTorch-compatible `load_state_dict(strict, assign)` signatures without a `native_model.` prefix.

In separate runtime tests, require a mutation-free preflight for the selected flavor root, both public package aliases, pinned Transformers 4.57.1, Qwen overlay, vendor stack, and required assets. Only after every preflight succeeds may aliases/shims/backend state be installed. Restore cwd and environment on success and every failure; clean package attributes and `sys.modules` after partial overlay failure; make successful same-flavor activation idempotent; reject flavor switching before partial mutation. Resolve the official config, working directory, Stage-1 VLM directory, final/initializer checkpoint, DeepSpeed config when training, and only the OccVAE/anchors referenced by the selected native config to absolute paths while still inside the official root. OccVAE is mandatory for nuScenes but must not be imposed on Bench2Drive.

Lock the exact native call `native_model(return_loss=self.training, **native_batch)`, loss aggregation, and per-sample output nesting. nuScenes final inference supports planning, detection, map, and motion; tracking is code-supported but has no published official number and is opt-in; occupancy is training-only and must not be requested at inference. Bench2Drive's framework output is planning-only and is explicitly an offline smoke, not its official CARLA metric. Validate canonical/output/meta lengths, missing or mixed native nesting, DataContainer/list unwrapping, task metadata, and sample ordering. Add an exact public-processor history test using raw VAD offsets `[[1,0],[2,0],[3,0],[4,0],[99,0]]`: official `hist_steps=4,use_cumsum=True` must produce batched `hist_traj=[[[-9,0],[-7,0],[-4,0],[0,0]]]`, not the five raw offsets. Add a separate `N<4` case proving the official transform returns only `N` steps and never pads history to four.

- [ ] **Step 2: Run the new entry tests and verify RED**

Run: `python -m pytest -q tests/test_unidrivevla_model_entry.py tests/test_unidrivevla_official_runtime.py tests/test_unidrivevla_batching.py tests/test_unidrivevla_temporal_state.py`

Expected: the same-name entry does not exist.

- [ ] **Step 3: Move official runtime activation into one transactional helper**

Move the flavor-scoped environment, project-root/asset resolution, Qwen overlay, MMCV/DeepSpeed compatibility, and vendor activation out of the trainer into `official_runtime.py`, satisfying every atomicity and restoration invariant from Step 1. Importing/resolving the same-name entry must not import MMCV, MMDetection, DeepSpeed, Transformers, Qwen, or either native project tree.

- [ ] **Step 4: Implement UniDriveVLAModel and Processor.from_model**

Use runtime-aware `from_config` to set effective `NUM_GPUS` before `Config.fromfile` computes `runner.max_iters`: a distributed run rejects an explicitly configured mismatch; a non-distributed run records the configured value but evaluates with one effective GPU. Build the official detector, load the mode-appropriate official checkpoint, create the native transform, route `forward` through the exact call above, aggregate losses in `get_loss`, and reuse the output adapter from `get_predictions`. Expose official runtime-derived `runner.max_iters`/grad clipping through `get_trainer_defaults`. Expose read-only configured/runtime GPU attributes on the model; update both public tools to read diagnostics from `trainer.model`, not a legacy trainer attribute.

`Processor.from_model(full_config, model)` consumes the model-owned native transform. It must preserve canonical batch size and unwrap official DataContainer/list nesting without dropping fields. The final nuScenes path requires `ego_history`; fail before native forward with sample context if history is absent rather than allowing the native `hist_traj.detach()` crash. Treat canonical nuScenes `ego.history` from the VAD cache as raw per-step offsets and reproduce official `LoadAnnotations3D_E2E`: truncate to the first four steps, compute `cumsum(axis=0)`, then subtract the last cumulative position. Pass only that current-ego-relative tensor as `hist_traj`, and keep reader/processor ownership explicit so cached data is not transformed twice.

- [ ] **Step 5: Preserve temporal inference state without cross-scene leakage**

Require `DATALOADER.SHUFFLE=false` and `EVAL_SAMPLER=scene_contiguous` in both final inference YAMLs. Before each native inference forward, compare per-batch-slot scene IDs, batch size, and continuity metadata with the preceding call; reset every native instance-bank/queue cache for a new scene, changed batch layout, or discontinuity. Tests must cover two scenes, batch-size changes, repeated same-scene frames, and two ranks, proving no cross-scene state while retaining within-scene temporal state. Do not claim the framework training sampler matches the official GroupInBatch/sequence-slot sampler.

- [ ] **Step 6: Write failing official optimizer/scheduler compatibility tests**

Assert that the official non-DeepSpeed/MMCV compatibility branch calls `mmcv.runner.build_optimizer(model.native_model, deepcopy(official.optimizer))` and receives an unmodified copy of the native config, including type, betas, decay, longest alphabetical custom-key matching, non-trainable parameters, and `bypass_duplicate`; absence of MMCV fails explicitly while tests may inject a recording builder. Cover the maintained recipes: nuScenes repository stage1/stage2 LR `2e-4`/`1e-4`, weight decay `1e-7`, VLM multiplier `0.5`, no clip, linear warmup ratio `1/3`; Bench2Drive LR `2e-4`/`1e-4`, weight decay `.01`, clip norm 5, linear warmup ratio `.01`. Explicitly characterize that released configs enable DeepSpeed and use upstream `build_optimizer_manual` with different parameter-selection semantics; that path is outside the framework claim.

Match the pinned MMCV iter-based cosine/linear-warmup LR trace exactly at iteration zero, warmup boundary, final iteration, gradient accumulation, and checkpoint resume, including MMCV's pre-iteration hook timing even though BaseTrainer invokes a scheduler after optimizer steps. Treat a missing `lr_config.by_epoch` as false under IterBasedRunner, matching its hook registration rather than the updater's standalone default. Reject unsupported policy/warmup/by-epoch settings rather than approximating them. Preserve model-provided `runner.max_iters` defaults while keeping explicit `TRAINER.MAX_STEPS`, `--epochs`, and `--max-steps` precedence deterministic. These are official non-DeepSpeed/MMCV optimizer/scheduler compatibility guarantees only, not released DeepSpeed or full distributed-training parity.

- [ ] **Step 7: Rewrite the Uni trainer as optimizer policy only**

Use the official non-DeepSpeed/MMCV optimizer builder on `model.native_model`; do not retain a handwritten fallback or pass the wrapper with prefixed names. Keep the `UniDriveVLATrainer` class body limited to `build_optimizer` and `build_scheduler`; any scheduler adapter is a module-level helper. BaseTrainer consumes model-provided runner/grad-clip defaults without overriding explicit framework config or CLI values. Do not present this thin Trainer as reproducing the released DeepSpeed `build_optimizer_manual` branch.

- [ ] **Step 8: Correct public configs and encode the supported evaluation route**

Add `nuscenes_stage3_2b_inference.yaml` and `nuscenes_stage3_8b_inference.yaml`. Each declares `MODEL.PUBLISHED_STAGE: stage3`, `MODEL.NATIVE_CONFIG_STAGE: stage2`, and `MODEL.CHECKPOINT_ROLE: released_stage3_overlay`; uses the native repository `stage2` architecture config; requires a final released Stage-3 checkpoint plus matching released Stage-1 VLM directory, OccVAE, `kmeans_det_900.npy`, `kmeans_map_100.npy`, and `kmeans_motion_6.npy`; includes `SOURCE.CONTEXT_CACHE` for `vad_nuscenes_infos_temporal_val.pkl`, whose `gt_ego_his_trajs` values are raw per-step offsets transformed exactly once by the Processor; includes `ego_history`; requests only planning/detection/map/motion by default; omits training-only `STAGE1_CHECKPOINT`, DeepSpeed JSON, occupancy, and hard-coded training GPU counts; and pins `DATALOADER.BATCH_SIZE: 1`, `SHUFFLE: false`, and `EVAL_SAMPLER: scene_contiguous`. Batch size one is mandatory because the existing sampler assigns whole scenes to ranks but does not provide stable temporal identities for multiple batch slots. Document `planing_gt_segmentation_val` as a protocol-side requirement for the ST-P3/UniAD collision scorers, not as a model-construction asset.

Annotate all six existing downstream training recipes with explicit `PUBLISHED_STAGE`, `NATIVE_CONFIG_STAGE`, and `CHECKPOINT_ROLE` fields plus `OFFICIAL_DISTRIBUTED_TRAINING_PARITY: false`. Native `stage1` recipes map to released Stage 2 and declare `CHECKPOINT_ROLE: none`; native `stage2` recipes map to released Stage 3 and declare `CHECKPOINT_ROLE: released_stage2_initializer`, and their `STAGE1_CHECKPOINT` comment must say it is the released-Stage-2/native-stage1 initializer. Keep their authoritative optimizer values but do not present them as complete reproduction configs. Do not add a generic Bench2Drive "official evaluation" YAML: the paper result requires CARLA 0.9.15, the official leaderboard agent/PID controller, 220 route splits, and separate closed-loop metrics. A future `bench2drive_stage3_2b_offline_smoke.yaml` may be added only with "offline smoke, no official metric parity" in its name and documentation.

- [ ] **Step 9: Write framework checkpoint compatibility tests before cleanup**

Load the committed pre-refactor DriveMoE and Uni fixtures rather than regenerating them with new code. Save and load representative one- and two-optimizer trainers; assert the exact model key set, optimizer/scheduler counts and order, scaler/global-step restoration, and the parameter-name-to-distinguishable-optimizer-state mapping.

- [ ] **Step 10: Remove the final legacy and computation compatibility paths**

Delete `LEGACY_TRAINER_SPECS`, its `TRAINER_SPECS` alias/export, legacy-first discovery branches, `_live_legacy_trainer_types`, `_is_legacy_trainer`, the public and private computation-dispatch wrappers, and `configure_optimizer(s)`/`configure_scheduler(s)` compatibility. Make BaseTrainer call `self.model(...)`, `self.model.get_loss(...)`, and `self.model.get_predictions(...)` directly. Update the four named legacy-compatibility test files above and add an AST/source negative test proving the obsolete hooks and tables no longer exist. Keep only `Trainer = BaseTrainer` as a documented class-name alias if external imports still require it.

- [ ] **Step 11: Run UniDrive, checkpoint, structural, and full local tests**

Run: `python -m pytest -q tests/test_unidrivevla_model_entry.py tests/test_unidrivevla_official_runtime.py tests/test_unidrivevla_batching.py tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_optimizer_semantics.py tests/test_framework_checkpoint_compatibility.py tests`

Expected: all four maintained models resolve conventionally; the final nuScenes configs validate the exact asset/task/temporal contract; dependency-light imports remain clean; obsolete legacy dispatch is absent; all tests pass.

- [ ] **Step 12: Commit Task 7**

```bash
git add cwmdrivevla/models/unidrivevla/unidrivevla.py cwmdrivevla/models/unidrivevla/official_runtime.py cwmdrivevla/models/unidrivevla/processor.py cwmdrivevla/models/unidrivevla/output_adapter.py cwmdrivevla/models/unidrivevla/trainer.py cwmdrivevla/models/__init__.py cwmdrivevla/engine/trainer.py tools/train.py tools/inference.py cfgs/unidrivevla/nuscenes_stage1_2b.yaml cfgs/unidrivevla/nuscenes_stage1_8b.yaml cfgs/unidrivevla/nuscenes_stage2_2b.yaml cfgs/unidrivevla/nuscenes_stage2_8b.yaml cfgs/unidrivevla/bench2drive_stage1_2b.yaml cfgs/unidrivevla/bench2drive_stage2_2b.yaml cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml cfgs/unidrivevla/nuscenes_stage3_8b_inference.yaml tests/test_unidrivevla_model_entry.py tests/test_unidrivevla_official_runtime.py tests/test_unidrivevla_batching.py tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_optimizer_semantics.py tests/test_framework_checkpoint_compatibility.py tests/test_autovla_model_entry.py tests/test_minimal_custom_model.py tests/test_base_trainer_model_contract.py tests/test_optimizer_scheduler_hooks.py tests/fixtures/checkpoints/unidrivevla_legacy.pt tests/fixtures/checkpoints/unidrivevla_legacy.sha256
git commit -m "refactor: complete convention model migration"
```

### Task 8: User-facing docs, architecture audit, and dependency-light release gate

**Files:**
- Modify: `README.md`
- Modify: `docs/0.get_started.md`
- Modify: `docs/1.model_zoo.md`
- Modify: `docs/3.detailed_config.md`
- Modify: `docs/4.how_to_create_your_model.md`
- Modify: `docs/5.evaluation.md`
- Modify: `docs/6.architecture.md`
- Modify: `docs/7.advanced_usages.md`
- Modify: `docs/superpowers/specs/2026-08-29-unified-model-adapter-architecture-design.md` only if implementation exposed a factual mismatch
- Modify: `docs/superpowers/plans/2026-08-30-openstereo-base-trainer-refactor.md` only if implementation exposed a factual mismatch
- Create: `tests/test_model_trainer_surface.py`
- Verify: `tests/test_public_runner_wiring.py`

**Interfaces:**
- Documents: normal model = same-name Model + complete YAML; optional Processor; rare thin Trainer.
- Documents: separate model experiment and evaluation protocol commands/configs.
- Documents: official checkpoint versus framework resume checkpoint.

- [ ] **Step 1: Write the final documentation examples from the tested Toy API**

Use the exact tested imports and signatures. Show a normal model with `forward/get_loss`, an inference-only model returning task predictions, a `Processor.from_model` example, and a Trainer containing only `build_optimizer/build_scheduler`. Do not show a central registry edit.

- [ ] **Step 2: Replace stale “method trainer owns model semantics” text**

Update architecture diagrams and integration instructions so Readers/Tasks/Processors/Models/PredictionRecords/ProtocolEvaluators match the implemented boundary. Keep model YAML and evaluation YAML separate.

- [ ] **Step 3: Audit imports and source containment**

Run:

```bash
python -c "import sys; import cwmdrivevla.models; print(sorted(name for name in sys.modules if name.startswith('cwmdrivevla.models.')))"
rg -n "TRAINER_SPECS|ModelAdapter|forward_native|compute_loss|decode_predictions|def configure_optimizers|def configure_schedulers" cwmdrivevla/engine cwmdrivevla/models/__init__.py cwmdrivevla/models/*/trainer.py tools README.md docs/0.get_started.md docs/3.detailed_config.md docs/4.how_to_create_your_model.md docs/5.evaluation.md docs/6.architecture.md docs/7.advanced_usages.md
rg -n "(^|\.)third_party" cwmdrivevla tools
python -m pytest -q tests/test_model_trainer_surface.py
```

Expected: importing `cwmdrivevla.models` imports no heavy model stack; obsolete framework hook definitions/design language are absent except historical experiment text; the AST-based trainer-surface test proves every maintained model Trainer defines only `build_optimizer`/`build_scheduler` plus harmless class metadata, while AutoVLA may call its native module's existing `configure_optimizers()`; maintained runtime code has no repository-level third-party import.

- [ ] **Step 4: Run the full dependency-light release gate**

Run: `python -m pytest -q tests`

Expected: all tests pass, with skips only for unavailable optional official stacks/assets.

- [ ] **Step 5: Run syntax/package checks**

Run:

```bash
python -m compileall -q cwmdrivevla tools
python -m pip install -e . --no-deps
python -c "from cwmdrivevla.models import available_models; print(available_models())"
git diff --check
```

Expected: all commands succeed and list the four maintained models plus only explicitly registered test models inside their test process.

- [ ] **Step 6: Commit Task 8**

```bash
git add README.md docs/0.get_started.md docs/1.model_zoo.md docs/3.detailed_config.md docs/4.how_to_create_your_model.md docs/5.evaluation.md docs/6.architecture.md docs/7.advanced_usages.md tests/test_model_trainer_surface.py docs/superpowers/specs/2026-08-29-unified-model-adapter-architecture-design.md docs/superpowers/plans/2026-08-30-openstereo-base-trainer-refactor.md
git commit -m "docs: explain model-only integration workflow"
```

### Task 9: Server smoke/parity verification and experiment record

**Files:**
- Create: `docs/experiments/2026-08-30-openstereo-base-trainer-refactor.md`
- Do not commit: model weights, datasets, generated predictions, caches, or environment directories.

**Interfaces:**
- Consumes: verified local commits from Tasks 1–8.
- Produces: commands, environment/asset inventory, commit IDs, sample counts, hashes/comparisons, metrics when actually computed, and explicit skipped-gate evidence.

- [ ] **Step 1: Synchronize the committed worktree state to the qian.zhou server checkout**

Target code root:

```text
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
```

Transfer only tracked source changes from the reviewed commits. Preserve server-local config overrides, outputs, datasets, checkpoints, environments, and `third_party` parity references. Verify local and server `git rev-parse HEAD`/source-tree diff before running.

- [ ] **Step 2: Run the dependency-light suite in the server environment**

Use the qian.zhou environment selected for the integrated framework and run `python -m pytest -q tests`. Record Python/PyTorch/CUDA versions, GPU visibility, commit, and exact pass/skip/fail counts.

- [ ] **Step 3: Repeat the mandatory OpenDriveVLA two-GPU 100-sample parity gate**

Run new framework inference with `torchrun --nproc_per_node=2`, the maintained nuScenes inference config, local override, and `DATALOADER.MAX_SAMPLES: 100`/scene-contiguous sampling. In separate temporary checkouts, run both the immutable pre-refactor integration revision `0ffc0359b3691d1551952985d02cafdbb98c59c8` and the maintained official reference with the same official checkpoint, samples, runtime flags, and ordering. Compare the new framework against both oracles for generated answers byte-for-byte and parsed trajectories value-for-value, recording counts and artifact hashes. A result other than 100/100 for every required comparison blocks release claims and triggers a failing characterization test before a fix.

- [ ] **Step 4: Run conditional official-route startup smokes where assets exist**

For AutoVLA+NAVSIM, AutoVLA+nuScenes, DriveMoE+Bench2Drive, and final Stage-3 UniDriveVLA+nuScenes, inspect the named config, checkpoint, dataset, and runtime asset first. When complete, run two-GPU inference on a small fixed sample subset and compare the framework's native/canonical outputs with the maintained official reference. The UniDriveVLA nuScenes gate uses `nuscenes_stage3_2b_inference.yaml` (or its 8B counterpart), includes the Stage-1 VLM directory, OccVAE, VAD temporal cache, and det/map/motion anchors, and excludes occupancy. Also run one real AutoVLA GRPO batch when its reward/reference/data assets exist; if the shared loop cannot execute it, the gate fails and the fix remains inside the tested AutoVLA model-local runtime bridge rather than adding a general or private Trainer hook.

UniDriveVLA+Bench2Drive is not a two-GPU offline parity smoke. Run it as an official gate only when CARLA 0.9.15, the 220 route splits, official leaderboard agent/PID controller, final B2D Stage-3 weight, Stage-1 VLM directory, anchors, and separate compatible environment are present; compute the complete official closed-loop metric suite. Any info-PKL framework pass is labeled `offline construction smoke` and cannot be compared with the paper's closed-loop result. When any route is incomplete, record the exact missing absolute path/package/reference and the ready-to-run command; label it `not run`, not `pass`. Dependency-light fakes never establish result parity.

- [ ] **Step 5: Write the experiment record with evidence and caveats**

The record begins with an outcome table containing `pass`, `fail`, or `not run`; distinguishes dependency-light, mandatory server, and conditional gates; links output paths without committing large artifacts; and explicitly states that sampled output parity is not full-validation metric parity.

- [ ] **Step 6: Re-run local documentation and full tests after recording**

Run: `python -m pytest -q tests && git diff --check`

Expected: all tests pass and the record introduces no formatting errors.

- [ ] **Step 7: Commit Task 9**

```bash
git add docs/experiments/2026-08-30-openstereo-base-trainer-refactor.md
git commit -m "test: record unified trainer parity checks"
```

After Task 9, run the required whole-branch review, verification-before-completion checks, and finishing-a-development-branch workflow. Pushing to a shared GitHub branch or overwriting a shared server checkout is performed only under the user's existing explicit authorization and only after the reviewed commit range is identified.
