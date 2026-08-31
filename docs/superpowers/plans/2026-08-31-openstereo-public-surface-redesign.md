# OpenStereo-Style Public Surface Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce CWMDriveVLA to two public commands and one authoritative, OpenStereo-style YAML configuration path without changing official model/checkpoint behavior.

**Architecture:** Keep BaseTrainer as the common lifecycle owner and keep optional model trainers limited to optimizer/scheduler hooks. Normalize public experiments around nested `DATA`, compile declarative inline model configuration into preserved native constructors, and retain executable MMCV Python configs only behind stable internal recipe names. `tools/eval.py` orchestrates distributed prediction and rank-zero protocol scoring while preserving offline rescoring.

**Tech Stack:** Python 3.10+, PyTorch/torchrun, PyYAML, OmegaConf/Hydra, MMCV/MMDetection3D compatibility runtimes, pytest.

**Spec:** `docs/superpowers/specs/2026-08-31-openstereo-public-surface-redesign.md`

## Global Constraints

- Only `tools/train.py` and `tools/eval.py` are public Python entry files.
- Public YAML is the authoritative experiment configuration.
- Upstream official repositories are parity references, never normal runtime dependencies.
- Do not change checkpoint key domains, prompt/token semantics, temporal ordering, precision defaults, or canonical prediction schemas without a failing parity test.
- Model-specific Trainer classes may override only `build_optimizer` and `build_scheduler`.
- Machine-specific paths live in ignored local override files.
- Run all dependency-heavy and GPU tests on the development machine, not the local Windows machine.

---

### Task 1: Lock the public configuration contract

**Files:**
- Create: `tests/test_public_config_contract.py`
- Modify: `cwmdrivevla/datasets/__init__.py`
- Modify: `cwmdrivevla/utils/config.py`
- Modify: `tests/test_dataloader_max_samples.py`

**Interfaces:**
- Produces: `experiment_data_config(config) -> dict[str, Any]` in `cwmdrivevla.utils.config`.
- Produces: public support for nested `DATA.NAME/ROOT/SOURCE/...` with legacy flat input retained.

- [ ] **Step 1: Write failing tests for nested data selection and banned public fields**

  Add behavior tests proving `build_dataset` receives nested `DATA`, `DATALOADER`
  remains top-level, maintained YAMLs have one schema, and maintained configs do
  not expose `OFFICIAL_CONFIG_FILE`, `WORKING_DIRECTORY`, `NATIVE_CONFIG_STAGE`,
  `CHECKPOINT_ROLE`, `CONFIG_ENV`, `/path/to`, or `/file_system/`.

- [ ] **Step 2: Run the focused tests and verify the expected failures**

  Run on the development machine:
  `python -m pytest tests/test_public_config_contract.py tests/test_dataloader_max_samples.py -q`.
  Expected: failures identify flat public configs and the missing shared data-config helper.

- [ ] **Step 3: Implement the shared data-config selector**

  Add `experiment_data_config` that prefers nested `DATA` for experiment
  documents, accepts `DATA_CONFIG` and the legacy flat `DATASET` layout, and
  never confuses an independently loaded evaluation document with an experiment.
  Make datasets use this one helper instead of a second normalization utility.

- [ ] **Step 4: Verify the focused tests pass**

  Run the same focused test command. Expected: data-selection tests pass; YAML
  contract tests remain red until Tasks 2-5 migrate configs.

### Task 2: Make AutoVLA public YAML authoritative

**Files:**
- Create: `cwmdrivevla/models/autovla/configuration.py`
- Create: `cwmdrivevla/models/autovla/native.py`
- Modify: `cwmdrivevla/models/autovla/autovla.py`
- Modify: `cwmdrivevla/models/autovla/processor.py`
- Modify: `cwmdrivevla/models/autovla/trainer.py`
- Modify: `cfgs/autovla/*.yaml`
- Delete: `cwmdrivevla/models/autovla/official_configs/**/*.yaml`
- Modify: `tests/test_autovla_model_entry.py`
- Modify: `tests/test_autovla_grpo_runtime.py`
- Modify: `tests/test_autovla_optimizer_parity.py`

**Interfaces:**
- Produces: `compile_autovla_config(experiment_config) -> dict[str, Any]`.
- Consumes: nested `DATA`, `DATALOADER`, `MODEL.CONFIG`, `TRAINER`, and `OPTIMIZATION`.

- [ ] **Step 1: Write a failing inline-config construction test**

  The fixture must contain no model-local config path. Assert that the compiled
  lowercase native mapping contains hand-written expected model, generation,
  training, and GRPO data values and that source mappings are not mutated.

- [ ] **Step 2: Verify the test fails because the adapter still requires `OFFICIAL_CONFIG_FILE`**

- [ ] **Step 3: Implement the config compiler and responsibility split**

  Move the preserved native `AutoVLA` implementation into `native.py`. Put
  config projection/path resolution in `configuration.py`. Keep `autovla.py`
  focused on BaseModel construction, loss, prediction, checkpoint adaptation,
  and state-dict identity. Reject legacy raw config-path fields with a migration
  message.

- [ ] **Step 4: Embed effective AutoVLA settings in each public YAML**

  Keep model architecture/generation/RL settings under `MODEL.CONFIG`; keep
  common optimizer, loader, epoch, precision, and data settings in their common
  sections. Use repository-relative `data/` and `weights/` defaults.

- [ ] **Step 5: Run all AutoVLA unit and parity-characterization tests**

  Run: `python -m pytest tests/test_autovla_*.py tests/test_framework_checkpoint_compatibility.py -q`.

### Task 3: Make DriveMoE public YAML authoritative

**Files:**
- Create: `cwmdrivevla/models/drivemoe/configuration.py`
- Modify: `cwmdrivevla/models/drivemoe/drivemoe.py`
- Modify: `cwmdrivevla/models/drivemoe/trainer.py`
- Modify: `cfgs/drivemoe/*.yaml`
- Delete: `cwmdrivevla/models/drivemoe/official_configs/**/*.yaml`
- Modify: `tests/test_drivemoe_model_entry.py`
- Modify: `tests/test_drivemoe_optimizer_semantics.py`
- Modify: `tests/test_drivemoe_processor_parity.py`

**Interfaces:**
- Produces: `compile_drivemoe_config(experiment_config) -> tuple[dict[str, Any], DictConfig]`.
- Consumes: complete public `MODEL.CONFIG`, `MODEL.ASSET_ROOT`, checkpoint/statistics fields, and common optimizer settings.

- [ ] **Step 1: Write a failing inline OmegaConf construction test**

  Assert exact hand-written values for stage, dimensions, router counts,
  criterion weights, generation steps, optimizer groups, and scheduler fields.
  Assert only pinned `src.model.*` targets are rewritten.

- [ ] **Step 2: Verify the test fails because the adapter requires a YAML path**

- [ ] **Step 3: Implement the inline compiler**

  Create OmegaConf directly from `MODEL.CONFIG`, preserve unresolved
  interpolations, register only the safe numeric arithmetic resolver, resolve
  asset paths against `ASSET_ROOT`, and remove duplicate override application
  from `DriveMoEModel.from_config`.

- [ ] **Step 4: Move complete effective DriveMoE graphs into public configs**

  The three maintained experiment YAMLs must include their exact stage/eval
  graph instead of a pointer to model-local YAML. Retain statistics JSON as a
  model resource or explicit user asset, not as a second experiment config.

- [ ] **Step 5: Run DriveMoE unit, optimizer, checkpoint, and parity tests**

  Run: `python -m pytest tests/test_drivemoe_*.py tests/test_framework_checkpoint_compatibility.py -q`.

### Task 4: Hide UniDriveVLA executable configs behind stable recipes

**Files:**
- Create: `cwmdrivevla/models/unidrivevla/configuration.py`
- Modify: `cwmdrivevla/models/unidrivevla/official_runtime.py`
- Modify: `cwmdrivevla/models/unidrivevla/unidrivevla.py`
- Modify: `cwmdrivevla/models/unidrivevla/processor.py`
- Modify: `cfgs/unidrivevla/*.yaml`
- Modify: `tests/test_unidrivevla_model_entry.py`
- Modify: `tests/test_unidrivevla_official_runtime.py`
- Modify: `tests/test_unidrivevla_strict_parity.py`

**Interfaces:**
- Produces: immutable `UniDriveVLARecipe` values and `resolve_recipe(model_config, world_size)`.
- Produces: internal runtime plan with bundled config path, native stage, checkpoint role, environment, and source identity.
- Consumes: public `MODEL.RECIPE`, `MODEL.ASSET_ROOT`, `MODEL.ASSETS`, `MODEL.CHECKPOINT`, and optional `MODEL.NATIVE_OVERRIDES`.

- [ ] **Step 1: Write failing recipe-resolution table tests**

  Cover every maintained nuScenes/Bench2Drive stage/size combination. Assert
  exact internal config identity, native stage, checkpoint role, asset
  requirements, runtime GPU derivation, invalid recipe errors, and no mapping
  mutation.

- [ ] **Step 2: Verify current raw-field configs fail the desired contract**

- [ ] **Step 3: Implement recipe resolution before native preflight**

  Translate public assets to the temporary environment required by official
  Python configs, derive `NUM_GPUS` from distributed world size, apply
  declarative overrides to the parsed MMCV config, and record a deterministic
  source/config identity. Keep transactional import/environment restoration.

- [ ] **Step 4: Migrate all UniDriveVLA public YAMLs**

  Remove raw Python paths and derived/internal fields. Use repository-relative
  conventional asset defaults and explicit recipe names.

- [ ] **Step 5: Run all UniDriveVLA runtime, batching, checkpoint, optimizer, temporal, and strict-parity tests**

  Run: `python -m pytest tests/test_unidrivevla_*.py tests/test_framework_checkpoint_compatibility.py -q`.

### Task 5: Normalize OpenDriveVLA's native-config boundary

**Files:**
- Modify: `cwmdrivevla/datasets/nuscenes/readers/opendrivevla_online.py`
- Modify: `cwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/uniad_track_map.py`
- Modify: `cfgs/opendrivevla/*.yaml`
- Modify: `tests/test_opendrivevla_reader_modes.py`
- Modify: `tests/test_opendrivevla_official_runtime.py`

**Interfaces:**
- Produces: stable `SOURCE.RECIPE: uniad_stage1_track_map` selection.
- Retains: bundled immutable MMCV Python graph and official checkpoint behavior.

- [ ] **Step 1: Write a failing test that rejects arbitrary online config paths and resolves the built-in recipe**

- [ ] **Step 2: Implement the stable recipe resolver**

  Remove the public arbitrary `ONLINE_CONFIG_FILE` path. Resolve only the known
  bundled graph and preserve official dataset pipeline overrides for root and
  annotation files.

- [ ] **Step 3: Migrate OpenDriveVLA configs to nested DATA and stable paths**

- [ ] **Step 4: Run all OpenDriveVLA reader/model/runtime/prompt tests**

  Run: `python -m pytest tests/test_opendrivevla_*.py -q`.

### Task 6: Replace three lifecycle CLIs with train and eval

**Files:**
- Modify: `cwmdrivevla/evaluation/cli.py`
- Modify: `cwmdrivevla/evaluation/runner.py`
- Modify: `cwmdrivevla/engine/trainer.py`
- Modify: `tools/eval.py`
- Delete: `tools/inference.py`
- Move: `tools/inspect_dataset.py` -> `scripts/inspect_dataset.py`
- Move: parity/verification programs under `tools/` -> `scripts/parity/`
- Modify: `scripts/eval_autovla_navsim.sh`
- Modify: `scripts/eval_opendrivevla_nuscenes.sh`
- Create: `tests/test_unified_eval_cli.py`
- Modify: `tests/test_public_runner_wiring.py`
- Modify: `tests/test_cluster_eval_scripts.py`

**Interfaces:**
- Produces: `tools/eval.py --config ... --eval-config ... --output-dir ...`.
- Produces: `tools/eval.py --predictions ... --eval-config ... --output-dir ...`.
- Produces: `tools/eval.py --config ... --predict-only ...`.

- [ ] **Step 1: Write failing CLI tests for predict+score, predict-only, offline score, multi-protocol output, and rank-zero writes**

  Use the real toy Model/Dataset/evaluator path. Assert outputs and exit status,
  not source strings or mocked command calls.

- [ ] **Step 2: Verify tests fail against the offline-only CLI**

- [ ] **Step 3: Implement orchestration outside BaseTrainer**

  Load experiment and evaluation configs independently. Initialize distributed
  execution only for prediction mode, call `BaseTrainer.predict`, score only on
  rank zero, write one canonical predictions file plus deterministic per-protocol
  metric files and a metrics index, and print the rank-zero result.

- [ ] **Step 4: Remove the metric-owning BaseTrainer facade**

  Delete `BaseTrainer.evaluate`; metrics remain in the evaluation package/CLI.
  Keep `BaseTrainer.predict` unchanged except for any explicit synchronization
  required by the CLI contract.

- [ ] **Step 5: Move maintainer utilities and update imports**

  Make `scripts/parity` importable for its tests. Ensure no normal runtime module
  imports those utilities and no repository-level third-party checkout enters
  `sys.path`.

- [ ] **Step 6: Verify CLI and tool-surface tests**

  Run: `python -m pytest tests/test_unified_eval_cli.py tests/test_public_runner_wiring.py tests/test_cluster_eval_scripts.py tests/test_unidrivevla_strict_parity.py -q`.

### Task 7: Migrate all maintained configs and documentation

**Files:**
- Modify: `cfgs/**/*.yaml`
- Delete: `cfgs/cluster/*.yaml`
- Modify: `README.md`
- Modify: `docs/0.get_started.md`
- Modify: `docs/1.model_zoo.md`
- Modify: `docs/2.prepare_dataset.md`
- Modify: `docs/3.detailed_config.md`
- Modify: `docs/4.how_to_create_your_model.md`
- Modify: `docs/5.evaluation.md`
- Modify: `docs/6.architecture.md`
- Modify: `docs/7.advanced_usages.md`
- Modify: model integration and experiment records that describe current commands.

**Interfaces:**
- Produces: copyable two-command quickstart and local-override guidance.

- [ ] **Step 1: Make the public-config contract test cover every YAML**

- [ ] **Step 2: Migrate config schema and conventional paths**

  Replace flat experiment data with nested `DATA`; remove tracked machine
  overrides and banned placeholders; preserve evaluation protocol documents as
  independent configs.

- [ ] **Step 3: Rewrite current-user documentation around only train and eval**

  Historical experiment records retain provenance but receive a note when an
  old command has been superseded. New examples show multiple `--eval-config`
  arguments and ignored local override files.

- [ ] **Step 4: Run link/text audits and config loading tests**

  Run: `rg -n "tools/(inference|inspect_dataset|verify_|unidrivevla_strict_parity)" README.md docs scripts` and resolve current-instruction references. Run the public config tests.

### Task 8: Full development-machine verification and delivery

**Files:**
- Create: `docs/experiments/2026-08-31-openstereo-public-surface-redesign.md`

**Interfaces:**
- Produces: tested commit, migration notes, exact cluster commands, and recorded limitations.

- [ ] **Step 1: Run static checks locally without installing dependencies**

  Run `python -m compileall` on maintained source and parse every YAML on the
  development machine.

- [ ] **Step 2: Synchronize tracked source to the development-machine repo without overwriting datasets, weights, environments, outputs, local overrides, or third_party references**

- [ ] **Step 3: Run the complete unit suite in the existing development-machine environment**

  Baseline: `638 passed, 1 skipped`. Run `python -m pytest tests -q` and record
  exact new counts, skips, warnings, duration, environment, and commit.

- [ ] **Step 4: Run two-process toy eval and available two-GPU model smoke tests**

  Prove distributed prediction, rank-zero scoring, canonical output, and model
  construction. Record external-asset blockers separately; do not label them
  framework failures.

- [ ] **Step 5: Review the final diff against every spec acceptance criterion**

  Confirm exactly two `tools/*.py`, no banned public config fields/paths, no
  runtime repository-level third_party imports, no duplicated common trainer
  lifecycle, and unchanged parity-characterization results.

- [ ] **Step 6: Commit and prepare synchronization**

  Commit only reviewed tracked source. Do not commit server data, checkpoints,
  outputs, environments, credentials, or local overrides. Push only after fresh
  verification and report the exact commit.

