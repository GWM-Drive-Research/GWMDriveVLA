# OpenStereo-Style Public Surface Redesign

## Status

Accepted on 2026-08-31 after the FoundationStereo configuration call chain
was checked against OpenStereo. This document narrows and supersedes the
public-entrypoint and configuration sections of
`2026-08-29-unified-model-adapter-architecture-design.md`. The existing
BaseModel/BaseTrainer contracts remain accepted unless this document says
otherwise.

## Objective

Make CWMDriveVLA feel like one framework rather than four upstream projects
behind wrappers:

- ordinary users run only `tools/train.py` and `tools/eval.py`;
- an experiment YAML is the user-visible source of truth;
- evaluation can predict and score in one command while preserving offline
  rescoring;
- an ordinary custom model still needs only its model definition;
- exact upstream behavior, checkpoint compatibility, and parity evidence are
  preserved.

## Evidence That Changed the Design

OpenStereo's FoundationStereo path passes the top-level experiment
`cfgs.MODEL` directly into the model constructor. Parameters such as
`hidden_dims`, `max_disp`, `vit_size`, and iteration counts are therefore
effective public YAML configuration. DINOv2 config files copied under the
FoundationStereo source tree are not imported by the normal OpenStereo
FoundationStereo train/eval path; they are vendored upstream training assets,
not a second experiment configuration system.

CWMDriveVLA currently differs in six observable ways:

1. `tools/` contains train, inference, offline eval, dataset inspection, and
   parity executables.
2. Users must manually run inference and then scoring for a normal evaluation.
3. Experiment datasets use flat `DATASET/ROOT/SOURCE/...` keys while scoring
   uses `DATA.NAME/...`.
4. AutoVLA and DriveMoE public YAMLs point at a second model-local YAML that
   contains the effective model graph and generation/training parameters.
5. UniDriveVLA public YAMLs expose internal Python-config paths and derived
   implementation fields (`NATIVE_CONFIG_STAGE`, `CHECKPOINT_ROLE`, and
   `CONFIG_ENV`).
6. Tracked cluster overrides contain one developer's absolute GooseFS paths.

The existing trainer architecture is not one of those six defects. BaseTrainer
owns the common lifecycle; AutoVLA, DriveMoE, and UniDriveVLA trainers retain
only optimizer/scheduler policy; OpenDriveVLA correctly has no dedicated
trainer.

## Non-Negotiable Rules

### Two public commands

Only these executable Python files remain under `tools/`:

```text
tools/train.py
tools/eval.py
```

Dataset inspection and parity/reproduction programs move under `scripts/`.
They are maintainer utilities, not alternative framework lifecycles.

### One-command evaluation

`tools/eval.py` supports two modes:

```text
model experiment -> distributed prediction -> canonical JSONL -> rank-0 scoring
existing canonical JSONL -------------------------------> rank-0 scoring
```

The model mode accepts one or more experiment `--config` files and one or more
`--eval-config` protocol files. `--predict-only` stops after canonical export.
The offline mode accepts `--predictions` plus one or more `--eval-config`
files. Only rank zero writes and prints metrics.

Inference is still a first-class internal operation (`BaseTrainer.predict`),
but it is not a third public CLI.

### One public experiment schema

All tracked model experiments use:

```yaml
RUN:
  MODE: train  # or eval
DATA:
  NAME: nuscenes
  ROOT: data/nuscenes
  SPLIT: val
  SOURCE: {}
  INPUTS: []
  TASKS: {}
  TRANSFORMS: {TRAIN: [], EVAL: []}
DATALOADER: {}
MODEL:
  NAME: ExampleVLA
TRAINER: {}
OPTIMIZATION: {}
```

The data layer may continue accepting the old flat layout for compatibility,
but maintained configs and documentation use only the nested `DATA` form.
Experiment and evaluation documents are loaded separately so their `DATA`
sections never overwrite each other.

### Public YAML is authoritative

Values that users reasonably change to define a model, training recipe,
generation policy, optimizer, scheduler, dataset, or metric must be visible in
the public experiment/evaluation YAML. A model adapter must not require a
second YAML from its package.

For AutoVLA and DriveMoE, the existing model-local official YAMLs are ordinary
declarative mappings. Their effective contents move into the model experiment
YAMLs and the adapter consumes the inline mapping.

### Narrow native-config exception

An executable upstream config may remain inside a model package only when the
official builder genuinely executes semantics that cannot be represented
losslessly by safe YAML: Python class references, `_base_` inheritance,
registry objects, imports, or Python expressions. This applies to the pinned
MMCV Python graphs used by UniDriveVLA and OpenDriveVLA.

Such a file is an immutable compatibility asset, not a user configuration
entrypoint:

- public YAML selects a stable built-in recipe name, never a raw source path;
- stage, checkpoint role, and runtime world size are derived and validated;
- machine assets use explicit public `ASSETS`/`ASSET_ROOT` fields;
- optional declarative overrides are applied after the native config is
  resolved;
- the run manifest records the recipe and identity of the resolved native
  config.

EVA-CLIP architecture-catalog JSON files remain internal model resources.
They are factory data, not experiment configurations.

### No tracked machine identity

Tracked configs contain repository-relative conventional paths such as
`data/...` and `weights/...`. They contain neither `/path/to` placeholders nor
developer-specific `/file_system/...` paths. Machine paths belong in ignored
local override files passed as an additional `--config`.

### Model entries stay semantic

The same-name entry (`autovla.py`, `drivemoe.py`, and so on) owns the BaseModel
contract and model-specific computation. Parsing/compiling public config,
native upstream source, and checkpoint adaptation are separate
responsibilities when they make the entry difficult to read. Splits are made
by responsibility, not merely to reduce line counts.

Large built-in Processors are allowed when exact camera, temporal, prompt,
token, or native-container conversion requires them. Their existence must not
become required boilerplate for a normal custom model.

## Model-Specific Configuration Decisions

### AutoVLA

The public `MODEL.CONFIG` contains the effective `model`, `inference`, and
GRPO-only `rl` mappings. Common batch size, workers, optimization, epochs, and
data paths come from `DATALOADER`, `OPTIMIZATION`, `TRAINER`, and `DATA`; a
small compiler produces the lowercase mapping expected by preserved native
AutoVLA classes. `MODEL.ASSET_ROOT` anchors codebook/base-model paths.
`OFFICIAL_CONFIG_FILE` and `WORKING_DIRECTORY` disappear from maintained
configs.

### DriveMoE

The complete Hydra/OmegaConf model graph lives under public `MODEL.CONFIG`.
The adapter creates OmegaConf from that mapping, installs only the safe numeric
resolver already used by the integration, and rewrites pinned upstream class
targets to bundled classes. `MODEL.ASSET_ROOT`, `MODEL.CHECKPOINT`, and
`MODEL.STATISTICS` are explicit. The model-local train/eval YAML copies are
removed.

### OpenDriveVLA

The Hugging Face checkpoint directory remains `MODEL.MODEL_PATH`; its own
`config.json` is part of the weight artifact. The fixed online UniAD Python
graph is selected by a stable source recipe rather than an arbitrary
`ONLINE_CONFIG_FILE`. No model trainer is added.

### UniDriveVLA

The public YAML selects a stable `MODEL.RECIPE` and declares assets in
`MODEL.ASSETS`. Internal recipe metadata resolves the exact flavor, size,
native stage, checkpoint role, and bundled MMCV Python config. Runtime GPU
count comes from the distributed context. Public `MODEL.NATIVE_OVERRIDES`
provides explicit declarative changes without making the Python config path a
user concern.

## Evaluation Backend Boundary

Evaluation remains independent of Model and Trainer. Each evaluator declares
the backend it actually supports. Official devkit/CPU implementations remain
the parity oracle. A NumPy or CUDA implementation may be selected only when it
has an equivalence test against the official protocol. The common CLI must not
pretend every official benchmark is safely GPU-vectorizable.

## Compatibility and Deprecation

- The data builder accepts legacy flat experiment data during migration.
- Offline scoring remains supported through `tools/eval.py --predictions`.
- `BaseTrainer.predict` and canonical prediction files remain stable.
- Framework checkpoint flags remain separate from official model-weight
  fields.
- Removed internal config-path fields fail with an actionable migration error
  instead of being silently ignored.

## Acceptance Criteria

1. Exactly two Python entry files exist under `tools/`.
2. A toy model can train with `tools/train.py` and predict+score with one
   `tools/eval.py` invocation.
3. `tools/eval.py --predictions` reproduces the same metric JSON without model
   construction.
4. All maintained experiment YAMLs use nested `DATA` and have no banned
   machine/internal fields.
5. AutoVLA and DriveMoE require no model-local YAML at runtime.
6. UniDriveVLA public configs contain no bundled Python path, checkpoint-role,
   native-stage, configured GPU-count, or raw environment mapping.
7. Existing official checkpoint and parity characterization tests still pass.
8. The full test suite passes on the development machine; representative
   two-GPU model evaluation reaches model construction/prediction without a
   framework regression when its external assets are present.

