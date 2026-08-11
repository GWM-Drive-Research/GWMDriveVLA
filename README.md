# CWMDriveVLA

CWMDriveVLA is a source-contained framework for reproducing and developing
vision-language-action methods for autonomous driving. It gives different
methods one dataset contract, one train/inference lifecycle, and explicit
benchmark protocols without rewriting their native model networks.

The release integrates
[AutoVLA](https://github.com/ucla-mobility/AutoVLA),
[DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE),
[OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA), and
[UniDriveVLA](https://github.com/xiaomi-research/unidrivevla). Required model
source and native model configuration are kept inside each model package;
runtime code never imports a repository-level `third_party` checkout.

## Highlights

- **One data contract:** every dataset returns `meta`, `sensors`, `ego`,
  `navigation`, `features`, and `targets`.
- **Clear ownership:** Readers decode storage, Tasks build supervision,
  dataset transforms augment canonical samples, and Processors adapt them to a
  native model.
- **Native model preservation:** each integration keeps the necessary official
  model closure and method-specific configuration.
- **One lifecycle:** the shared Trainer owns AMP, optimization, checkpointing,
  train/predict loops, and canonical prediction export.
- **Protocol-aware evaluation:** metrics are selected by
  `(dataset, task, protocol, version)`, never by model name.
- **One experiment file:** a public YAML under `cfgs/<model>/` describes the
  complete dataset-reader-task-model-trainer route. A second YAML is needed
  only for machine-local paths.

## Supported integrations

| Method | Reproduced route | Public experiments |
|---|---|---|
| AutoVLA | NAVSIM/nuPlan training and nuScenes open-loop inference | [`cfgs/autovla`](cfgs/autovla) |
| DriveMoE | Bench2Drive stage-1/stage-2 training and open-loop action/router inference | [`cfgs/drivemoe`](cfgs/drivemoe) |
| OpenDriveVLA | nuScenes temporal/context/UniAD caches and NAVSIM UniAD feature caches | [`cfgs/opendrivevla`](cfgs/opendrivevla) |
| UniDriveVLA | nuScenes and Bench2Drive unified perception/planning | [`cfgs/unidrivevla`](cfgs/unidrivevla) |

Physical dataset support also includes raw nuScenes, NAVSIM, Bench2Drive,
Waymo, and multimodal conversation exports. See the
[model zoo](docs/1.model_zoo.md) and
[dataset guide](docs/2.prepare_dataset.md) for exact boundaries.

## Quick start

Use the official dependency environment for the method you want to run, then:

```bash
git clone -b release_v1 https://github.com/XiandaGuo/CWMDriveVLA.git
cd CWMDriveVLA
pip install -e .
pip install -e ".[data,evaluation]"  # optional dataset/evaluation dependencies
```

Copy the path fields you need into an untracked `local.yaml`, then inspect the
same experiment that you will train or evaluate:

```bash
python tools/inspect_dataset.py \
  --config cfgs/autovla/navsim_sft_train.yaml \
  --config local.yaml \
  --limit 2

python tools/train.py \
  --config cfgs/autovla/navsim_sft_train.yaml \
  --config local.yaml \
  --output-dir output/autovla_sft
```

Export canonical predictions and score one explicit protocol:

```bash
python tools/inference.py \
  --config cfgs/drivemoe/bench2drive_open_loop_eval.yaml \
  --config local.yaml \
  --output-dir output/drivemoe_open_loop

python tools/eval.py \
  --config cfgs/evaluation/bench2drive/action_drivemoe_v1.yaml \
  --predictions output/drivemoe_open_loop/predictions.jsonl \
  --output output/drivemoe_open_loop/metrics.json
```

The [getting-started guide](docs/0.get_started.md) explains path overrides and
the full workflow.

## Documentation

- [0. Getting started](docs/0.get_started.md) — first inspect, train,
  inference, and evaluation run.
- [1. Model zoo](docs/1.model_zoo.md) — supported methods, experiments,
  checkpoints, and environment boundaries.
- [2. Prepare datasets](docs/2.prepare_dataset.md) — Reader routes, canonical
  samples, and generated preprocessing assets.
- [3. Detailed configuration](docs/3.detailed_config.md) — public experiments,
  local overrides, native configs, and every YAML section.
- [4. Create a model integration](docs/4.how_to_create_your_model.md) — native
  model closure, optional Processor, Trainer, registration, and experiment.
- [5. Evaluation](docs/5.evaluation.md) — prediction records, built-in
  protocols, ground truth, and open/closed-loop boundaries.
- [6. Architecture](docs/6.architecture.md) — data flow, ownership, package
  layout, and source-containment rules.
- [7. Advanced usage](docs/7.advanced_usages.md) — adding Readers, Tasks,
  datasets, transforms, evaluators, and mixed data.

## Repository layout

```text
CWMDriveVLA/
|-- cfgs/
|   |-- autovla/           # complete public experiments, grouped by model
|   |-- drivemoe/
|   |-- opendrivevla/
|   |-- unidrivevla/
|   `-- evaluation/        # one dataset/task/protocol per YAML
|-- cwmdrivevla/
|   |-- datasets/          # datasets, Readers, Tasks, and transforms
|   |-- engine/            # shared Trainer and Processor contracts
|   |-- evaluation/        # evaluator registry and protocol metrics
|   |-- models/            # native model source plus private official configs
|   |-- utils/             # small framework utilities
|   `-- vendor/            # pinned shared MMDetection3D dependency
|-- docs/                  # user and developer guides
|-- tools/                 # inspect, train, inference, and evaluation CLIs
`-- pyproject.toml
```

## Licenses and acknowledgements

Bundled model source is derived from the four upstream research projects linked
above. Keep the included licenses and notices when redistributing it. Dataset,
simulator, checkpoint, and pretrained-model terms are separate and remain
governed by their upstream owners.

The documentation and public experiment layout follow OpenStereo's clear
landing-page-plus-model-config pattern.
