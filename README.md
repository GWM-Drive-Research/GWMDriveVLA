# CWMDriveVLA

CWMDriveVLA is a source-contained framework for reproducing and developing
vision-language-action methods for autonomous driving. It unifies dataset
access, model integration, training, prediction export, and protocol-specific
evaluation without rewriting the native model networks.

The release currently integrates
[AutoVLA](https://github.com/ucla-mobility/AutoVLA),
[DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE),
[OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA), and
[UniDriveVLA](https://github.com/xiaomi-research/unidrivevla). Required model
source is bundled inside `cwmdrivevla`; runtime code does not import a
repository-level `third_party` checkout.

## Highlights

- **One data contract:** every dataset returns `meta`, `sensors`, `ego`,
  `navigation`, `features`, and `targets`.
- **Explicit data boundaries:** Readers decode storage formats; Tasks build
  semantic targets; Processors convert canonical batches into native model
  inputs.
- **Preserved native models:** each method keeps the necessary upstream model
  closure and model-specific behavior.
- **One lifecycle:** the shared Trainer owns AMP, optimization, checkpointing,
  prediction export, and train/predict loops.
- **Protocol-aware evaluation:** evaluators are selected by
  `(dataset, task, protocol, version)`, not by model name.
- **Composable YAML:** dataset, model, experiment, evaluation, and machine-local
  configuration can be combined without editing source files.

## Supported integrations

| Method | Reproduced data route | Model package |
|---|---|---|
| AutoVLA | nuScenes, NAVSIM, and Waymo VLA/planning routes | [`cwmdrivevla/models/autovla`](cwmdrivevla/models/autovla) |
| DriveMoE | Bench2Drive action/planning with expert routing | [`cwmdrivevla/models/drivemoe`](cwmdrivevla/models/drivemoe) |
| OpenDriveVLA | nuScenes temporal/context records plus UniAD feature cache | [`cwmdrivevla/models/opendrivevla`](cwmdrivevla/models/opendrivevla) |
| UniDriveVLA | nuScenes and Bench2Drive unified perception/planning | [`cwmdrivevla/models/unidrivevla`](cwmdrivevla/models/unidrivevla) |

Physical datasets include nuScenes, NAVSIM, Bench2Drive, Waymo, and multimodal
conversation data. See the [model guide](docs/1.model_zoo.md) for integration
boundaries and the [dataset guide](docs/2.prepare_dataset.md) for exact Reader
and preprocessing-artifact routes.

## Getting started

Python 3.10 or newer is required. Start from the official dependency
environment for the method you want to run, then install this package:

```bash
git clone -b clean-release https://github.com/liyiersan/CWMDriveVLA.git
cd CWMDriveVLA
pip install -e .
pip install -e ".[data,evaluation]"  # optional dataset/evaluation dependencies
```

Inspect a configured dataset before loading a model:

```bash
python tools/inspect_dataset.py \
  --config cfgs/datasets/navsim.yaml \
  --limit 2
```

Run training, prediction export, and evaluation through the four stable entry
points under `tools/`. The complete commands and path-override pattern are in
the [getting-started tutorial](docs/0.get_started.md).

## Documentation

- [0. Getting started](docs/0.get_started.md) — installation and the first
  inspect/train/inference/evaluation workflow.
- [1. Model zoo](docs/1.model_zoo.md) — supported model families, data routes,
  checkpoints, and environment boundaries.
- [2. Prepare datasets](docs/2.prepare_dataset.md) — Reader types, canonical
  samples, preprocessing artifacts, and dataset preparation.
- [3. Detailed configuration](docs/3.detailed_config.md) — YAML composition and
  all framework configuration sections.
- [4. Create a model integration](docs/4.how_to_create_your_model.md) — the
  minimal model, optional Processor, Trainer, registry, and YAML workflow.
- [5. Evaluation](docs/5.evaluation.md) — prediction records, built-in
  protocols, ground truth, and closed-loop boundaries.
- [6. Architecture](docs/6.architecture.md) — component ownership, data flow,
  package layout, and source-containment rules.
- [7. Advanced usage](docs/7.advanced_usages.md) — adding Readers, Tasks,
  datasets, transforms, evaluators, and mixed data.

New users should read documents 0–3 in order. Model authors can continue with
4 and 6; benchmark and dataset contributors should continue with 5 and 7.

## Repository layout

```text
CWMDriveVLA/
|-- cfgs/                  # dataset, model, and evaluation YAML
|-- cwmdrivevla/
|   |-- datasets/          # datasets, Readers, Tasks, and transforms
|   |-- engine/            # shared Trainer and Processor contracts
|   |-- evaluation/        # records, evaluator registry, and metrics
|   |-- models/            # one source-contained package per method
|   |-- utils/             # framework utilities
|   `-- vendor/            # pinned shared MMDetection3D dependency
|-- docs/                  # user and developer tutorials
|-- tools/                 # inspect, train, inference, and evaluation entry points
`-- pyproject.toml
```

## Licenses and acknowledgements

CWMDriveVLA contains model source derived from the four upstream research
projects linked above and a pinned MMDetection3D source. Keep the bundled
licenses and notices when redistributing the code. Dataset, simulator,
checkpoint, and pretrained-model terms remain separate; review the upstream
terms for the exact assets you use.

The documentation organization follows the clear landing-page-plus-tutorial
pattern used by [OpenStereo](https://github.com/XiandaGuo/OpenStereo).
