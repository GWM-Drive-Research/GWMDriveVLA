<div align="center">
<!-- PROJECT TITLE -->
<h1 align="center">GWM-Drive-VLA: A Unified Framework for Driving VLA Models</h1>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg" alt="Python 3.10+"></a>
</div>

GWM-Drive-VLA is a flexible, extensible, and source-contained framework for
reproducing, training, and evaluating vision-language-action (VLA) models for
autonomous driving. It gives different methods one dataset contract, one
train/evaluation lifecycle, and explicit benchmark protocols without rewriting
their native model networks.

## What's New

- **[October 7, 2026, research snapshot]**: [Results and conclusions](docs/results/RESEARCH_RESULTS_SUMMARY.md),
  [complete factor ablations](docs/results/FACTOR_ABLATION_20261007.md), and the
  [paper framework](docs/research/PAPER_FRAMEWORK.md) are available with source hashes
  and numeric evidence. This is a documentation update, not a runtime code migration
  or a claim that a new method consistently beats the baseline. September entries
  and candidate gates below describe their historical code snapshot; current experiment
  evidence is versioned separately in the results overview.
- **[September 2026, v2 candidate]**: Existing ReCogDrive/MindDrive adapters and
  reproducible-experiment tools are migrated onto v2. ReCogDrive has a real-weight
  two-sample inference and short IL/resume gate; MindDrive remains an unverified
  CUDA inference candidate. Neither is a complete paper reproduction.
- **[August 2026]**: The `release_v1` codebase integrates AutoVLA, DriveMoE,
  OpenDriveVLA, and UniDriveVLA in a unified framework, with model-grouped
  experiment configurations and protocol-aware evaluation.

## Overall

GWM-Drive-VLA follows the OpenStereo design: datasets and the full execution
lifecycle are shared. A normal integration adds one same-name `Model`, one
complete experiment YAML, and only an optional `Processor` when native input
conversion is needed. A method-specific `Trainer` is rare and is limited to
optimizer/scheduler policy hooks. Readers decode physical storage, Tasks
construct supervision, dataset transforms operate on canonical samples, and
the Model owns native forward, loss, and prediction payload semantics. See the
[architecture guide](docs/6.architecture.md) for the complete data flow and
component boundaries.

Required model source and native model configurations are kept inside each
model package. Runtime code does not depend on a repository-level
`third_party` checkout.

## Highlighted Features

- **Multiple VLA integrations**: AutoVLA, DriveMoE, OpenDriveVLA, and
  UniDriveVLA are exposed through one framework while retaining their native
  model implementations.
- **One data contract**: Every dataset returns the canonical `meta`, `sensors`,
  `ego`, `navigation`, `features`, and `targets` fields.
- **Multiple dataset routes**: Included Readers cover raw nuScenes, NAVSIM,
  Bench2Drive, Waymo, generated feature caches, and multimodal conversation
  exports.
- **Unified training and evaluation**: The shared `BaseTrainer` owns construction,
  distributed/device lifecycle, AMP, optimization, gradient accumulation and
  clipping, checkpointing,
  train/predict loops, and sample-ID-to-prediction-record binding.
- **Protocol-aware evaluation**: Metrics are selected by
  `(dataset, task, protocol, version)` rather than by model name.
- **One public experiment file**: A YAML under `cfgs/<model>/` describes the
  complete dataset-reader-task-model-BaseTrainer route. Machine-specific paths
  can be supplied separately through an untracked local override.

## Supported Integrations

| Method | Maintained scope | Public experiments |
|---|---|---|
| [AutoVLA](https://github.com/ucla-mobility/AutoVLA) | NAVSIM/nuPlan SFT, NAVSIM GRPO, and nuScenes SFT open-loop | [`cfgs/autovla`](cfgs/autovla) |
| [DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE) | Bench2Drive stage-1/stage-2 training and open-loop action/router inference | [`cfgs/drivemoe`](cfgs/drivemoe) |
| [OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA) | nuScenes inference; NAVSIM feature-cache compatibility (not an upstream metric-parity claim) | [`cfgs/opendrivevla`](cfgs/opendrivevla) |
| [UniDriveVLA](https://github.com/xiaomi-research/unidrivevla) | released Stage-3 nuScenes open-loop; Bench2Drive only at the paper's official CARLA closed-loop boundary | [`cfgs/unidrivevla`](cfgs/unidrivevla) |

The OpenDriveVLA 100-sample gate is migration/parity evidence, not proof of a
full-validation official metric on a route that upstream does not expose in
the same form. The model zoo states every route's exact claim boundary.

### Candidate Integrations

These additions follow the same Model/Processor/BaseTrainer template but have
not completed upstream numerical or full-benchmark parity gates. Small real-weight
engineering checks must not be reported as reproduced paper results.

| Method | Implemented boundary | Remaining validation |
|---|---|---|
| [ReCogDrive](docs/recogdrive_integration.md) | 2B NAVSIM online/cached inference and frozen-VLM planner IL; online GPU smoke and short IL/resume verified | upstream output/PDMS parity and representative training; GRPO not exposed |
| [MindDrive](docs/minddrive_integration.md) | 0.5B native inference, temporal reset, canonical trajectory/path export | dedicated CUDA build, official-weight parity, IL/PPO supervision, CARLA policy/controller |
| [RSVLA FF](docs/rsvla_integration.md) | PD/Thoru FF query-head training, prediction, and native action-decoded open-loop scoring; bounded random-native GPU/CLI acceptance recorded | released weights/private data, full-size FA2/distributed orchestration, full-scale training evidence |

New model code lives under `cwmdrivevla/models/<name>/` with its source license
and pinned upstream revision. Do not install MindDrive's custom MMCV into an
existing model environment. Start with the small prediction checks in each
integration guide; keep data, checkpoints and training on the GPU server.

See the [model zoo](docs/1.model_zoo.md) and
[dataset guide](docs/2.prepare_dataset.md) for the exact support boundaries,
required assets, and environment notes.

## Getting Started

Use the official dependency environment for the method you want to run. The
framework itself requires Python 3.10 or newer and can be installed with:

```bash
git clone https://github.com/GWM-Drive-Research/GWM-Drive-VLA.git
cd GWM-Drive-VLA
pip install -e .
pip install -e ".[data,evaluation]"  # optional dataset/evaluation dependencies
```

Copy the machine-specific path fields you need into an untracked `local.yaml`,
then inspect the same experiment that you plan to train or evaluate:

```bash
python scripts/inspect_dataset.py \
  --config cfgs/autovla/navsim_sft_train.yaml \
  --config local.yaml \
  --limit 2

python tools/train.py \
  --config cfgs/autovla/navsim_sft_train.yaml \
  --config local.yaml \
  --output-dir output/autovla_sft
```

Run prediction and one explicit evaluation protocol in a single command:

```bash
python tools/eval.py \
  --config cfgs/drivemoe/bench2drive_open_loop_eval.yaml \
  --config local.yaml \
  --eval-config cfgs/evaluation/bench2drive/action_drivemoe_v1.yaml \
  --output-dir output/drivemoe_open_loop
```

Official Bench2Drive closed-loop evaluation for DriveMoE and UniDriveVLA uses
the same `tools/eval.py` entry through cluster helpers that own one CARLA 0.9.15
server per GPU and score automatically. See the
[Bench2Drive closed-loop guide](docs/BENCH2DRIVE_CLOSED_LOOP.md).

`tools/eval.py` always writes reusable canonical records before scoring. Use
`--predict-only` when no metric is wanted, or `--predictions` with one or more
`--eval-config` arguments to rescore an existing record file. `--checkpoint`
on evaluation and `--resume` on training load framework resume envelopes; official
pretrained weights are configured under `MODEL` and loaded during Model
construction. They are not interchangeable checkpoint formats.

Please see the [getting-started guide](docs/0.get_started.md) for path
overrides, environment boundaries, checkpoint usage, and the complete
workflow. Additional tutorials include:

- [Prepare datasets](docs/2.prepare_dataset.md)
- [Detailed configuration](docs/3.detailed_config.md)
- [Create a model integration](docs/4.how_to_create_your_model.md)
- [Evaluation](docs/5.evaluation.md)
- [Architecture](docs/6.architecture.md)
- [Advanced usage](docs/7.advanced_usages.md)
- [CPU CI checks and required framework contracts](docs/CPU_CI.md)
- [CVPR 2027 research roadmap and experiment gates](docs/CVPR2027_RESEARCH_PLAN.md)
- [Two-week execution plan and team responsibilities](docs/CVPR2027_EXECUTION_PLAN.md)
- [Lead research question: stale visual versus joint context](docs/research/2026-09-14-pinhan-question-card.md)

## Repository Layout

```text
GWM-Drive-VLA/
|-- cfgs/
|   |-- autovla/           # complete public experiments, grouped by model
|   |-- drivemoe/
|   |-- opendrivevla/
|   |-- unidrivevla/
|   `-- evaluation/        # one dataset/task/protocol per YAML
|-- cwmdrivevla/
|   |-- datasets/          # datasets, Readers, Tasks, and transforms
|   |-- engine/            # shared BaseTrainer and Processor contracts
|   |-- evaluation/        # evaluator registry and protocol metrics
|   |-- models/            # same-name Model entries and private native source
|   |-- utils/             # framework utilities
|   `-- vendor/            # pinned shared dependencies
|-- docs/                  # user and developer guides
|-- scripts/               # maintainer inspection, parity, and cluster helpers
|-- tools/                 # exactly two public CLIs: train.py and eval.py
`-- pyproject.toml
```

## Model Zoo

Supported experiment routes, required checkpoints, dependency boundaries, and
reproduction checklists are documented in the
[model zoo](docs/1.model_zoo.md). The current development-server locations are
recorded separately in the
[experiment path inventory](docs/EXPERIMENT_PATHS_AND_ASSETS.md). Dataset, simulator, checkpoint, and
pretrained-model assets are not redistributed unless their upstream terms
explicitly permit it.

## Contributors

- [Pinhan Fu (傅品翰)](https://scholar.google.com/citations?user=jsK0hcEAAAAJ&hl=zh-CN&oi=ao), [fupinhan168@163.com](mailto:fupinhan168@163.com)
- Ruijie Luo (罗睿杰), [2051109212@qq.com](mailto:2051109212@qq.com)
- [Qian Zhou (周潜)](https://liyiersan.github.io/), [zhouqian@whu.edu.cn](mailto:zhouqian@whu.edu.cn)
- [Xianda Guo (国显达)](https://xiandaguo.net/), [xianda_guo@163.com](mailto:xianda_guo@163.com)

## Acknowledgement

[OpenStereo](https://github.com/XiandaGuo/OpenStereo) &nbsp;
[AutoVLA](https://github.com/ucla-mobility/AutoVLA) &nbsp;
[OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA) &nbsp;
[UniDriveVLA](https://github.com/xiaomi-research/unidrivevla) &nbsp;
[DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE)

The documentation and public experiment layout follow OpenStereo's concise
landing-page and model-config organization. We thank all upstream authors and
contributors whose work makes this unified framework possible.

## License

The original GWM-Drive-VLA framework code and documentation are licensed under
the [Apache License 2.0](LICENSE).

This license does not apply to bundled third-party model implementations,
datasets, checkpoints, pretrained models, simulators, or dependencies. Those
components remain subject to their respective upstream licenses and terms.
Each bundled model integration retains its included license or notice under
`cwmdrivevla/models/<model>/`. Keep all applicable licenses and notices when
redistributing this repository.
