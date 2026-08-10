# CWMDriveVLA

CWMDriveVLA is a source-contained framework for reproducing and developing
vision-language-action methods for autonomous driving. It gives different
datasets, model families, training loops, and benchmark protocols a small set of
explicit interfaces without rewriting the native model networks.

The framework currently integrates
[AutoVLA](https://github.com/ucla-mobility/AutoVLA),
[DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE),
[OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA), and
[UniDriveVLA](https://github.com/xiaomi-research/unidrivevla). Their required
model source is bundled inside the installable package; runtime code does not
import a repository-level `third_party` checkout.

## Highlights

- **One data contract.** Every Dataset returns the same six-section canonical
  sample: `meta`, `sensors`, `ego`, `navigation`, `features`, and `targets`.
- **Storage is separate from supervision.** Readers decode raw files or
  preprocessing artifacts; Tasks construct model-independent targets.
- **Native model behavior is preserved.** Each method keeps the necessary
  upstream model closure and translates canonical batches at a narrow Processor
  boundary.
- **One lifecycle.** A shared Trainer owns optimization, AMP, checkpointing,
  prediction export, and the train/predict loop. Method trainers implement only
  native construction, forward, loss, and decoding hooks.
- **Evaluation is not model-named.** Metrics are selected by
  `(dataset, task, protocol, version)`, so any compatible model can be evaluated
  with the same protocol.
- **Composable configuration.** Dataset, model, evaluation, and machine-local
  YAML files are deep-merged from left to right.

### Included coverage

| Physical data | Reader/artifact routes | Typical tasks |
|---|---|---|
| nuScenes | raw tables, AutoVLA JSON, UniAD/UniDrive info PKLs, OpenDriveVLA temporal/context/feature caches | planning, detection, tracking, map, motion, occupancy, depth, language |
| NAVSIM | official scene logs, AutoVLA JSON, feature-cache composition | planning, language |
| Bench2Drive | raw routes, DriveMoE windows, UniDriveVLA info/sidecars | planning, routing, action prediction, language |
| Waymo | official AutoVLA route, dependency-light AutoVLA JSON | planning, language |
| Multimodal conversations | JSON/JSONL, UniDriveVLA AR/VQA records | language and mixed training |

| Built-in method | Primary reproduced route | Package entry |
|---|---|---|
| AutoVLA | nuScenes, NAVSIM, and Waymo planning/VLA experiments | [`cwmdrivevla/models/autovla`](cwmdrivevla/models/autovla) |
| DriveMoE | Bench2Drive action/planning with expert routing | [`cwmdrivevla/models/drivemoe`](cwmdrivevla/models/drivemoe) |
| OpenDriveVLA | nuScenes planning with temporal/context PKLs and UniAD feature PTHs | [`cwmdrivevla/models/opendrivevla`](cwmdrivevla/models/opendrivevla) |
| UniDriveVLA | nuScenes and Bench2Drive unified perception/planning | [`cwmdrivevla/models/unidrivevla`](cwmdrivevla/models/unidrivevla) |

## Installation

Python 3.10 or newer is required. Start from the official dependency environment
for the model you intend to run, then install CWMDriveVLA into that environment:

```bash
git clone -b clean-release https://github.com/liyiersan/CWMDriveVLA.git
cd CWMDriveVLA

# Minimal framework installation.
pip install -e .

# Add Dataset and offline-evaluation dependencies when needed.
pip install -e ".[data,evaluation]"
```

CWMDriveVLA deliberately does not force PyTorch, Transformers, MMDetection,
CUDA extensions, CARLA/NAVSIM, and all four official model stacks into one
environment. Install the versions required by the selected method first. This
avoids making one model's pinned stack silently change another model's forward
behavior.

Machine-specific dataset, checkpoint, and pretrained-model paths belong in an
uncommitted YAML file, for example `local.yaml`:

```yaml
SOURCE:
  LOG_PATH: /data/navsim/logs/trainval
  SENSOR_ROOT: /data/navsim/sensor_blobs/trainval

MODEL:
  OFFICIAL_CONFIG_FILE: /models/autovla/config.yaml
  WORKING_DIRECTORY: /models/autovla
  CHECKPOINT: /models/autovla/AutoVLA_PDMS_89.ckpt
```

## Five-minute workflow

### 1. Inspect the Dataset before loading a model

Copy a shipped Dataset YAML, replace its paths, and inspect a few canonical
samples:

```bash
python tools/inspect_dataset.py \
  --config cfgs/datasets/navsim.yaml \
  --limit 2
```

Check ordered sample IDs, camera names/order, sensor paths, trajectory shape,
sampling interval, coordinate system, and optional cache availability before a
long run.

### 2. Train

```bash
python tools/train.py \
  --config cfgs/datasets/navsim.yaml \
  --config cfgs/models/autovla.yaml \
  --config local.yaml \
  --max-steps 100 \
  --output-dir output/autovla
```

The command writes a complete framework checkpoint to
`output/autovla/checkpoint.pt`. `MODEL.CHECKPOINT` initializes an official model
checkpoint; `--resume` restores a CWMDriveVLA training checkpoint:

```bash
python tools/train.py \
  --config cfgs/datasets/navsim.yaml \
  --config cfgs/models/autovla.yaml \
  --config local.yaml \
  --resume output/autovla/checkpoint.pt \
  --max-steps 200 \
  --output-dir output/autovla-resumed
```

### 3. Export predictions

```bash
python tools/inference.py \
  --config cfgs/datasets/navsim.yaml \
  --config cfgs/models/autovla.yaml \
  --config local.yaml \
  --checkpoint output/autovla/checkpoint.pt \
  --output-dir output/autovla-predictions
```

Inference produces `predictions.jsonl`. Prediction records contain sample IDs,
task predictions, coordinate metadata, and no ground truth.

### 4. Evaluate

```bash
python tools/eval.py \
  --config cfgs/evaluation/navsim_planning.yaml \
  --predictions output/autovla-predictions/predictions.jsonl \
  --output output/autovla-metrics.json
```

Available evaluation configurations are:

| Configuration | Protocols |
|---|---|
| [`cfgs/evaluation/navsim_planning.yaml`](cfgs/evaluation/navsim_planning.yaml) | NAVSIM planning PDMS v1 |
| [`cfgs/evaluation/bench2drive.yaml`](cfgs/evaluation/bench2drive.yaml) | DriveMoE action prediction, UniDriveVLA planning, official closed loop |
| [`cfgs/evaluation/nuscenes_planning.yaml`](cfgs/evaluation/nuscenes_planning.yaml) | UniAD and ST-P3 planning protocols |
| [`cfgs/evaluation/nuscenes_perception.yaml`](cfgs/evaluation/nuscenes_perception.yaml) | official detection, tracking, map, and motion protocols |

Closed-loop Bench2Drive and NAVSIM scoring still require the corresponding
simulator/devkit assets. Offline prediction export remains independent of metric
execution.

## Repository layout

```text
CWMDriveVLA/
├── cfgs/
│   ├── datasets/          # physical Dataset + Reader + Task composition
│   ├── models/            # framework YAML and preserved native model configs
│   └── evaluation/        # dataset/task/protocol/version selection
├── cwmdrivevla/
│   ├── datasets/
│   │   ├── <dataset>/
│   │   │   ├── dataset.py
│   │   │   └── readers/  # raw and preprocessing-artifact adapters
│   │   ├── tasks/        # semantic target builders
│   │   └── transforms/   # reusable canonical augmentation
│   ├── engine/           # shared Trainer, Processor contract, batch/optimizer helpers
│   ├── models/
│   │   ├── autovla/
│   │   ├── drivemoe/
│   │   ├── opendrivevla/
│   │   └── unidrivevla/
│   ├── evaluation/       # prediction records, protocols, metrics, registry
│   ├── vendor/           # one pinned shared MMDetection3D source
│   └── utils/config.py   # deterministic YAML loading and composition
├── tools/                # inspect, train, inference, and evaluation entry points
├── pyproject.toml
└── README.md
```

The `models/` root is intentionally small: one lazy Trainer registry plus one
package per method. Generic transforms do not live in model packages. Shared
training logic does not live in model definitions. Native model configuration
files live under `cfgs/models/` instead of being mixed with executable code.

## Architecture

```mermaid
flowchart LR
    A["Physical dataset or generated artifact"] --> B["Reader"]
    B --> C["Dataset"]
    C --> D["Task target builders"]
    D --> E["Canonical sample"]
    E --> F["Dataset transforms"]
    F --> G["Canonical batch"]
    G --> H["Model Processor"]
    H --> I["Native model"]
    I --> J["Method Trainer hooks"]
    J --> K["Prediction-only records"]
    K --> L["Dataset/task/protocol evaluator"]
```

The stable path is:

```text
Dataset -> Reader -> Task -> canonical sample -> Dataset transform
        -> canonical batch -> Model Processor -> native model
        -> canonical prediction -> protocol evaluator
```

### Ownership boundaries

| Component | Owns | Must not own |
|---|---|---|
| Dataset | split selection, Reader/Task composition, canonical sample | model tokenizer, prompts, official model containers |
| Reader | one raw/cache storage format, lazy field loading, storage-key normalization | image normalization, model padding, metric computation |
| Task | semantic supervision and its required fields | storage parsing, model-specific action encoding |
| Dataset transform | reusable canonical augmentation before collation | tokenization or checkpoint behavior |
| Processor | native camera order, resize/normalize/pad, prompt/chat template, tokenization, native tensor/container packaging | generic data augmentation, optimizer lifecycle |
| Native model | upstream network and method-specific forward computation | framework data/evaluation policy |
| Method Trainer | construction, native forward/loss/decode hooks, official optimizer overrides | raw dataset parsing, benchmark selection |
| Evaluator | one exact dataset/task/protocol/version metric | model forward or training targets |

This boundary is why the same Reader can serve several models and why a new
model normally does not require a new Dataset.

## Configuration composition

`tools/train.py` and `tools/inference.py` accept `--config` more than once.
Mappings are deep-merged in argument order; later scalar/list values replace
earlier values:

```text
dataset YAML -> model YAML -> experiment YAML -> machine-local YAML
```

The important top-level sections are:

| Section | Purpose |
|---|---|
| `DATASET`, `ROOT`, `SPLIT`, `SOURCE` | physical dataset and exact Reader artifact |
| `INPUTS` | semantic inputs requested lazily from the Reader |
| `TASKS` | target builders enabled for training |
| `TRANSFORMS.TRAIN/EVAL` | canonical Dataset augmentation |
| `DATALOADER` | batch size, workers, shuffle, pin/drop settings |
| `MODEL` | method name, official config/checkpoint, model-native options |
| `TRAINER` | AMP, device movement, accumulation, clipping |
| `OPTIMIZATION` | generic optimizer fallback or explicit overrides |
| `DATA`, `EVALUATION` | ground-truth assets and benchmark protocols |

Start from the shipped examples:

- Datasets: [`cfgs/datasets`](cfgs/datasets)
- Models: [`cfgs/models`](cfgs/models)
- Evaluation: [`cfgs/evaluation`](cfgs/evaluation)

Do not commit absolute machine paths, access tokens, datasets, or checkpoints.

## Canonical sample contract

Every physical Dataset returns exactly these top-level sections:

```python
sample = {
    "meta": {
        "dataset": str,
        "split": str,
        "scene_id": str | None,
        "sample_id": str,
        "timestamp": int | float | None,
        "source": str,
        "scenario_id": str | None,
        "coordinate_system": str | None,
    },
    "sensors": {
        "images": object | None,
        "camera_names": object | None,
        "camera_id": object | None,
        "lidar": object | None,
        "projection": object | None,
        "calibration": object | None,
        "image_size": object | None,
    },
    "ego": {"status": object | None, "pose": object | None, "history": object | None},
    "navigation": {"command": object | None, "route": object | None, "target_point": object | None},
    "features": {"uniad": object | None, "navsim": object | None},
    "targets": {},
}
```

All six section keys are stable. Unrequested/unavailable inputs remain `None`.
`targets` contains only explicitly enabled Tasks; the framework does not invent
zero supervision for a missing annotation.

Common Task names are `planning`, `detection`, `tracking`, `map`, `motion`,
`occupancy`, `depth`, `ego_state`, `language`, `camera_routing`, and
`scenario_routing`.

## Reproduce a built-in method

Use the same sequence for every upstream method:

1. Select the physical Dataset and split used by the official experiment.
2. Select the `SOURCE.TYPE` that reads the same raw/generated artifact.
3. Enable only inputs and Tasks present in that artifact.
4. Use the method YAML and its official config/checkpoint.
5. Keep Dataset transforms empty for a source-faithful reproduction unless the
   official experiment specifies a canonical augmentation.
6. Compare sample IDs, camera order, coordinate/trajectory conventions, native
   Processor tensors, checkpoint loading, raw predictions, then metrics.

### AutoVLA

Use [`cfgs/models/autovla.yaml`](cfgs/models/autovla.yaml). Set:

- `MODEL.OFFICIAL_CONFIG_FILE` to the official YAML;
- `MODEL.WORKING_DIRECTORY` when official paths are relative;
- `MODEL.CHECKPOINT` to the released Lightning checkpoint;
- the official codebook path in the official config for SFT action targets.

The Processor owns four-frame/three-camera ordering, Qwen-VL chat formatting,
tokenization, and codebook action conversion. The Dataset must provide images,
ego state/history, navigation command, and the selected planning/language Tasks.

### DriveMoE

Use [`cfgs/models/drivemoe.yaml`](cfgs/models/drivemoe.yaml) with
[`cfgs/datasets/bench2drive.yaml`](cfgs/datasets/bench2drive.yaml). Set the
official Hydra config, statistics JSON, pretrained/checkpoint paths, and optional
working directory. Routing supervision remains a Dataset Task; native camera
packing, tokenizer/VLM processing, experts, losses, and official optimizer
schedule remain method-owned.

### OpenDriveVLA

Use [`cfgs/datasets/opendrivevla.yaml`](cfgs/datasets/opendrivevla.yaml) and
[`cfgs/models/opendrivevla.yaml`](cfgs/models/opendrivevla.yaml). Official
nuScenes reproduction uses generated artifacts in addition to raw nuScenes:

| Artifact | Role |
|---|---|
| `nuscenes_infos_temporal_{train,val}.pkl` | temporal sample records and annotations |
| `cached_nuscenes_info.pkl` | token-keyed prompt/context cache |
| `uniad_results_for_vlm/<split>/<sample_id>.pth` | per-sample UniAD track/map model input |
| `gt_traj.pkl`, `gt_traj_mask.pkl`, `vad_gt_seg*.pkl` | evaluation-only ground truth |

These files are upstream preprocessing outputs, not files shipped by nuScenes.
The first three participate in Reader/model input. Evaluation-only PKLs belong
in evaluation configuration and are never loaded as model targets merely because
an upstream repository stores them beside Dataset code.

### UniDriveVLA

Use [`cfgs/models/unidrivevla.yaml`](cfgs/models/unidrivevla.yaml) and set
`MODEL.FLAVOR` to `nuscenes` or `bench2drive`. Configure the official model YAML,
checkpoint, working directory, and values required by the native config through
`MODEL.CONFIG_ENV` (for example VLM, VAE, data-info, and GPU paths). Preserve the
official info PKLs, map/depth sidecars, anchors, and coordinate conventions.

The nuScenes and Bench2Drive implementations share the framework lifecycle but
retain their native model closures because their official detector/planning
stacks and configuration graphs differ.

## Add a new model

The OpenStereo-inspired extension boundary is deliberately small. If existing
canonical inputs/targets are sufficient, add one method package and one registry
entry—do not create a model-named Dataset.

### 1. Create the package

```text
cwmdrivevla/models/myvla/
├── __init__.py
├── myvla.py       # native torch.nn.Module and required model-only helpers
├── processor.py   # only when canonical -> native conversion is needed
└── trainer.py     # framework lifecycle hooks
```

Copy only the upstream model closure required by train/inference. Do not copy
upstream dataset loaders, CLI applications, evaluation scripts, experiment
launchers, or duplicated framework libraries into the model package.

### 2. Define the native model

```python
# cwmdrivevla/models/myvla/myvla.py
import torch


class MyVLA(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.network = build_native_network(config)  # your model-only constructor

    def forward(self, **native_batch):
        return self.network(**native_batch)
```

The model file owns the network. It does not implement framework `train_step`,
Dataset parsing, YAML composition, or metric selection.

### 3. Add a Processor only when necessary

```python
# cwmdrivevla/models/myvla/processor.py
from cwmdrivevla.engine import BaseProcessor, unbatch_canonical


class MyVLAProcessor(BaseProcessor):
    def prepare(self, canonical_batch, *, training: bool):
        samples = unbatch_canonical(canonical_batch)
        return {
            "images": [sample["sensors"]["images"] for sample in samples],
            "navigation": [sample["navigation"] for sample in samples],
            "planning_targets": (
                [sample["targets"]["planning"] for sample in samples]
                if training else None
            ),
        }
```

The Processor is the correct place for native resize/normalize/pad, camera
ordering, prompt construction, tokenization, action encoding, and native
container packaging. Reusable random augmentation remains under
`cwmdrivevla/datasets/transforms/`.

### 4. Implement the method Trainer

```python
# cwmdrivevla/models/myvla/trainer.py
from cwmdrivevla.engine import LossResult, Trainer

from .myvla import MyVLA
from .processor import MyVLAProcessor


class MyVLATrainer(Trainer):
    def build_model(self):
        return MyVLA(self.model_config)

    def build_processor(self):
        return MyVLAProcessor(self.model_config)

    def compute_loss(self, native_output, native_batch, canonical_batch):
        loss = native_output["loss"]
        return LossResult(loss, {"loss": loss.detach()})

    def decode_predictions(self, native_output, native_batch, canonical_batch):
        trajectories = native_output["trajectory"]
        return [
            {
                "planning": {
                    "trajectory": trajectory,
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": 0.5,
                }
            }
            for trajectory in trajectories
        ]
```

Override `forward_native`, `configure_optimizers`, or `configure_schedulers` only
when the native method requires behavior beyond the shared defaults. Planning
predictions must declare `trajectory`, `representation`, `coordinate_system`,
and `interval_seconds`; prediction payloads must never contain ground truth.

### 5. Register and configure it

Add one lazy import string to
[`cwmdrivevla/models/__init__.py`](cwmdrivevla/models/__init__.py):

```python
TRAINER_SPECS = {
    # existing methods ...
    "myvla": "cwmdrivevla.models.myvla.trainer:MyVLATrainer",
}
```

Then add `cfgs/models/myvla.yaml`:

```yaml
MODEL:
  NAME: MyVLA
  PRETRAINED_PATH: /path/to/native/checkpoint
  INTERVAL_SECONDS: 0.5

TRAINER:
  AMP: true
  AMP_DTYPE: bfloat16
  MODEL_DTYPE: bfloat16

OPTIMIZATION:
  NAME: AdamW
  LR: 0.0001
  WEIGHT_DECAY: 0.01
```

Run the same four commands shown in the quick start. A new top-level CLI is not
required.

## Extend data or evaluation

### Add a Reader for a new storage artifact

A Reader translates one concrete raw/cache format into semantic fields:

```python
class MyArtifactReader:
    source_type = "my_artifact"

    def __init__(self, config):
        self.sample_ids = load_ordered_ids(config)

    def __len__(self):
        return len(self.sample_ids)

    def get(self, index, required_fields):
        record = load_record(self.sample_ids[index])
        return {
            "sample_id": self.sample_ids[index],
            "source": self.source_type,
            "images": record["images"] if "images" in required_fields else None,
            "planning_annotation": (
                record["planning"] if "planning_annotation" in required_fields else None
            ),
        }
```

Place it under the physical Dataset's `readers/` package and add one explicit
`SOURCE.TYPE` branch to that package's `factory.py`. Expensive feature sidecars
should load only when their semantic field appears in `required_fields`.

### Add a Task

```python
class MyTask:
    required_fields = frozenset({"my_annotation"})

    @staticmethod
    def build(fields, config):
        if fields.get("my_annotation") is None:
            raise ValueError("my_annotation is required")
        return normalize_target(fields["my_annotation"], config)
```

Add the class to `cwmdrivevla/datasets/tasks/` and to the explicit `TASKS`
mapping in
[`cwmdrivevla/datasets/tasks/__init__.py`](cwmdrivevla/datasets/tasks/__init__.py).
Do not silently synthesize a target when the selected Reader artifact does not
contain its annotation.

### Add a physical Dataset

Subclass `DatasetTemplate`, implement `dataset_name` and `build_reader`, add split
handling plus a `readers/` package, and register the class in the `DATASETS`
mapping in [`cwmdrivevla/datasets/__init__.py`](cwmdrivevla/datasets/__init__.py).
All Dataset implementations must return the canonical six-section sample.

### Add an evaluation protocol

Implement one `ProtocolEvaluator` for an exact
`EvaluationKey(dataset, task, protocol, version)`, expose a
`register_evaluators(registry)` function from the dataset's evaluation package,
and call it explicitly from
[`cwmdrivevla/evaluation/__init__.py`](cwmdrivevla/evaluation/__init__.py).

```python
from cwmdrivevla.evaluation import EvaluationKey, ProtocolEvaluator


class MyPlanningEvaluator(ProtocolEvaluator):
    def evaluate(self, records):
        return {"ade": compute_ade(records, self.ground_truth)}


def register_evaluators(registry):
    registry.register(
        EvaluationKey("mydataset", "planning", "official", "1"),
        MyPlanningEvaluator,
    )
```

Metric functions consume prediction-only records plus ground truth supplied by a
Dataset or asset provider. They do not run a model and are never selected by
model name.

## Validation boundaries and troubleshooting

The framework has been checked at three distinct boundaries:

- AutoVLA, DriveMoE, and OpenDriveVLA have official-checkpoint forward
  comparisons between isolated official and bundled implementations.
- UniDriveVLA has source/integration comparisons for both nuScenes and
  Bench2Drive using identical initialized states because a released driving
  checkpoint and all generated native assets were not available in the
  validation environment.
- Synthetic inputs validate deterministic code-path equivalence; they are not
  benchmark scores and do not replace real-data evaluation.

When an official result differs, compare in this order:

1. upstream source revision and dependency versions;
2. physical split, ordered sample IDs, timestamps, and camera order;
3. Reader fields and preprocessing-cache identity;
4. Task trajectory interval, axes, mask, and absolute/offset representation;
5. Dataset transforms and Processor-native tensors;
6. checkpoint load report and train/eval mode;
7. generated raw predictions;
8. evaluator ground truth, protocol name, and version.

Common mistakes include treating generated PKL/PTH files as raw-dataset files,
moving tokenization into a Reader, enabling Tasks absent from an artifact,
comparing only tensor shapes, or assuming one generic metric applies to every
dataset.

## Licenses and acknowledgements

CWMDriveVLA contains model source derived from the four upstream research
projects listed at the top of this README and a pinned MMDetection3D source. Keep
the bundled notices when redistributing:

- [`cwmdrivevla/models/autovla/LICENSE`](cwmdrivevla/models/autovla/LICENSE)
- [`cwmdrivevla/models/drivemoe/NOTICE`](cwmdrivevla/models/drivemoe/NOTICE)
- [`cwmdrivevla/models/opendrivevla/LICENSE`](cwmdrivevla/models/opendrivevla/LICENSE)
- [`cwmdrivevla/models/unidrivevla/LICENSE.txt`](cwmdrivevla/models/unidrivevla/LICENSE.txt)
- [`cwmdrivevla/vendor/mmdetection3d_1_0_0rc6/LICENSE`](cwmdrivevla/vendor/mmdetection3d_1_0_0rc6/LICENSE)

Review the upstream license and checkpoint terms for the exact method and assets
you distribute or use. Dataset licenses and simulator terms remain separate from
this source release.
