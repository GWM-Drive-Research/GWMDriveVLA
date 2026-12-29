# Dependency profiles

GWMDriveVLA uses one Python package and shared train/eval commands. Each model
profile specifies its compatible PyTorch, CUDA, Transformers and native extensions.
Create the environment for the model you want to run.

| Profile | Use |
|---|---|
| [autovla.yaml](autovla.yaml) | AutoVLA and the Qwen2.5-VL runtime |
| [drivebase.txt](drivebase.txt) | DriveBase / DriveBase+ native planner and InternVL |
| [wamflow.txt](wamflow.txt) | Bundled WAM-Flow runtime |
| [qwendrive.txt](qwendrive.txt) | Bundled Qwen-Drive planning runtime |
| [alpamayo2edge.txt](alpamayo2edge.txt) | External official Alpamayo 2 Edge SDK; isolated Python 3.12 |
| [opendrivevla.yaml](opendrivevla.yaml) | OpenDriveVLA native dependencies |
| [unidrivevla.yaml](unidrivevla.yaml) | UniDriveVLA native dependencies |

```bash
conda env create -f environments/opendrivevla.yaml
conda activate gwmdrivevla-opendrivevla
python -m pip install -e . --no-deps
```

Files ending in `.yaml` are Conda environment recipes. Files ending in `.txt`
are pip requirements for a separate, already selected environment. For example:

```bash
conda create -n gwmdrivevla-drivebase python=3.10 pip
conda activate gwmdrivevla-drivebase
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r environments/drivebase.txt
python -m pip install -e .
```

DriveBase additionally needs a matching `flash-attn` build for online InternVL,
and NAVSIM v1.1 / nuPlan for scene-log preparation/prediction, GRPO and PDMS.
Qwen-Drive uses Python 3.12 and its
own Torch/CUDA stack: install the profile's Torch build first, then install
`qwendrive.txt` with `--no-build-isolation` for its compiled extensions.
WAM-Flow uses `wamflow.txt`, not the Qwen or DriveBase profile. Do not install
all profiles into one environment.

## AutoVLA

```bash
conda env create -f environments/autovla.yaml
conda activate gwmdrivevla-autovla
python -m pip install -e . --no-deps
```

The profile retains the original nuPlan NumPy pin. For NAVSIM PDMS and
GRPO, install the NAVSIM devkit from the matching
[AutoVLA checkout](https://github.com/ucla-mobility/AutoVLA#3-navsim-setup)
and set its map and data paths as described upstream.

## NAVSIM readers and scoring

The shared `scene_log` reader imports the external `navsim` package even when
scoring is disabled. A `feature_cache` reader with `BASE.TYPE: scene_log` has the
same requirement. Install compatible NAVSIM and nuPlan checkouts where required,
using the model's upstream installation
instructions, including `python -m pip install -e /path/to/nuplan-devkit` and
`python -m pip install -e /path/to/navsim`. Keep these packages in the selected
model environment. DriveBase/DriveBase+ require NAVSIM v1.1; retain the model's
matching version instead of replacing it with NAVSIM v2 scoring.

WAM-Flow also imports `nuplan` from its native agent during prediction; follow its
[pinned upstream installation instructions](https://github.com/fudan-generative-vision/WAM-Flow/blob/747dad929a419e11c7fb2fcbd57fec90e9e31a55/README.md)
for those external packages, using the bundled model source in this framework.
`wamflow.txt` alone is insufficient for the default scene-log recipe.
`--predict-only` skips metrics, not reader/model imports. Maps and the matching
metric cache are additionally needed for PDMS/GRPO. Qwen's JSONL reader has a
[different data contract](../docs/2.prepare_dataset.md#qwen-drive-navsim-jsonl).

## Other runtimes

Other integrations use the upstream runtime named in the [model zoo](../docs/1.model_zoo.md).
Qwen-Drive source is bundled; install its pinned third-party dependencies.
MindDrive needs its custom MMCV build. AlpaSim's [probe setup](../docs/5.evaluation.md#alpasim)
uses Python 3.11/3.12 and the pinned sample/gRPC dependencies; closed-loop AlpaSim
and CARLA additionally require their simulator dependencies.
