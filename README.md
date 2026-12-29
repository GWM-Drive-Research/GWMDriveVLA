<div align="center">

# GWMDriveVLA
### A unified framework for driving vision-language-action models

[Paper (arXiv)](https://arxiv.org/abs/2611.40897) · [BibTeX](#citation)

[Getting started](docs/0.get_started.md) · [Model zoo](docs/1.model_zoo.md) · [Data](docs/2.prepare_dataset.md) · [Evaluation](docs/5.evaluation.md)

</div>

GWMDriveVLA brings driving models into shared data, training and evaluation
interfaces while retaining each model's native preprocessing, losses and decoding.

The framework includes nine model integrations for training, trajectory prediction
and driving evaluation. See the [model zoo](docs/1.model_zoo.md) for supported routes.

## Highlights

- Common dataset readers for nuScenes, NAVSIM, Bench2Drive and multimodal records.
- Unified `tools/train.py` and `tools/eval.py` entry points with distributed execution.
- Model-specific recipes under `cfgs/` and lazy loading of optional dependencies.
- Explicit open-loop protocols and optional CARLA/AlpaSim closed-loop integrations.

## Getting Started

See [installation and first run](docs/0.get_started.md). Prepare the selected
model's runtime and assets, then install the shared framework:

```bash
python -m pip install -e .
python tools/train.py --help
python tools/eval.py --help
```

For an OpenDriveVLA experiment, copy the split-specific examples in
`examples/local/`, set your paths, and run:

```bash
python tools/train.py --config cfgs/opendrivevla/nuscenes_train.yaml \
  --config local.train.yaml --output-dir output/train
python tools/eval.py --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config local.val.yaml --checkpoint output/train/checkpoint.pt \
  --eval-config local.metrics.yaml --output-dir output/val
```

The [getting-started guide](docs/0.get_started.md) explains how to create all three
local YAML files. Native dependency versions differ between model families;
install the [profile](environments/README.md) for the model you use.

## Model Zoo

Supported experiment routes, required checkpoints, dependencies and reproduction
steps are documented in the [model zoo](docs/1.model_zoo.md).

| Model | Included route | Configuration |
|---|---|---|
| [OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA) | nuScenes training/prediction; NAVSIM feature-cache x/y prediction only | [`opendrivevla`](cfgs/opendrivevla) |
| [UniDriveVLA](https://github.com/xiaomi-research/unidrivevla) | nuScenes perception/planning; Bench2Drive training/closed loop | [`unidrivevla`](cfgs/unidrivevla) |
| DriveBase | 2B / 8B augmented IL and clean GRPO | [Recipes](cfgs/drivebase) |
| DriveBase+ | Unmerged rank-16 adaptation and native GRPO | [Recipes](cfgs/drivebaseplus) |
| [ReCogDrive](https://github.com/xiaomi-research/recogdrive) | 2B NAVSIM online/cache prediction; frozen-VLM planner IL | [`recogdrive`](cfgs/recogdrive) |
| [MindDrive](https://github.com/xiaomi-mlab/MindDrive) | 0.5B Bench2Drive offline inference adapter | [`minddrive`](cfgs/minddrive) |
| [Qwen-Drive](https://github.com/QwenLM/Qwen-Drive-1.0) | Bundled native SFT/RL checkpoint inference | [`qwendrive`](cfgs/qwendrive) |
| [WAM-Flow](https://github.com/fudan-generative-vision/WAM-Flow) | Bundled native NAVSIM inference | [`wamflow`](cfgs/wamflow) |
| [TransFuser / AlpaSim](https://github.com/NVlabs/alpasim) | SimScale Latent TransFuser inference and AlpaSim bridge | [model source](gwmdrivevla/models/transfuser) |
| [Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge) | Official PhysicalAI-AV trajectory SFT and inference; AlpaSim MTGS adapter | [`alpamayo2edge`](cfgs/alpamayo2edge) |

## Benchmark Results

Rankings cover models with integrations in this repository. Each table uses
one evaluation protocol and identifies the score used to rank the runs.

### NAVSIM · Planning and robustness

**DriveBase+ reaches 91.27 clean PDMS and 90.78 mean PDMS across five
corruptions.** The evaluation covers 12,146 navtest tokens from 136 logs
using NAVSIM v1.1 and one 4-second trajectory per input. The ranking uses
mean PDMS under blur, dimming, motion blur, JPEG compression and Gaussian noise.

| Rank | Method | Five-corruption PDMS ↑ | Clean PDMS ↑ | Seen drop ↓ | Unseen drop ↓ |
|---:|---|---:|---:|---:|---:|
| 1 | DriveBase+ | **90.78** | **91.27** | **0.31** | **0.60** |
| 2 | DriveBase-8B | 90.62 | 91.24 | 0.52 | 0.68 |
| 3 | DriveBase (2B) | 90.07 | 91.05 | 0.84 | 1.07 |
| 4 | ReCogDrive-2B RL | 88.76 | 90.71 | 1.94 | 1.95 |
| 5 | Qwen-Drive RL | 88.62 | 90.50 | 1.44 | 2.18 |
| 6 | WAM-Flow | 88.49 | 90.35 | 2.25 | 1.60 |

[GWMDriveVLA Table 2](https://arxiv.org/html/2611.40897v1#S4.T2)

### nuScenes · Open-loop planning

**OpenDriveVLA-0.5B reaches 0.34 m mean L2.** The ST-P3 evaluation covers
6,019 validation examples and averages L2 at 1, 2 and 3 seconds.

| Rank | Method | 1 s L2 ↓ | 2 s L2 ↓ | 3 s L2 ↓ | Mean L2 ↓ | Paper mean L2 ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | OpenDriveVLA-0.5B, framework fine-tune | **0.15 m** | **0.31 m** | **0.55 m** | **0.34 m** | 0.35 m |
| 2 | UniDriveVLA, framework | 0.27 m | 0.51 m | 0.82 m | 0.53 m | 0.54 m |

[GWMDriveVLA Table 9](https://arxiv.org/html/2611.40897v1#A5.T9)

### Bench2Drive · Closed-loop driving

**UniDriveVLA leads with a Driving Score of 76.99.** Both runs cover 220
routes in CARLA 0.9.15.

| Rank | Method | Driving Score ↑ | Success rate ↑ | Evaluated checkpoint |
|---:|---|---:|---:|---|
| 1 | UniDriveVLA | **76.99** | 49.55% | Released weights |
| 2 | MindDrive | 74.97 | 49.55% | Imitation learning, GWMDriveVLA paper |

[GWMDriveVLA Table 9](https://arxiv.org/html/2611.40897v1#A5.T9),
[Available routes](docs/1.model_zoo.md)

### AlpaSim · nuPlan/MTGS closed loop

**Alpamayo 2 Edge leads with a mean scene score of 84.45/100.** All three runs use
the same 1,470-scene evaluation subset from the 1,485-scene nuPlan/MTGS
roster. Each run uses its model's history and inference cadence. DriveMoE H10
was evaluated with the earlier v2 integration.

| Rank | Method | Mean scene score ↑ | Driving passes ↑ |
|---:|---|---:|---:|
| 1 | Alpamayo 2 Edge | **84.45 / 100** | **84.49% (1,242/1,470)** |
| 2 | UniDriveVLA Stage 3 | 63.84 / 100 | 64.97% (955/1,470) |
| 3 | DriveMoE H10 | 48.47 / 100 | 82.38% (1,211/1,470) |

[Alpamayo 2 Edge setup](docs/7.alpamayo2edge.md)

### PhysicalAI-AV · Open-loop planning

The Alpamayo 2 Edge released checkpoint was evaluated at 5 seconds with six
sampled trajectories on the public 26.11 split. The reported NVIDIA result
uses the model card's evaluation set.

| Method | Run | Examples | minADE@6 ↓ |
|---|---|---:|---:|
| Alpamayo 2 Edge | Released checkpoint, SDPA | 1,434 | 0.5316 m |
| Alpamayo 2 Edge | NVIDIA code, FlashAttention 2 | 1,434 | 0.5379 m |
| Alpamayo 2 Edge | NVIDIA model card | 1,392 | 0.52 m |

**Three epochs of Edge trajectory fine-tuning reduced minADE@6 by 14.02%.**
The ranking below uses the same 1,055 held-out examples, 6.4-second horizon
and sampling seeds 42 and 43 for both checkpoints.

| Rank | Alpamayo 2 Edge checkpoint | minADE@6 ↓ |
|---:|---|---:|
| 1 | After three SFT epochs | **0.9515 m** |
| 2 | Released checkpoint | 1.1066 m |

[NVIDIA Edge model card](https://huggingface.co/nvidia/Alpamayo2-Edge#evaluation-dataset),
[Official SFT and framework setup](docs/7.alpamayo2edge.md)

## Documentation

- [Installation and first run](docs/0.get_started.md)
- [Model zoo](docs/1.model_zoo.md)
- [Dataset preparation](docs/2.prepare_dataset.md)
- [Configuration and distributed execution](docs/3.detailed_config.md)
- [DriveBase / DriveBase+ reproduction](docs/6.drivebase.md)
- [Alpamayo 2 Edge training and inference](docs/7.alpamayo2edge.md)
- [Adding a model](docs/4.how_to_create_your_model.md)
- [Open-loop and closed-loop evaluation](docs/5.evaluation.md)

## Repository layout

```text
GWMDriveVLA/
├── gwmdrivevla/     # datasets, engine, models, evaluation and simulation
├── cfgs/           # model experiments and scoring protocols
├── tools/          # shared train/eval entry points
├── scripts/        # launch and dataset-inspection helpers
├── environments/   # optional native dependency profiles
├── examples/       # local path overrides
├── docs/           # public user guides
├── data/           # dataset preparation and layout
├── weights/        # checkpoint sources and layout
└── licenses/       # additional third-party license texts
```

## License

Original framework code is licensed under [Apache-2.0](LICENSE). Upstream components
retain their respective licenses, detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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
[DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE) &nbsp;
[ReCogDrive](https://github.com/xiaomi-research/recogdrive) &nbsp;
[MindDrive](https://github.com/xiaomi-mlab/MindDrive) &nbsp;
[Qwen-Drive](https://github.com/QwenLM/Qwen-Drive-1.0) &nbsp;
[WAM-Flow](https://github.com/fudan-generative-vision/WAM-Flow) &nbsp;
[SimScale](https://github.com/OpenDriveLab/SimScale) &nbsp;
[AlpaSim](https://github.com/NVlabs/alpasim)

The documentation and public experiment layout follow OpenStereo's concise
landing-page and model-config organization. We thank all upstream authors and
contributors whose work makes this unified framework possible.

## Citation

```bibtex
@misc{fu2026gwmdrivevla,
  title         = {{GWMDriveVLA}: A Comprehensive Benchmark for Driving Vision-Language-Action Models},
  author        = {Pinhan Fu and Xianda Guo and Qian Zhou and Ruijie Luo and Jian Liang and Yanlun Peng and Mang Ye},
  year          = {2026},
  eprint        = {2611.40897},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.40897}
}
```
