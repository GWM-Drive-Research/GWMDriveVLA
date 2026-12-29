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

### NAVSIM · Robustness

**DriveBase+ leads with 90.78 mean PDMS across the five primary corruptions.**
Evaluation covers 12,146 navtest tokens from 136 logs, NAVSIM v1.1, one 4-second
trajectory per input. The five corruptions are blur, dimming, motion blur,
JPEG compression and Gaussian noise. Weather results are in the paper.

| Rank | Method | Five-corruption PDMS ↑ | Clean PDMS ↑ | Seen drop ↓ | Unseen drop ↓ |
|---:|---|---:|---:|---:|---:|
| 1 | DriveBase+ | **90.78** | **91.27** | 0.31 | **0.60** |
| 2 | Equal-update control | 90.64 | 91.23 | 0.48 | 0.67 |
| 3 | DriveBase-8B | 90.62 | 91.24 | 0.52 | 0.68 |
| 4 | DriveBase (2B) | 90.07 | 91.05 | 0.84 | 1.07 |
| 5 | ReCogDrive-8B RL | 89.93 | 90.91 | 1.09 | 0.89 |
| 6 | DriveWAM | 88.86 | 90.08 | 1.84 | 0.82 |
| 7 | ReCogDrive-2B RL | 88.76 | 90.71 | 1.94 | 1.95 |
| 8 | Qwen-Drive RL | 88.62 | 90.50 | 1.44 | 2.18 |
| 9 | WAM-Flow | 88.49 | 90.35 | 2.25 | 1.60 |
| 10 | OneVL | 87.96 | 88.93 | 1.35 | 0.72 |
| 11 | NoRD RL | 84.59 | 85.80 | 1.87 | 0.77 |
| 12 | AutoVLA | 83.92 | 89.48 | 7.18 | 4.48 |

[GWMDriveVLA Table 2: model comparison and training ablations](https://arxiv.org/html/2611.40897v1#S4.T2)

### NAVSIM · Clean planning

Selected published single-sample VLA results on clean navtest.
Evaluation covers 12,146 tokens, NAVSIM v1.1 PDMS, one predicted trajectory per input.

| Rank | Method | Clean PDMS ↑ |
|---:|---|---:|
| 1 | DynVLA | **91.70** |
| 2 | LaST-VLA-8B | 91.30 |
| 3 | DriveBase+ | 91.27 |
| 4 | LaST-VLA-2B | 91.10 |
| 5 | DriveBase (2B) | 91.05 |
| 6 | ReCogDrive-2B | 90.80 |
| 7 | DriveTeach-VLA | 90.40 |
| 8= | AdaThinkDrive | 90.30 |
| 8= | WAM-Flow | 90.30 |
| 10 | AutoVLA | 89.10 |

[DynVLA Table 1](https://arxiv.org/html/2603.11041v2),
[GWMDriveVLA Table 10](https://arxiv.org/html/2611.40897v1#A6.T10)

### nuScenes · Open-loop planning

**OpenDriveVLA-0.5B has the lowest mean L2 in the framework comparison at 0.34 m.**
Evaluation covers 6,019 validation samples, ST-P3 protocol, L2 averaged over 1, 2 and 3 s.

| Rank | Method | 1 s L2 ↓ | 2 s L2 ↓ | 3 s L2 ↓ | Mean L2 ↓ | Paper mean L2 ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | OpenDriveVLA-0.5B, framework fine-tune | **0.15 m** | **0.31 m** | **0.55 m** | **0.34 m** | 0.35 m |
| 2 | UniDriveVLA, framework | 0.27 m | 0.51 m | 0.82 m | 0.53 m | 0.54 m |

[GWMDriveVLA Table 9](https://arxiv.org/html/2611.40897v1#A5.T9)

### Bench2Drive · Closed-loop driving

**AlignDrive leads the public leaderboard at 89.07 Driving Score.**
Evaluation covers 220 CARLA routes. The public top five and GWMDriveVLA comparison use
the benchmark's Driving Score. Success rate is shown for the project runs.

| Public rank | Method | Driving Score ↑ |
|---:|---|---:|
| 1 | AlignDrive | **89.07** |
| 2 | BridgeDrive | 86.87 |
| 3 | HiP-AD | 86.77 |
| 4 | R2SE | 86.28 |
| 5 | SimLingo-Base (CarLLaVa) | 85.94 |

| Project rank | Method | Driving Score ↑ | Success rate ↑ | Run |
|---:|---|---:|---:|---|
| 1 | UniDriveVLA | **76.99** | **49.55%** | Released checkpoint |
| 2 | MindDrive | 74.97 | **49.55%** | Framework imitation learning |
| 3 | DriveMoE | 73.84 | 49.09% | Framework |

[Official Bench2Drive leaderboard](https://carlaleaderboard-bench2drive.hf.space/),
[GWMDriveVLA Table 9](https://arxiv.org/html/2611.40897v1#A5.T9)

### AlpaSim · nuPlan/MTGS closed loop

**LaDrive+ leads the published comparison below at 94.5/100. Alpamayo 2 Edge
leads the GWMDriveVLA runs at 84.45/100.** Rank is by mean scene score.

| Published rank | Method | Mean scene score ↑ | Scope |
|---:|---|---:|---|
| 1 | LaDrive+ | **94.50 / 100** | LaDrive protocol, 1,485 scenes |
| 2 | LaDrive, V-JEPA 2.1-L | 94.40 / 100 | LaDrive protocol, 1,485 scenes |
| 3 | LaDrive, DINOv2-B | 92.70 / 100 | LaDrive protocol, 1,485 scenes |

The GWMDriveVLA runs use each model's history and
inference cadence. The scores below cover the 1,470 scenes completed by all
three models on the 1,485-scene nuPlan/MTGS roster.

| Project rank | Method | Mean scene score ↑ | Driving passes ↑ |
|---:|---|---:|---:|
| 1 | Alpamayo 2 Edge | **84.45 / 100** | **84.49% (1,242/1,470)** |
| 2 | UniDriveVLA Stage 3 | 63.84 / 100 | 64.97% (955/1,470) |
| 3 | DriveMoE H10 | 48.47 / 100 | 82.38% (1,211/1,470) |

[LaDrive Table 2](https://arxiv.org/html/2612.25437v1#S4.T2),
[Alpamayo 2 Edge setup](docs/7.alpamayo2edge.md)

### PhysicalAI-AV · Open-loop planning

Public PhysicalAI-AV 26.11 split, six sampled trajectories per example.
Ranks use the SDPA runs within each forecast horizon. The official-code
FlashAttention 2 retest used SDPA in the Super and 1.5 action experts.

| Horizon rank | Model | Horizon | SDPA minADE@6 ↓ | FA2 retest minADE@6 ↓ | Measured examples | NVIDIA minADE@6 ↓ | NVIDIA examples |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 s · 1 | Alpamayo 2 Edge | 5.0 s | **0.5316 m** | 0.5379 m | 1,434 | 0.52 m | 1,392 |
| 6.4 s · 1 | Alpamayo 2 Super | 6.4 s | **0.9562 m** | 0.9655 m | 1,434 | 0.911 m | 1,434 |
| 6.4 s · 2 | Alpamayo 1.5 | 6.4 s | 0.9571 m | 0.9622 m | 1,434 | 0.916 m | 1,434 |

**Edge trajectory fine-tuning cut minADE@6 by 14.02%, from 1.1066 m to
0.9515 m.** This comparison uses 1,055 held-out PhysicalAI-AV validation examples,
a 6.4 s horizon, sampling seeds 42 and 43, and three epochs of joint trajectory SFT.

[NVIDIA Edge](https://huggingface.co/nvidia/Alpamayo2-Edge#evaluation-dataset),
[NVIDIA Super](https://huggingface.co/nvidia/Alpamayo2-Super#evaluation-dataset),
[NVIDIA Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B#evaluation-dataset),
[Official SFT and framework setup](docs/7.alpamayo2edge.md)

### AlpaSim · NuRec closed loop

The benchmark scores kilometers per at-fault incident over 875 reconstructed
scenes, with three runs per scene. FlowRDM reports **17.55 ± 3.46 km** for its held-out model on the public
preset. NVIDIA reports **12.99 ± 0.63 km** for Edge on the public preset and
**15.15 ± 0.04 km** with its per-scene routes.

[FlowRDM held-out evaluation](https://huggingface.co/epfl-vita/flowrdm-weights/blob/main/driving/README.md),
[NVIDIA Edge model card](https://huggingface.co/nvidia/Alpamayo2-Edge)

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
