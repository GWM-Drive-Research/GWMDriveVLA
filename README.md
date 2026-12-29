<div align="center">

# GWMDriveVLA
### A unified framework for driving vision-language-action models

[Paper (arXiv)](https://arxiv.org/abs/2611.40897) · [BibTeX](#citation)

[Getting started](docs/0.get_started.md) · [Model zoo](docs/1.model_zoo.md) · [Data](docs/2.prepare_dataset.md) · [Evaluation](docs/5.evaluation.md)

</div>

GWMDriveVLA brings driving models into shared data, training and evaluation
interfaces while retaining each model's native preprocessing, losses and decoding.

The framework includes ten model integrations for training, trajectory prediction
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

The [model zoo](docs/1.model_zoo.md) lists supported routes, checkpoints and setup
instructions. See [benchmark results](docs/8.benchmark_results.md) for scores,
rankings and evaluation coverage.

| Model | Included route | Configuration |
|---|---|---|
| [AutoVLA](https://github.com/ucla-mobility/AutoVLA) | NAVSIM SFT/GRPO and PDMS evaluation; nuScenes open-loop prediction | [`autovla`](cfgs/autovla) |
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
AutoVLA is included with permission and retains its
[Academic Software License](gwmdrivevla/models/autovla/LICENSE).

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
[Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge) &nbsp;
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
