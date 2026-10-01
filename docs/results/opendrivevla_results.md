# OpenDriveVLA results

Last verified: 2026-10-01.

This page records the latest accepted OpenDriveVLA checkpoint trained with
CWMDriveVLA: a one-epoch continuation of `OpenDriveVLA-0.5B`. Training and
full-split testing completed on **2026-09-13, China Standard Time**.
The existing predictions were confirmed by CPU rescoring on **2026-09-28**.

## Headline result

On all **6,019 nuScenes validation samples**, this checkpoint reaches
**0.335256 m average L2 / 0.120913% average box collision under ST-P3** and
**0.661651 m average L2 / 0.276901% average box collision under UniAD**.
This is an engineering fine-tuning result, not the paper's full training pipeline.

## nuScenes full-split metrics

L2 is in metres and collision is a percentage. Both are lower-is-better.
All trajectories have six future waypoints at 0.5-second intervals.

| Protocol | Samples | L2 1 s | L2 2 s | L2 3 s | Avg. L2 | Box col. 1 s | Box col. 2 s | Box col. 3 s | Avg. box col. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ST-P3 | 6,019 | 0.146694 | 0.308465 | 0.550609 | **0.335256** | 0.024921% | 0.066456% | 0.271363% | **0.120913%** |
| UniAD | 6,019 | 0.199856 | 0.581125 | 1.203972 | **0.661651** | 0.000000% | 0.083070% | 0.747632% | **0.276901%** |

The [evidence JSON](evidence/opendrivevla_results.json) retains all unrounded
metrics, including point collision separately from the ego-box collision shown here.

## Evaluation protocols

- **ST-P3:** `vad_gt_seg.pkl` occupancy for vehicles and pedestrians;
  cumulative means over the first 2, 4, and 6 future frames, then their mean.
- **UniAD:** vehicle occupancy from `planing_gt_segmentation_val`;
  measurements at 1, 2, and 3 seconds, then their mean.

Both use the nuScenes `v1.0-trainval` validation split, the same ground-truth
trajectory and mask assets, and the framework's planning evaluator.

## Training record

| Training samples | GPUs | Per-GPU batch | Accumulation | Global batch | Epochs | Optimizer updates | Mean loss |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 23,930 distinct samples | 8 × L20 | 1 | 1 | 8 | 1 | 2,992 | 0.349402 |

Initialization is the released `OpenDriveVLA-0.5B`. Training uses **cached UniAD
features**, BF16, and AdamW with learning rate `2e-5` and weight decay `0`.
The full-split test uses **online UniAD features**.

Training-set membership was checked against official nuScenes training scenes,
with no validation overlap. Distributed padding produced 23,936 sample
exposures, including six repeated entries. Testing recorded 6,019 predictions
and 6,019 unique IDs; independent checkpoint and prediction hash checks passed.

| Phase | Start (UTC, 2026-09-12) | Completion (UTC, 2026-09-12) | Status |
| --- | --- | --- | --- |
| Training | 22:39:27.872196 | 23:07:50.727301 | completed |
| Full-split test | 23:08:02.179828 | 23:38:20.583718 | completed |

The configuration combines `cfgs/opendrivevla/nuscenes_train.yaml` with the run's
training overlay, and `cfgs/opendrivevla/nuscenes_inference.yaml` with its test
overlay.

## Artifact identity

The test loaded the training output checkpoint; its SHA-256 matched exactly.

| Artifact or resolved configuration | SHA-256 |
| --- | --- |
| Training checkpoint / test input | `2055340c982a6cfee8c3e6f605b2281f365c00200a55b33a7e641b1df34e4b14` |
| Test predictions | `70734f581c8264f1211e1883fdac2d41729c82f7e1240f2fb2d84135c8082d9b` |
| Training config | `c80f44c5fd6f7f854133f8fa1ce35a1645c04128cb8779e8578f86b76c778563` |
| Test config | `42913594cb61904f3e3c7ded3d136235a351ddb61e7a57f8d0177c29b86fb556` |

The manifests record source commit
`0d2f3933f573d43e07bc2d906bdc7c6069695536` and a dirty source tree containing
run-specific changes. The commit alone is therefore insufficient to reproduce
this exact run; resolved configuration hashes and evidence hashes are retained.

## Latest verification

The **2026-09-28 CPU rescore** reused the same prediction hash, completed with
exit code `0`, and reproduced all **24 saved metrics exactly** across both
protocols. It did not repeat inference or modify training.
Ground-truth asset and scoring-configuration hashes are retained in the evidence JSON.

## Interpretation boundary

This accepted result covers one full-split nuScenes open-loop planning run.
The one-epoch continuation trains the cached-feature planning/language path;
it does not establish complete multi-stage training or training of the online
perception backbone. A single run provides no repeated-seed confidence interval
and no closed-loop safety conclusion.

## Public sources

- [Exact metrics, source-file hashes, and verification](evidence/opendrivevla_results.json)
- [Official OpenDriveVLA repository](https://github.com/DriveVLA/OpenDriveVLA)
- [Released OpenDriveVLA-0.5B](https://huggingface.co/OpenDriveVLA/OpenDriveVLA-0.5B)
- [OpenDriveVLA paper](https://ojs.aaai.org/index.php/AAAI/article/view/38386)

Raw data, model files, predictions, machine addresses, and private paths are excluded.
