# OpenDriveVLA results

Last verified: 2026-10-01.

This page separates the paper's **0.5B** model, the released
`OpenDriveVLA-0.5B` evaluated through CWMDriveVLA, the historical V1 framework
baseline, and the checkpoint continued with the current framework. Framework
results cover all **6,019 nuScenes validation samples**, with six waypoints at
0.5-second intervals. L2 is in metres; collision is ego-box collision in percent.

The released-checkpoint evaluation was completed on 2026-09-10. The one-epoch
continuation and its full-split test were completed on 2026-09-13, China Standard
Time. A 2026-09-28 CPU rescore reused the continuation's existing predictions
and reproduced both protocols' metrics; it was not new inference or training.

## Headline result

The accepted CWMDriveVLA continuation reaches **0.3353 m average L2 and
0.1209% average collision under ST-P3**, and **0.6617 m average L2 and
0.2769% average collision under UniAD**. It continues the released 0.5B model
for one epoch using cached UniAD features, then evaluates with online UniAD
features. This is an engineering fine-tuning result, not a reproduction of the
paper's complete multi-stage training.

The released checkpoint reaches **0.3479 m / 0.1255% under ST-P3** and
**0.6797 m / 0.2437% under UniAD**. Its L2 values are close to the paper's
rounded 0.35 m and 0.68 m references. Collision differences remain visible,
and the paper's exact occupancy execution is not established by these records.

## nuScenes full-split results

### ST-P3

| Source | Samples | L2 1 s &darr; | L2 2 s &darr; | L2 3 s &darr; | Avg. L2 &darr; | Col. 1 s &darr; | Col. 2 s &darr; | Col. 3 s &darr; | Avg. Col. &darr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper, OpenDriveVLA-0.5B | paper val split | 0.1500 | 0.3200 | 0.5700 | 0.3500 | 0.0100% | 0.0600% | 0.2000% | 0.0900% |
| Historical V1, released 0.5B | 6,019 | 0.1538 | 0.3234 | 0.5698 | 0.3490 | 0.0249% | 0.0748% | 0.2464% | 0.1154% |
| Released 0.5B, CWMDriveVLA | 6,019 | 0.1540 | 0.3225 | 0.5672 | 0.3479 | 0.0249% | 0.0914% | 0.2603% | 0.1255% |
| CWMDriveVLA one-epoch continuation | 6,019 | **0.1467** | **0.3085** | **0.5506** | **0.3353** | 0.0249% | 0.0665% | 0.2714% | 0.1209% |

### UniAD

| Source | Samples | L2 1 s &darr; | L2 2 s &darr; | L2 3 s &darr; | Avg. L2 &darr; | Col. 1 s &darr; | Col. 2 s &darr; | Col. 3 s &darr; | Avg. Col. &darr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper, OpenDriveVLA-0.5B | paper val split | 0.2100 | 0.6000 | 1.2200 | 0.6800 | 0.0000% | 0.1500% | 0.6300% | 0.2600% |
| Historical V1, released 0.5B | 6,019 | 0.2105 | 0.6074 | 1.2319 | 0.6833 | 0.0000% | 0.1495% | 0.5649% | 0.2381% |
| Released 0.5B, CWMDriveVLA | 6,019 | 0.2106 | 0.6041 | 1.2245 | 0.6797 | 0.0000% | 0.1329% | 0.5981% | 0.2437% |
| CWMDriveVLA one-epoch continuation | 6,019 | **0.1999** | **0.5811** | **1.2040** | **0.6617** | 0.0000% | 0.0831% | 0.7476% | 0.2769% |

Paper references are the 0.5B row of Table 1 in the AAAI 2026 paper, also present
in arXiv v2. They are not the paper's 3B or 7B results. The V1 row is the valid
2026-08-30 rerun in the older unified framework, not an independently retrained
official baseline.

### Framework deltas

Differences below use unrounded values. Collision differences are percentage
points (pp).

| Comparison | ST-P3 avg. L2 (m) | ST-P3 avg. Col. (pp) | UniAD avg. L2 (m) | UniAD avg. Col. (pp) |
| --- | ---: | ---: | ---: | ---: |
| Current released checkpoint minus V1 released checkpoint | -0.0011 | +0.0102 | -0.0035 | +0.0055 |
| One-epoch continuation minus current released checkpoint | -0.0126 | -0.0046 | -0.0181 | +0.0332 |

The second row describes observed results from separate runs. It does not
isolate a causal training gain: a fully matched initialization, input pipeline,
configuration, and repeated-seed before/after experiment was not recorded.
In particular, continuation lowers average L2 while raising UniAD collision;
its UniAD collision at 3 s is **0.7476%**, versus **0.5981%** for the released
checkpoint in the framework.

## Framework training record

| Run | Distinct training samples | GPUs | Per-GPU batch | Accumulation | Global batch | Epochs | Optimizer updates | Mean training loss |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released 0.5B continuation | 23,930 | 8 &times; L20 | 1 | 1 | 8 | 1 | 2,992 | 0.349402 |

Training uses cached UniAD features, BF16, AdamW with learning rate `2e-5`
and weight decay `0`. Training-set membership was checked against official
nuScenes training scenes, with no validation overlap. Distributed padding
produced 23,936 sample exposures, including six repeated entries; it did not
create six additional distinct samples. Full-split testing used online UniAD
features and did not pad duplicate predictions.

The training manifest records 2026-09-12 22:39:27.872196 to
23:07:50.727301 UTC; the evaluation records 23:08:02.179828 to
23:38:20.583718 UTC. Both statuses are `completed`. The output checkpoint
and the test's input checkpoint have the same SHA-256:
`2055340c982a6cfee8c3e6f605b2281f365c00200a55b33a7e641b1df34e4b14`.
Independent checks recorded 6,019 predictions and 6,019 unique IDs, with
matching checkpoint and prediction hashes.

The runs started from framework commit
`0d2f3933f573d43e07bc2d906bdc7c6069695536` with recorded repairs. Training and
test manifests explicitly report a dirty source tree, so this record does not
claim a clean-commit-only reproduction.

## Protocol and parity boundary

Framework ST-P3 uses `vad_gt_seg.pkl`, covering vehicles and pedestrians, and
cumulative means over the first 2, 4, and 6 future frames. UniAD uses the
vehicle occupancy asset `planing_gt_segmentation_val`, with measurements at
1, 2, and 3 seconds. Point-collision metrics are preserved in the evidence
JSON and are not substituted for ego-box collision.

The pinned upstream evaluator prints both aggregation styles from the selected
occupancy map and defaults to `only_vehicle=True`. Its own instructions require
`only_vehicle=False` for ST-P3. A historical extra vehicle-only ST-P3 rescore is
therefore excluded from the standard ST-P3 rows above. Neither that branch nor
a close rounded collision number proves the paper's exact occupancy execution.

A historical V1 diagnostic on 2026-09-05 matched deterministic controls for
100 fixed cached-feature micro-batches and 100 optimizer updates. It recorded
zero maximum per-batch loss difference and identical final hashes for all
trainable parameters. This validates only that isolated continuation path;
it used validation samples and is not a benchmark result or verification of
the official complete training data pipeline. The diagnostic also recorded
261 NaNs in an unused `model.image_newline` parameter in its local source
checkpoint; the cached branch did not exercise that image path.

Current-framework engineering checks separately completed 100 train-split
updates, a checkpoint reload followed by update 101, and an eight-rank
two-update gate. These gates are functional evidence, not independent
upstream numerical parity or proof of full convergence.

## Interpretation boundary

These records establish full-split nuScenes planning evaluation of the released
0.5B checkpoint and one framework continuation checkpoint. They do not
establish the paper's complete training reproduction because:

1. the pinned upstream repository does not release the complete training
   scripts, and continuation begins from the released model;
2. the one-epoch run trains the cached-feature planning/language path, not
   the complete online perception backbone;
3. the historical short parity test and current training gates do not establish
   full multi-stage or multi-GPU numerical equivalence;
4. each full-split row is a single run, without repeated seeds or confidence
   intervals;
5. collision occupancy scope must remain explicit when using paper references.

Earlier placeholder-cache failures, extra occupancy-scope experiments, and
short smoke results are excluded from the result tables. The accepted set on
this page contains no framework NAVSIM, Bench2Drive closed-loop, or driving-QA
result.

## Public sources

- [OpenDriveVLA paper, AAAI 2026, Table 1](https://ojs.aaai.org/index.php/AAAI/article/view/38386/42348)
- [OpenDriveVLA paper, arXiv v2, Table I](https://arxiv.org/html/2503.23463v2#S3.T1)
- [Official OpenDriveVLA repository](https://github.com/DriveVLA/OpenDriveVLA)
- [Pinned upstream evaluator and occupancy instructions](https://github.com/DriveVLA/OpenDriveVLA/blob/10e8095bc618d508cb70cca37b6956ac4db6e9f3/drivevla/eval_share/evaluation.py)
- [Released OpenDriveVLA-0.5B checkpoint](https://huggingface.co/OpenDriveVLA/OpenDriveVLA-0.5B)
- [Exact metrics, provenance hashes, and audit limits](evidence/opendrivevla_results.json)

Raw datasets, checkpoints, caches, predictions, machine addresses, and private
filesystem paths are excluded from this public record.
