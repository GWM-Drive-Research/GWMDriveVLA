# DriveMoE results

Last verified: 2026-09-21.

This page records the accepted DriveMoE results currently available in
CWMDriveVLA. It separates paper numbers, evaluation of the released checkpoint
through the framework, and checkpoints trained with the framework. Open-loop
and closed-loop metrics are reported separately because their definitions are
not interchangeable.

## Headline result

The best accepted CWMDriveVLA-trained closed-loop result is the H20 Stage-2
checkpoint: **DS 72.7651** and **SR 46.36%** on all 220 Bench2Drive routes. It
improves DS by **0.8817** over the released checkpoint evaluated through the
same framework, while remaining **1.4550 DS** and **2.2764 SR percentage
points** below the paper result.

## Bench2Drive closed-loop

| Source | Routes | DS &uarr; | SR &uarr; | Efficiency &uarr; | Capability mean &uarr; |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper, trajectory-level DriveMoE | 220 | **74.2200** | **48.64%** | 175.96 | 47.91 |
| Released `DriveMoE_base_bf16.pt`, evaluated by CWMDriveVLA | 220 | 71.8834 | 46.36% | 181.68 | 48.27 |
| CWMDriveVLA-trained H20 Stage 2 | 220 | **72.7651** | **46.36%** | **181.86** | **49.32** |

The paper uses the official 220-route benchmark and reports averages over
three runs. Each framework row above is one completed 220-route run, so the
differences should not be interpreted as a confidence interval or proof of
statistical equivalence.

### Capability breakdown

| Source | Merging &uarr; | Overtaking &uarr; | Emergency brake &uarr; | Give way &uarr; | Traffic signs &uarr; | Mean &uarr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper | 34.67 | **40.00** | **65.45** | 40.00 | **59.44** | 47.91 |
| Released checkpoint, CWMDriveVLA | 41.25 | 33.33 | 58.33 | **50.00** | 58.42 | 48.27 |
| CWMDriveVLA-trained H20 Stage 2 | **43.75** | 28.89 | 65.00 | **50.00** | 58.95 | **49.32** |

The trained H20 checkpoint improves merging and overall capability mean, but
its overtaking score is lower. The stored H20 smoothness value is 14.72%; it is
not promoted as paper-comparable Comfort because the telemetry timebase and
metric implementation have not yet been proven identical to the paper setup.

### Closed-loop deltas

| Comparison | DS | SR | Efficiency | Capability mean |
| --- | ---: | ---: | ---: | ---: |
| CWMDriveVLA-trained H20 minus paper | -1.4550 | -2.2764 pp | +5.90 | +1.41 pp |
| CWMDriveVLA-trained H20 minus released checkpoint | **+0.8817** | 0.0000 pp | +0.18 | **+1.05 pp** |

## AlpaSim closed-loop public subset

The released **DriveMoE H10** checkpoint completed a separate AlpaSim
nuPlan / MTGS evaluation on 100 public navtest scenes with the corrected XYZ
adapter. Accepted on 2026-10-04 and reviewed for publication on 2026-10-07, it
achieves **0.475459 mean scene score** and **81.00% driving pass rate (81/100)**,
with 900 genuine inferences and zero inference errors, straight fallbacks,
or deadline misses.

These are AlpaSim scores, distinct from Bench2Drive DS/SR and normalized
open-loop losses. Coverage is **100/1,485 scenes (6.73%)**; the full evaluation
is incomplete. See the [AlpaSim results](alpasim_results.md) for full-precision
metrics, checkpoint hashes, native H10 timing, sensor/geometry limits,
and separately labelled historical local H20 and old-adapter runs.

## Open-loop framework metrics

The following L1 and MSE values are computed on normalized trajectory
coordinates. They are **not** the paper's metre-based `Avg. L2` and must not be
renamed or compared to it. H10 and H20 losses also use different normalization
statistics, so compare losses only within the same horizon/protocol.

| Checkpoint | Horizon | Samples | L1 &darr; | MSE &darr; | Camera accuracy &uarr; | Scenario accuracy &uarr; | Action accuracy@0.05 &uarr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Released `DriveMoE_base_bf16.pt` | H10 | 12,308 | **0.12187** | **0.09735** | **91.13%** | **84.53%** | **65.95%** |
| CWMDriveVLA H10 Stage 1 | H10 | 12,308 | 0.14683 | 0.11055 | 90.97% | 82.47% | 60.11% |
| CWMDriveVLA H10 Stage 2 | H10 | 12,308 | 0.13755 | 0.10950 | 89.72% | 81.21% | 62.49% |
| CWMDriveVLA H20 Stage 1 | H20 | 11,808 | 0.38413 | 0.83140 | **91.28%** | 76.78% | 58.99% |
| CWMDriveVLA H20 Stage 2 | H20 | 11,808 | **0.36841** | **0.80989** | 91.07% | **82.85%** | **59.89%** |

Within H10, the framework-trained Stage-2 checkpoint remains behind the
released checkpoint by 0.01216 MSE, 1.41 camera-accuracy percentage points,
and 3.32 scenario-accuracy percentage points. Within H20, Stage 2 improves L1,
MSE, scenario accuracy, and action accuracy over Stage 1.

The H20 experiment uses normalization statistics recomputed from the H20
training split. It is therefore an H20 adaptation of the official training
route, not an assertion that the unpublished paper statistics were recovered.

## Paper open-loop reference

| Avg. L2 &darr; | Vision-router accuracy &uarr; | Action-router accuracy &uarr; |
| ---: | ---: | ---: |
| **1.01 m** | **88.85%** | **65.40%** |

No accepted framework run currently produces the same metre-based `Avg. L2`
under a proven identical paper protocol. Framework `camera_accuracy`,
`scenario_accuracy`, and `action_accuracy@0.05` are retained under their actual
names; they are not relabelled as the paper's router metrics.

The upstream sources also expose a protocol inconsistency that must remain
visible:

- the current official evaluation guide requires `horizon=20` for open-loop
  evaluation;
- the paper implementation section describes a final trajectory of 10 future
  waypoints;
- the released checkpoint evaluated above records H10 metadata.

Consequently, changing only an evaluation configuration cannot turn the
released H10 checkpoint into a paper-equivalent result.

## Framework training record

The accepted two-stage runs used eight GPUs and global batch size 128.

| Stage | Updates | Nominal epochs | Initialization |
| --- | ---: | ---: | --- |
| Stage 1 | 21,120 | 12 | PaliGemma initialization |
| Stage 2 | 10,560 | 6 | Completed Stage-1 checkpoint |

The H20 data preparation contained 215,848 training windows from 950 routes
and 11,808 validation windows from 50 routes. The H20 Stage-2 checkpoint then
completed the 220/220-route closed-loop evaluation shown above.

## Interpretation boundary

These results establish that the framework can train DriveMoE in two stages,
evaluate the released checkpoint, and complete the full 220-route CARLA
benchmark. They do not yet establish an exact paper reproduction because:

1. the paper closed-loop result is a three-run average while each framework
   result is one full run;
2. the H20 training run uses train-derived normalization statistics;
3. the framework has not produced a paper-equivalent physical `Avg. L2`;
4. the upstream H10/H20 descriptions are not fully consistent.

Older tables that labelled a scaled normalized loss as `Avg. L2 = 0.97`, or
labelled `action_accuracy@0.05 = 65.93%` as Action Router Accuracy, are not
accepted results and should not be reused.

## Public sources

- [DriveMoE paper, arXiv v2](https://arxiv.org/html/2505.16278v2)
- [Official DriveMoE evaluation guide](https://github.com/Thinklab-SJTU/DriveMoE/blob/main/docs/evaluation.md)
- [Official DriveMoE repository](https://github.com/Thinklab-SJTU/DriveMoE)
- [Framework/official same-sample parity record](../experiments/2026-08-30-drivemoe-unidrive-official-parity.md)

Raw datasets, checkpoints, caches, simulator outputs, machine addresses, and
private filesystem paths are intentionally excluded from this public record.
