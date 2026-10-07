# UniDriveVLA results

Last verified: 2026-10-01.

This page records the latest accepted UniDriveVLA Base 2B experiment in
CWMDriveVLA. It starts from the released `UniDriveVLA_Nusc_Base_Stage1`
pretraining weights, completes local Stage 1 and Stage 2, and independently
evaluates the final checkpoint on all **6,019 nuScenes validation samples**.
The independent evaluation completed on **2026-09-27**. The verification date
records a review of saved evidence.

## Headline result

The final checkpoint achieves **46.0281% NDS**, **41.0507% detection mAP**,
**15.4490% AMOTA**, and **54.6084% map mAP**. Its native ST-P3 mean L2 is
**0.533905 m**, with **0.131989% box collision**.

The results below come from the independent final-checkpoint evaluation.
Training-time validation is excluded from these metric tables.

## Independent nuScenes metrics

NDS, AP, AMOTA, EPA, and collision rates are displayed as percentages. Saved
JSON retains raw ratios for these metrics and full precision for numeric
values. Displacement errors and AMOTP use metres; mAVE uses metres per second.

### Detection and tracking

| NDS &uarr; | Detection mAP &uarr; | AMOTA &uarr; | AMOTP (m) &darr; | mAVE (m/s) &darr; | ID switches &darr; |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0281% | 41.0507% | 15.4490% | 1.611956 | 0.7003 | 23,062 |

### Online map

| Crossing AP &uarr; | Divider AP &uarr; | Boundary AP &uarr; | Map mAP &uarr; |
| ---: | ---: | ---: | ---: |
| 49.1106% | 57.6685% | 57.0460% | 54.6084% |

### Motion prediction

| Class | EPA &uarr; | minADE (m) &darr; | minFDE (m) &darr; | Miss rate &darr; |
| --- | ---: | ---: | ---: | ---: |
| Vehicle | 40.6275% | 1.384475 | 2.243008 | 21.1085% |
| Pedestrian | 29.0723% | 1.208021 | 1.914163 | 29.7609% |

### Native open-loop planning

Both rows evaluate the same final checkpoint. Native inference uses
`use_gt_ego_status=False`; predicted status, trajectory history, and navigation
remain available. The native ST-P3 and UniAD displays share vehicle occupancy
for collision scoring. ST-P3 averages errors through each horizon; UniAD uses
the value at the horizon. Box collision and center-point collision are distinct.

| Native protocol | L2 at 1 / 2 / 3 s, mean (m) &darr; | Box collision at 1 / 2 / 3 s, mean (%) &darr; |
| --- | --- | --- |
| ST-P3 | 0.2689 / 0.5099 / 0.8229, **0.533905** | 0.025 / 0.091 / 0.280, **0.131989** |
| UniAD | 0.3593 / 0.9026 / 1.6418, **0.9679** | 0.033 / 0.183 / 0.781, **0.332** |

Per-horizon values and the UniAD mean retain stdout precision: four decimals
for L2 and three decimals for collision percentages. ST-P3 means use the full
precision saved metrics, rounded here to six decimals. These native collision
values should be interpreted with their stated vehicle-occupancy scope.

## AlpaSim closed-loop public subset

The released **UniDriveVLA Stage-3 2B** checkpoint completed a separate
AlpaSim nuPlan / MTGS evaluation on 100 public navtest scenes with the
corrected XYZ adapter. Accepted on 2026-10-04 and reviewed for publication on
2026-10-07, it achieves **0.693689 mean scene score** and **70.00% driving pass
rate (70/100)**, with 600 genuine inferences and zero inference errors,
straight fallbacks, or deadline misses.

This checkpoint and closed-loop protocol differ from the locally trained
nuScenes checkpoint above. Coverage is **100/1,485 scenes (6.73%)**; the full
evaluation is incomplete. See the [AlpaSim results](alpasim_results.md) for
the exact evidence, history warmup, sensor/geometry limits, LTF reference,
and separately labelled historical adapter results.

## Framework training record

The experiment uses eight H20 GPUs and the native nuScenes training path.
Both stages use per-GPU batch 20, accumulation 1, and global batch 160.

| Local stage | Native epochs | Updates | Full validations | Base learning rate | Initialization |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 | 30 | 5,250 | 30 | 2e-4 | Released `UniDriveVLA_Nusc_Base_Stage1` |
| Stage 2 | 15 | 2,625 | 15 | 1e-4 | This experiment's completed local Stage-1 export |

There are 175 updates per native epoch, with checkpointing and full
6,019-sample validation at that interval. The configured warmup is 100 updates.
Both training completion audits passed before independent evaluation.

Local Stage 1 corresponds to the paper's second training stage, with joint
optimization and LoRA/EMA. Local Stage 2 corresponds to its third stage,
freezing the VLM and enabling motion forecasting. The experiment reuses the
authors' published pretraining weights; it does not rerun the preceding mixed
driving-VQA/general visual-language pretraining. Batch size, warmup, and the
recorded EMA settings belong to this experiment's training variant.

## Final artifact identity and audit

| Artifact | SHA-256 |
| --- | --- |
| Final local Stage-2 export | `2813ae264094f4092844bd7f45ae1f919f691a3d13258580c1b4c5fc432571b8` |
| Independent predictions | `a812e0a68e1445dd45b0701f1681fb5d7858fdc9a38000095d4e0575d6f394f0` |
| Independent metrics | `cde9e21b8eeaac2de086f57437aad72c6c3350ae7879175ea9ebd99061833f25` |

The independent CPU audit verified all **3,069 model keys** with zero missing,
unexpected, or shape-mismatched keys; **6,019 predictions** containing
**662,090 numeric arrays**; and all **124 defined metric values**. Five
officially undefined detection true-positive errors remain `null`. The audit
also checked the final export identity and coverage of all five task families.

The detached evaluation launcher did not preserve its numeric exit status.
Completed outputs, the success marker, absence of error traces, termination of
all recorded ranks and the launcher, and absence of GPU compute processes
were independently checked. The result is accepted with that explicit
exit-evidence limitation; an independently observed inference `exit 0` is not
claimed.

This result covers nuScenes detection, tracking, map, motion, and open-loop
planning. It does not establish a Bench2Drive closed-loop score or VQA result.
Flow-matching inference samples noise, and repeated-seed trials or confidence
intervals are not available in this result record.

## Public sources

- [Official UniDriveVLA repository](https://github.com/xiaomi-research/unidrivevla)
- [Paper training stages and implementation details](https://arxiv.org/html/2604.02190v1#S4.SS1)
- [Exact metrics, training configuration, hashes, and audit limits](evidence/unidrivevla_results.json)

Raw datasets, checkpoints, predictions, caches, machine addresses, and private
filesystem paths are excluded from this public record.
