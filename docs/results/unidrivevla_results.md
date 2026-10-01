# UniDriveVLA results

Last verified: 2026-10-01.

This page records the accepted UniDriveVLA Base 2B results available in
CWMDriveVLA. It separates paper references, evaluation of the released Stage-3
checkpoint, and checkpoints trained with the framework. The latest trained
checkpoint completed an independent five-task evaluation on all 6,019 nuScenes
validation samples on 2026-09-27. The verification date above records a review
of saved evidence; no new training or inference was run for this page.

## Headline result

The framework-trained checkpoint initialized from the released
`UniDriveVLA_Nusc_Base_Stage1` achieves **46.0281% NDS**, **41.0507% detection
mAP**, **15.4490% AMOTA**, and **54.6084% map mAP**. Compared with the earlier
framework-trained base-Qwen experiment, detection mAP improves by **3.7672
percentage points**, AMOTA by **2.1496 percentage points**, and map mAP by
**3.6693 percentage points**.

Its native ST-P3 mean L2 is **0.533905 m**, down **3.30%** from the base-Qwen
experiment. Native ST-P3 box collision increases from **0.113529%** to
**0.131989%**. Vehicle motion errors, detection velocity error, and tracking ID
switches also increase, while pedestrian motion errors decrease. The result
therefore contains measurable tradeoffs.

Detection and map values are above the paper's rounded Base 2B references;
planning L2 is close to the paper's setting without ground-truth ego status.
These observations establish an accepted training and evaluation path, with
the reproduction limits described below.

## Independent nuScenes results

All framework-trained rows in this section are independent evaluations of
final Stage-2 exports, rather than training-time validation. NDS, AP, AMOTA,
and EPA are displayed on a 0–100 scale; error metrics use their stated units.
An em dash means the selected paper table does not provide a matching value.

### Detection and tracking

| Source | NDS &uarr; | Detection mAP &uarr; | AMOTA &uarr; | AMOTP (m) &darr; | mAVE (m/s) &darr; | ID switches &darr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper, Base 2B, Table 4 | 43.4000% | 39.7000% | — | — | — | — |
| Framework-trained, base-Qwen initialization | 44.4767% | 37.2835% | 13.2994% | 1.633559 | 0.5754 | 20,519 |
| Framework-trained, released Stage-1 initialization | **46.0281%** | **41.0507%** | **15.4490%** | **1.611956** | 0.7003 | 23,062 |

### Online map

| Source | Crossing AP &uarr; | Divider AP &uarr; | Boundary AP &uarr; | Map mAP &uarr; |
| --- | ---: | ---: | ---: | ---: |
| Paper, Base 2B, Table 4 | 46.2000% | 55.6000% | 54.3000% | 52.0000% |
| Framework-trained, base-Qwen initialization | 46.8580% | 52.1485% | 53.8109% | 50.9391% |
| Framework-trained, released Stage-1 initialization | **49.1106%** | **57.6685%** | **57.0460%** | **54.6084%** |

### Motion prediction

| Framework-trained initialization | Vehicle EPA &uarr; | Pedestrian EPA &uarr; | Vehicle minADE (m) &darr; | Vehicle minFDE (m) &darr; | Pedestrian minADE (m) &darr; | Pedestrian minFDE (m) &darr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen3-VL-2B-Instruct | 37.0037% | 22.7915% | **1.265203** | **2.076358** | 1.451824 | 2.332760 |
| Released `UniDriveVLA_Nusc_Base_Stage1` | **40.6275%** | **29.0723%** | 1.384475 | 2.243008 | **1.208021** | **1.914163** |

The paper's Table 4 gives minADE 1.396 m and minFDE 2.289 m for Base 2B.
Its vehicle/pedestrian aggregation has not been established against these
class-specific outputs, so this page does not calculate an unqualified motion
delta against the paper. The selected paper tables do not report AMOTA or EPA.

### Native open-loop planning

The paper reference is Table 3's Base 2B row without ego status. Native
inference defaults to `use_gt_ego_status=False`; predicted status, trajectory
history, and navigation remain available. L2 is in metres and collision is the
box collision rate in percent. Native per-horizon values retain stdout
precision; the ST-P3 mean additionally has full precision in saved JSON.

| Source / native protocol | L2 at 1 / 2 / 3 s, mean (m) &darr; | Box collision at 1 / 2 / 3 s, mean (%) &darr; |
| --- | --- | --- |
| Paper Base 2B, ST-P3 | 0.28 / 0.51 / 0.82, 0.54 | 0.08 / 0.13 / 0.31, 0.17 |
| Base-Qwen trained, ST-P3 | 0.2848 / 0.5276 / 0.8439, 0.552106 | 0.025 / 0.075 / 0.241, 0.113529 |
| Released-Stage-1 trained, ST-P3 | 0.2689 / 0.5099 / 0.8229, 0.533905 | 0.025 / 0.091 / 0.280, 0.131989 |
| Paper Base 2B, UniAD | 0.37 / 0.89 / 1.62, 0.96 | 0.08 / 0.27 / 0.88, 0.41 |
| Base-Qwen trained, UniAD | 0.3794 / 0.9225 / 1.6745, 0.9921 | 0.017 / 0.150 / 0.831, 0.332 |
| Released-Stage-1 trained, UniAD | 0.3593 / 0.9026 / 1.6418, 0.9679 | 0.033 / 0.183 / 0.781, 0.332 |

ST-P3 averages the errors up to each horizon; UniAD uses the value at the
horizon. The native report uses the same vehicle occupancy input for both
displays. Its separate `SparseDrive — STRICT` table uses Shapely geometry and
skips incomplete ground truth; it is not interchangeable with the
BEV-occupancy tables above. Box collision and center-point collision are also
distinct metrics.

### Framework-trained deltas

Differences are released-Stage-1 initialized minus base-Qwen initialized.
Changes in rates use percentage points (pp); relative changes use the older
value as the denominator.

| Metric | Absolute change | Relative change | Direction |
| --- | ---: | ---: | --- |
| NDS &uarr; | +1.5514 pp | +3.49% | Improved |
| Detection mAP &uarr; | +3.7672 pp | +10.10% | Improved |
| AMOTA &uarr; | +2.1496 pp | +16.16% | Improved |
| Map mAP &uarr; | +3.6693 pp | +7.20% | Improved |
| Vehicle EPA &uarr; | +3.6238 pp | +9.79% | Improved |
| Pedestrian EPA &uarr; | +6.2809 pp | +27.56% | Improved |
| Vehicle minADE &darr; | +0.119272 m | +9.43% | Worse |
| Vehicle minFDE &darr; | +0.166650 m | +8.03% | Worse |
| Pedestrian minADE &darr; | -0.243803 m | -16.79% | Improved |
| Pedestrian minFDE &darr; | -0.418597 m | -17.94% | Improved |
| Native ST-P3 mean L2 &darr; | -0.018201 m | -3.30% | Improved |
| Native ST-P3 box collision &darr; | +0.018460 pp | +16.26% | Worse |
| Detection mAVE &darr; | +0.124900 m/s | +21.71% | Worse |
| Tracking ID switches &darr; | +2,543 | +12.39% | Worse |

Against the paper's rounded Base row, the latest independent result differs
by +2.6281 pp NDS, +1.3507 pp detection mAP, and +2.6084 pp map mAP. Native
ST-P3 mean L2 differs by -0.006095 m and box collision by -0.038011 pp.
Native UniAD mean L2 differs by +0.0079 m and box collision by -0.0780 pp;
those UniAD differences use rounded stdout values. These are descriptive
single-run comparisons, with no claim of statistical significance or of a
causal effect attributable solely to pretraining.

The paper's collision occupancy caches, object coverage, and masking have not
been proven identical to this native scoring record. Its collision deltas are
numerical differences against published references, and do not establish
collision improvement under a strictly identical protocol. The native versus
framework occupancy distinction above does not establish paper parity.

## Framework training record

Both framework experiments use eight H20 GPUs and the native nuScenes
training path. The official-pretrained experiment is a fresh two-stage run;
the earlier base-Qwen experiment is retained as its training baseline.

| Experiment / local stage | Per-GPU batch | Accumulation | Global batch | Native epochs | Updates | Base LR | Initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Base Qwen / Stage 1 | 20 | 1 | 160 | 30 | 5,250 | 2e-4 | Qwen3-VL-2B-Instruct |
| Base Qwen / Stage 2 | 20 | 1 | 160 | 15 | 2,625 | 1e-4 | Its completed local Stage-1 export |
| Official pretrained / Stage 1 | 20 | 1 | 160 | 30 | 5,250 | 2e-4 | Released `UniDriveVLA_Nusc_Base_Stage1` |
| Official pretrained / Stage 2 | 20 | 1 | 160 | 15 | 2,625 | 1e-4 | Its newly completed local Stage-1 export |

There are 175 updates per native epoch, with full 6,019-sample validation and
checkpointing at that interval. The latest Stage 1 completed 30 full
validations; Stage 2 completed 15, followed by the independent evaluation used
in the result tables. Both training completion audits passed.

The project's local Stage 1 corresponds to the paper's second stage, and local
Stage 2 to its third stage. The latest experiment starts from the authors'
published first-stage pretraining weights. It does not retrain the paper's
three-epoch mixture of driving VQA and general visual-language data. The
earlier experiment instead starts from base Qwen and therefore lacks that
published driving pretraining initialization.

The 30-epoch stage follows the joint optimization structure with LoRA/EMA;
the 15-epoch stage freezes the VLM and enables motion forecasting. Global
batch 160, warmup 100, and the recorded EMA settings are this experiment's
variant. Equal stage lengths do not establish an exact reproduction of all
paper training details.

The final trained export SHA-256 is
`2813ae264094f4092844bd7f45ae1f919f691a3d13258580c1b4c5fc432571b8`.

## Released-checkpoint and V1 comparison boundary

The following is a historical September integration comparison of the
released `UniDriveVLA_Stage3_Nuscenes_2B.pt` checkpoint on the same 6,019
nuScenes validation samples. It is separate from the two framework-trained
experiments above. V1 planning uses its original saved metrics; V1 detection
and map predictions were rescored with the then-current framework evaluator.

| Released-checkpoint metric | CWMDriveVLA integration | V1 reference | Integration minus V1 | Unit |
| --- | ---: | ---: | ---: | --- |
| ST-P3 mean L2 &darr; | 0.538870 | 0.537902 | +0.000968 | m |
| ST-P3 box collision &darr; | 0.205830 | 0.207214 | -0.001385 | % / pp change |
| UniAD mean L2 &darr; | 0.962830 | 0.962114 | +0.000716 | m |
| UniAD box collision &darr; | 0.420889 | 0.409813 | +0.011076 | % / pp change |
| Detection mAP &uarr; | 38.8484 | 39.6083 | -0.7599 | % / pp change |
| NDS &uarr; | 42.9754 | 43.3137 | -0.3383 | % / pp change |
| Map mAP &uarr; | 52.0342 | 52.0863 | -0.0521 | % / pp change |

Planning values are close, while detection and map differ. This does not
establish bitwise equality or a resolved cause for the detection difference.
Historical V1 motion used different trajectory coordinates and category
filtering, so it is excluded from a performance-delta table.

The framework ST-P3 scorer uses all-object occupancy, while its UniAD scorer
uses vehicle occupancy. Consequently, the native ST-P3 collision values in the
trained-results table must not be subtracted directly from this V1 table.
A separate CPU rescore of the latest trained predictions on 2026-09-28 gives
the framework values below. It reuses the completed predictions and does not
repeat model inference.

| Latest trained checkpoint, framework rescore | Mean L2 (m) &darr; | Box collision (%) &darr; |
| --- | ---: | ---: |
| ST-P3, all-object occupancy | 0.533546 | 0.152296 |
| UniAD, vehicle occupancy | 0.967364 | 0.332281 |

These rescore values belong to a separate scoring record. The historical V1
comparison above was not rerun as a matched-scoring-version training
comparison, so this page does not claim a strict trained-versus-V1 gain.

## Evaluation audit and interpretation boundary

The latest independent CPU audit checked 6,019 predictions containing 662,090
numeric arrays, all 124 defined metric values, the final export hash, and exact
loading of all 3,069 model keys with no missing, unexpected, or shape-mismatched
keys. Five officially undefined detection true-positive errors are saved as
`null`, rather than zero. Predictions and metric files have recorded hashes.

The detached evaluation launcher did not preserve its numeric exit status.
Completed outputs, a success marker, absence of error traces, termination of
all recorded ranks and the launcher, and absence of GPU compute processes
were independently checked. The saved result is accepted with that explicit
exit-evidence limitation; an independently observed inference `exit 0` is not
claimed. The subsequent CPU rescore has a recorded exit code of zero. This
limitation does not constitute an observed training failure.

The accepted trained result covers detection, tracking, map, motion, and
open-loop planning on nuScenes. It does not establish a Bench2Drive
closed-loop score, DriveBench/VQA result, or full paper training reproduction.
Flow-matching inference samples noise, and the records do not contain repeated
seed trials or confidence intervals. Differences between experiments combine
initialization, training randomness, and evaluation variation.

## Public sources

- [UniDriveVLA paper, arXiv v1, Tables 3 and 4](https://arxiv.org/html/2604.02190v1#S4.SS2)
- [Paper training stages and implementation details](https://arxiv.org/html/2604.02190v1#S4.SS1)
- [Official UniDriveVLA repository](https://github.com/xiaomi-research/unidrivevla)
- [Exact metrics, source hashes, protocols, and audit limits](evidence/unidrivevla_results.json)

Raw datasets, checkpoints, predictions, caches, machine addresses, and private
filesystem paths are excluded from this public record.
