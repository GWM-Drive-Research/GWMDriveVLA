# AlpaSim results

Last verified: 2026-10-07.

This page records the completed CWMDriveVLA AlpaSim runs on the **same 100
unique public nuPlan / MTGS navtest scenes** available in `part001`. The
released UniDriveVLA Stage-3 and DriveMoE H10 runs with the corrected XYZ
adapter completed independent acceptance on **2026-10-04**. The verification
date records a review of saved evidence; no training, inference, or scoring
was rerun for this publication.

## Headline result

With the corrected XYZ adapter, released UniDriveVLA achieves an official
mean scene score of **0.693689** with **70/100 driving passes**. Released
DriveMoE H10 achieves **0.475459** with **81/100 driving passes**. Both runs
contain genuine inference in every scene and zero inference errors, straight
fallbacks, or deadline misses.

Each completed run covers **100/1,485 scenes (6.73%)**, using **1/15 asset
shards**. The separate full 1,485-scene evaluation remains incomplete. These
subset results are not private leaderboard results, paper reproductions, or
a ranking under identical training and input conditions.

## Completed public subset metrics

Mean scene scores use the official per-scene `score` values on a 0–1 scale.
Driving pass rate uses the official `passed` flag. Every scene, including
zero-score driving failures, contributes to the mean. The saved JSON retains
full precision and all 100 per-scene scores for each run.

| Checkpoint and adapter | Scenes | Mean scene score &uarr; | Driving pass rate &uarr; | Genuine inferences | Failed infrastructure scene attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released UniDriveVLA Stage-3 2B, corrected XYZ | 100 | **0.693689** | **70.00% (70/100)** | 600 | 0 |
| Released DriveMoE H10, corrected XYZ | 100 | **0.475459** | **81.00% (81/100)** | 900 | 0 |
| Released SimScale LTF, framework reference | 100 | 0.906501 | 93.00% (93/100) | 1,000 | 0 |

The LTF reference completed on 2026-10-02. UniDriveVLA uses a 2-second
ground-truth history warmup; LTF uses a 500-millisecond warmup. The table is a
record of completed runs with those settings, not a controlled model ranking.

### Official aggregate diagnostics

Offroad, at-fault collision, and lateral corridor exit are displayed as
percentages of scenes. Failure categories can overlap. Progress retains the
official `progress_rel` definition and is not driving pass rate.

| Run | Mean progress_rel &uarr; | Mean distance travelled (m) | Offroad &darr; | At-fault collision &darr; | Lateral corridor exit &darr; | Zero-score scenes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UniDriveVLA, corrected XYZ | 0.957093 | 28.767220 | 25.00% | 2.00% | 9.00% | 30 |
| DriveMoE H10, corrected XYZ | 0.556160 | 12.555126 | 16.00% | 0.00% | 3.00% | 19 |
| LTF reference | 0.855388 | 27.362223 | 3.00% | 0.00% | 4.00% | 7 |

A driving pass does not require full progress. The official progress component
is `min(clamp(progress_clipped_rel, 0, 1) / 0.8, 1)`, with a short-ground-truth
distance override below 5 metres. Offroad, at-fault collision, or lateral
corridor exit fails the driving checks and makes the scene score zero. This
explains how DriveMoE's 81% driving pass rate coexists with a 0.475459 mean
scene score. The score and pass rate must not be interchanged.

## Evaluation configuration

The renderer, controller, and scorer use the original AlpaSim configuration
at upstream commit `20235345d7ea9eed5d5156099cf219cd35b2e4dc`. These are
native closed-loop runs, with isolated driver and official environments:
driver NumPy 1.26.4 / OpenCV 4.9, official NumPy 2.2.6, and `uv --no-sync`.
No model was trained for these evaluation runs.

| Model | Released checkpoint | Input and forecast protocol |
| --- | --- | --- |
| UniDriveVLA | `UniDriveVLA_Stage3_Nuscenes_2B.pt`, with the released Stage-1 VLM, OccVAE, and three anchors | `unidrivevla-history-warmup-v1`; 2 s ground-truth history warmup; native prediction uses predicted ego status |
| DriveMoE | `DriveMoE_base_bf16.pt` | `drivemoe-dense-history-v1`; H10 / cond5, original eight statistics, FP32 with AMP off; omit the current point and retain nine future points at 0.1–0.9 s |
| LTF | `ltf_sim_navtest.ckpt` | Released SimScale Latent TransFuser inference; 500 ms warmup; eight trajectory poses at 0.5 s intervals |

UniDriveVLA inference excludes future targets and offline dataset ego status.
DriveMoE's native H10 forecast is retained without stretching it to H20.
DriveMoE uses 100 ms images and 50 ms poses; rig-origin IMU inputs do not
reproduce the training sensor mounting offset. Camera/domain equivalence and
route-to-command adaptation are not fully proven. These limits remain even
when checkpoint loading and runtime audits pass.

## Historical runs with the old coordinate defect

The four completed runs below used an adapter that discarded world-route
height before applying the full inverse ego pose. Their original measurements
are preserved, but **they are not corrected-adapter performance results**.
The local checkpoints differ from the released checkpoints; local DriveMoE
is H20 while released DriveMoE is H10.

| Historical checkpoint | Scenes | Mean scene score | Driving passes | Genuine inferences | Failed infrastructure scene attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Locally trained UniDriveVLA Stage 2 | 100 | 0.721642 | 73/100 | 600 | 1 |
| Released UniDriveVLA Stage 3, old adapter | 100 | 0.693821 | 70/100 | 600 | 0 |
| Locally trained DriveMoE Stage 2 H20 | 100 | 0.574853 | 59/100 | 900 | 0 |
| Released DriveMoE H10, old adapter | 100 | 0.482795 | 81/100 | 900 | 0 |

The locally trained AlpaSim checkpoint identities are recorded separately in
the evidence JSON. They must not be replaced by the identities of newer
nuScenes or Bench2Drive experiments on the other result pages.

Historical per-frame XYZ and poses were not logged, so the defect's numerical
effect on those scores cannot be recovered. All 1,500 logged routes in the
corrected released runs are planar and show zero numerical difference from
the old flattening calculation. Synthetic tilted-pose checks demonstrated the
defect and the repair, but the small rerun score differences cannot be
causally attributed to that repair. Four DriveMoE scenes switch pass/fail with
no net pass-count change. There is no controlled seed ablation or confidence
interval.

## Artifact identity and independent audit

| Artifact | SHA-256 |
| --- | --- |
| Released UniDriveVLA Stage-3 checkpoint | `3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db` |
| Released DriveMoE H10 checkpoint | `af97a1d8f415240320d9f0ac0f8a57cb15ba065cce5d8fbb41f2a90d8f6d6d4f` |
| Released LTF checkpoint | `9c1a17651bb2cd8e2edf006ea45634432c38554a8f44e0714f64d11ea31f2c69` |
| Corrected UniDriveVLA official summary | `b1882a9702f0feb570ca99ecb460537543dad6329f742007445b9041ba375a03` |
| Corrected DriveMoE official summary | `88570e997535ee8a7fc5e210857bbb685f84625fdd70c49ba7c2ecb33c7c3e7c` |
| LTF official summary | `95ad98ab16932d816c78074f3b2e245a982e4dc0090add9f7549a4fe4be37284` |
| Corrected released-run final acceptance receipt | `5130e811ce5522225fcd74ec18890e5fbdcf35a194b2d788eb7c6a77e6b8b025` |

The corrected released-run audits checked the complete assets, source,
weights, causal inputs, XYZ transforms, raw outputs, and official aggregates.
Each model audit checked 1,900 raw-file entries and 606 recorded process
groups. A separate whole-task process audit confirmed all task processes had
exited and the selected GPU had no compute process. Complete original audit
and summary files were collected with size and SHA-256 verification.

The public evidence export independently reproduces the same 100 scene IDs,
scores, pass flags, counts, and means from all seven completed summaries.
It retains the original file sizes and hashes, selected aggregate metrics,
per-scene score components, checkpoint identities, and accepted inference
counters. It is a derived public export, not a byte-identical copy of private
runtime receipts.

Infrastructure faults remain separate from driving failures. The corrected
100-scene model batches have zero infrastructure failures. The earlier local
UniDriveVLA batch retains one failed infrastructure attempt; seven historical
onboarding diagnoses, one later packaging fault, and one released-UniDriveVLA
onboarding fault are recorded separately. Successful publication or CI does
not erase these failures or certify the full evaluation.

## Full 1,485-scene evaluation status

As of this publication, **no accepted full-1,485 result is available for either
model**. The last complete progress observation, at **2026-10-06 02:05 Beijing
time**, recorded 300 accepted UniDriveVLA scenes / 1,800 genuine calls and
267 accepted DriveMoE scenes / 2,403 genuine calls, with 399 available scenes.
Those counts each include adoption of the completed 100-scene corrected run.
They are historical progress, not a current remote-state check or a completed
benchmark score.

The full evaluation has separately retained one UniDriveVLA infrastructure
failure, zero DriveMoE infrastructure failures, and one historical CPU asset
extraction failure. Subsequent transport/readback faults do not count as model
driving failures. Remote connectivity is unresolved; final aggregates,
full-coverage audits, complete evidence collection, and final acceptance are
pending. This publication does not supply a full-evaluation mean or pass rate.

## Public sources

- [Pinned official AlpaSim source](https://github.com/NVlabs/alpasim/tree/20235345d7ea9eed5d5156099cf219cd35b2e4dc)
- [Pinned nuPlan starter kit](https://github.com/NVlabs/alpasim/blob/20235345d7ea9eed5d5156099cf219cd35b2e4dc/e2e_challenge/starter_kit/README.md)
- [Official UniDriveVLA repository](https://github.com/xiaomi-research/unidrivevla)
- [Official DriveMoE repository](https://github.com/Thinklab-SJTU/DriveMoE)
- [Exact subset metrics, per-scene scores, hashes, and audit limits](evidence/alpasim_results.json)

Raw datasets, checkpoints, predictions, caches, simulator logs, credentials,
machine addresses, and private filesystem paths are excluded from this public
record.
