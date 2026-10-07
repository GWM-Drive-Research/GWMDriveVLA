# RSVLA results

Last verified: 2026-10-07.

This page records the latest accepted **final-checkpoint** RSVLA feed-forward
Qwen3.5-0.8B results in CWMDriveVLA: public nuScenes open-loop planning and
public Bench2Drive open-loop and closed-loop evaluation. These are **two
separately trained checkpoints**, not one policy evaluated on both datasets.
Intermediate checkpoints, smoke runs, zero-shot transfers, training-time
losses, and loss-ablation checkpoints are excluded.

## Headline result

The final **100,000-update nuScenes checkpoint** achieves **0.582720 m mean
L2 / 0.240442% mean box collision** under ST-P3 and **1.137753 m / 0.631334%**
under UniAD, covering all **6,019 validation samples** with corrected
prediction-to-benchmark alignment.

The final **20-epoch / 60,800-update Bench2Drive checkpoint** achieves
**DS 14.2404 / strict SR 0.00%** on all **220 official routes**. Execution and
evidence audits passed, but driving performance remains poor. Complete
evaluation is not a claim of acceptable driving quality or paper reproduction.

## Independent nuScenes open-loop planning

The final native predictions were generated on 2026-10-03. The accepted
2026-10-05 rescoring corrects the LiDAR sensor-origin transform and aligns the
native trajectory to actual future keyframe timestamps. It reuses the same
checkpoint and saved native actions: no retraining or new model inference was
performed for that correction. Future ego poses or target coordinates are not
used to construct predictions.

L2 values are in metres; collision values below are **percentages**, not raw
ratios. ST-P3 uses horizon-averaged errors; UniAD uses endpoint errors. Box
collision and center-point collision are distinct metrics. The two protocol
rows must not be merged into a single score.

| Protocol | Samples | L2 at 1 / 2 / 3 s, mean (m) &darr; | Box collision at 1 / 2 / 3 s, mean (%) &darr; |
| --- | ---: | --- | --- |
| ST-P3 | 6,019 | 0.247948 / 0.549032 / 0.951179, **0.582720** | 0.033228 / 0.170294 / 0.517805, **0.240442** |
| UniAD | 6,019 | 0.356000 / 1.041677 / 2.015582, **1.137753** | 0.000000 / 0.382123 / 1.511879, **0.631334** |

The corrected adapter audit verified 6,019 unique tokens, finite native
64-step actions at 0.1 s, and reconstruction of saved native trajectories to
within 0.0000228882 m before conversion. The original full-inference and
scoring phases recorded numeric exit codes of zero. Only the corrected
final-checkpoint metrics are tabulated here; superseded alignment results are
not mixed into this record.

## Bench2Drive open-loop planning

This evaluates the final 60,800-update checkpoint on **5,291 unique held-out
windows** from the public-data adaptation split. Predictions contain 64
future points at 0.1 s. ADE averages displacement over the 6.4 s trajectory;
FDE uses its last point. The remaining L2 columns are endpoint errors at the
stated horizons. All errors are in metres and lower is better.

| Samples | ADE at 6.4 s &darr; | FDE at 6.4 s &darr; | L2 at 1 s &darr; | L2 at 3 s &darr; | L2 at 6 s &darr; |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5,291 | 2.628617 | 7.592012 | 0.269488 | 1.718036 | 6.682762 |

These held-out windows are not the official 220 closed-loop routes, a
nuScenes protocol, or the authors' private PD/Thoru evaluation population.

## Bench2Drive closed-loop

The same final Bench2Drive checkpoint completed the official 220-route
evaluation, independently accepted on **2026-10-05**. Training used eight H20
GPUs; this accepted closed-loop evaluation used **six route workers** on an
eight-H20 node, with separate model/render-device selection and RPC, streaming,
secondary, and Traffic Manager ports. It is not an eight-worker L20 result.

| Routes | DS &uarr; | Strict SR &uarr; | Capability mean &uarr; | Efficiency (%) &uarr; | Smoothness &uarr; |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 220 / 220 | **14.2404** | **0.00%** | **4.210526%** | **120.642607** | **38.094014%** |

Efficiency is defined for **215/220 routes (97.727273% coverage)**; five
values are unavailable and are not filled with zero. This does not mean five
route outcomes are missing. Efficiency alone is not a safe-driving measure.

### Capability breakdown

| Merging &uarr; | Overtaking &uarr; | Emergency brake &uarr; | Give way &uarr; | Traffic signs &uarr; | Mean &uarr; |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00% | 0.00% | 0.00% | 0.00% | 21.052632% | 4.210526% |

### Route outcomes and protocol limits

| Recorded route status | Count |
| --- | ---: |
| Completed | 26 |
| Failed: blocked | 65 |
| Failed: deviated from route | 40 |
| Failed: tick count exceeded 4,000 | 89 |
| **Total** | **220** |

All 26 `Completed` routes have disqualifying infractions, so strict success
is **0/220**, not 26/220. All driving failures remain in the evaluation.

This is a **resumed, mixed-runtime evaluation**, not a fresh uniform run:
21 route records precede a native CARLA compass guard, 190 were evaluated
with that guard, and the last nine followed recovery from a global wall-clock
deadline. Prior records were retained as exact ordered prefixes. The recovery
changed the orchestration deadline from 48 to 72 hours, not the 4,000-tick
route rule, route assignments, model, or scorer. These qualifications matter
when comparing against other models or paper results.

Independent checks verified the exact 220 unique official route IDs, six
completed shards with counts 37/37/37/37/36/36, numeric evaluation exit zero,
and exact recomputation of all 14 saved metric fields. A separate formula
check confirmed DS and strict success. Runtime cleanup was also verified.

## Framework training record

Both experiments start from the original Qwen3.5-0.8B backbone and use one
supervised stage, the native RSVLA action head/loss, eight H20 training ranks,
per-GPU batch 4, accumulation 1, and global batch 32. They are public-data
adaptations, **not online closed-loop/RL training** or reproduction of the
private PD/Thoru training recipe.

| Final checkpoint | Training budget | Training input | Independent evaluation |
| --- | --- | --- | --- |
| nuScenes | 100,000 optimizer updates | 14,801 accepted training windows from the official train split | All 6,019 official val samples, ST-P3 and UniAD |
| Bench2Drive | 20 loader epochs / 60,800 optimizer updates | Filtered public Bench2Drive windows; disjoint train/held-out route split | 5,291 held-out windows and 220 official closed-loop routes |

Data preparation excludes incomplete temporal windows and invalid native
action-codec cases, rather than padding labels. Each checkpoint uses its own
training-only action normalization, shared with its evaluation decoder. The
six-camera public input differs from the archived seven-camera private recipe.
Thus these results do not establish the original paper's scores, training-data
coverage, or complete training-recipe equivalence.

## Final artifact identity and audit

| Artifact | SHA-256 |
| --- | --- |
| nuScenes final 100,000-update checkpoint | `9a612fd93cffc2886d6ef7a85ce1f455b139e12c981f90ef3b6397ae09399c1a` |
| nuScenes native predictions | `785f2b8f6a5bd30ebac18d834af821eef6c47e535122753b320890f042611ea6` |
| nuScenes corrected metrics | `5041e92f81c045e2a33e44264f936b8d21d295cffe416ceadaa107479a40dc59` |
| Bench2Drive final 60,800-update checkpoint | `103476f10533bf9e6935d1c104e506ebe4a3413e696cfda360ebc9edfb8e5da4` |
| Bench2Drive full closed-loop predictions | `d0bd82aa8bece8cb0a4651aec6cb04e777adfe22aff8d99dc9d53366ff2b3707` |
| Bench2Drive full closed-loop metrics | `15d1ff3c997417f2a3164620debed599709c8ac11401069adada0e363ab61268` |

Both final checkpoints contain 1,431 model tensors and are 12,195,790,595
bytes. The nuScenes preflight verified 4,483 finite checkpoint tensors,
optimizer step 100,000, eight replay states, and exact model/normalization
metadata. Bench2Drive completion checks independently verified all eight
ranks' contiguous 60,800 finite optimizer updates, finite model/optimizer
tensors, and strict final-checkpoint loading. Bench2Drive gradient-norm logs
are unavailable; no gradient-norm audit is claimed.

The 2026-10-07 verification reviews saved final metrics and acceptance
evidence; it does not represent a new training, inference, or scoring run.
Repeat-seed trials and confidence intervals are not available.

## Sources

- [Framework RSVLA integration and native recipe scope](../rsvla_integration.md)
- [Exact final metrics, checkpoint identities, and audit qualifications](evidence/rsvla_results.json)

Raw datasets, checkpoints, predictions, caches, machine addresses, and private
filesystem paths are excluded from this public record.
