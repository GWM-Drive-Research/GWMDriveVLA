# CVPR 2027 research and experiment plan

> Historical plan (2026-09-14), retained for provenance. For the current
> evidence and paper structure, read the [2026-10-07 paper framework](research/PAPER_FRAMEWORK.md)
> and [results/conclusions overview](results/RESEARCH_RESULTS_SUMMARY.md).
> The integration and running-job statuses below are not current; proposed methods
> are not validated contributions. Recheck official submission dates before acting.

Updated: 2026-09-14. This is a proposed research plan, not a claim of novelty,
completed experiments or acceptance readiness.

For concrete assignments, two-week deliverables and run budgets, see the
[execution and collaboration plan](CVPR2027_EXECUTION_PLAN.md) (Chinese).

## Objective and time budget

Use the unified framework to establish an actionable scientific finding and a
tested method, rather than treating six integrations as the paper contribution.
OpenStereo combines a common implementation, systematic ablations and a strong
baseline derived from those analyses; the toolkit alone is not its full story.
See the [OpenStereo paper](https://arxiv.org/abs/2312.00343).

The [official CVPR 2027 dates](https://cvpr.thecvf.com/Conferences/2027/Dates),
checked on 2026-09-14, list registration on November 10, paper submission on
November 16, and supplementary materials on November 23, all 2026 AoE.
Plan against the paper deadline, not the June 2027 conference. Recheck official
requirements before registration; this schedule does not guarantee acceptance.

## Evidence currently available

| Component | Evidence | Still missing |
|---|---|---|
| Unified framework | Shared Dataset/Processor/Model/Trainer, protocol-specific evaluation and run manifests exist | Exact stochastic resume, full asset lineage and automated paper-table audits |
| AutoVLA / OpenDriveVLA | Team-reported nuScenes/NAVSIM evaluations in earlier progress reports | Collect immutable run artifacts, weight hashes and official split coverage before paper claims |
| UniDriveVLA / DriveMoE | Team-reported open-loop results close to their paper numbers; UniDriveVLA closed-loop running | Independently inspect full logs, failed routes and metric denominators; do not call ongoing jobs complete |
| ReCogDrive | Released 2B weights verified, two real predictions; two real IL updates plus fresh-process state restoration and two more updates ([record](experiments/2026-09-14-recogdrive-il-resume.md)) | Upstream parity, audited train/dev selection, representative short training and PDMS |
| MindDrive | Candidate source-contained adapter and local interface tests | Dedicated CUDA/native-operator environment and released-weight/control parity |

Do not merge these evidence levels into "six methods reproduced". A team
summary or screenshot is useful progress information, not an auditable run.
The September 6 ReCogDrive download later failed near 1.35 GB of VLM data.
After fixing the transport-response handling, both files completed size/SHA256
verification on September 14, followed by two real predictions. These staged
checks must remain separate from full benchmark reproduction claims.
The [September 14 readiness check](experiments/2026-09-14-research-readiness.md)
adds 99 server regression passes and two successfully prepared training samples
using official navtrain tokens. It does not establish full training-asset
coverage or a completed optimization run.

## Recommended research question

Working hypothesis, to be tested rather than assumed:

> Some driving VLA models may remain competitive on average trajectory error
> while reacting poorly to stale or degraded visual information. Can an
> inference-available estimate of observation reliability improve planning
> robustness without sacrificing clean performance or increasing latency too much?

Start with a diagnosis. A drop under a synthetic perturbation does not by itself
prove causal shortcut learning or establish a publishable contribution.
Review related work on temporal fusion, uncertainty, modality robustness and
expert gating before describing the method as new. ReCogDrive reasoning/planning
and DriveMoE routing are especially relevant overlap risks.

Suggested minimal method, only if the diagnosis supports it: a lightweight
observation-reliability estimator and reliability-conditioned fusion in one
existing planner. Start with a frozen VLM and the released planner IL loss.
Do not rewrite every model, change all losses, or introduce a large new backbone
before establishing the hypothesis. Keep experimental changes model-local;
do not modify the interns' AutoVLA package or add a central model registry.

Predicted reliability may use only inference-available information. Ground-truth
future trajectories, collision labels and future sensor frames cannot enter the
deployed model. An oracle-quality experiment may be reported separately as an
upper bound, never as the proposed method.

### Initial related-work screen

Primary-paper abstracts checked on September 14 already reveal substantial
overlap. This is an initial exclusion screen, not a completed literature review
or independent verification of these papers' experimental claims.

| Work | Existing scope relevant to this plan | Consequence for our proposal |
|---|---|---|
| [Lost in Fog](https://arxiv.org/abs/2605.21446v2), May/June 2026 | Sensor perturbations in a driving VLA and association between reasoning consistency and trajectory reliability | Neither corrupted-image evaluation nor reasoning consistency alone is a new claim |
| [Think at 5 Hz, Act at 20 Hz](https://arxiv.org/abs/2607.15621v1), July 2026 | Frozen VLM cache, current-frame action expert and randomized cache-staleness training for driving | A fast-slow planner or stale-cache augmentation alone is already covered |
| [ReasonBreak](https://arxiv.org/abs/2605.29114v1), May 2026 | Textual perturbations and reasoning/trajectory safety evaluation in driving VLAs | Language robustness and reasoning-action mismatch require explicit differentiation |
| [StableVLA](https://arxiv.org/abs/2605.18287v1), May 2026 | Lightweight information-bottleneck adapter for visual robustness in VLA | Adding a small noise-filtering adapter alone is not sufficient; its benchmark numbers are not driving PDMS comparisons |

Before G5, read the full nearest papers, inspect released implementations, and
write a one-page difference table: intervention, inference-time information,
training supervision, architecture, task and closest equal-budget control.
Include applicable existing staleness-training or robustness-adapter controls,
not just our own disabled-module ablations. If no substantive difference remains,
change the research question. Six model wrappers do not resolve this overlap.

## Benchmark boundaries

| Route | Intended use | Comparison boundary |
|---|---|---|
| NAVSIM v1 | Primary diagnosis/method experiment if licensed train logs and matched assets are available | Same official split/token set, 4 s horizon, 0.5 s interval, coordinate convention, metric cache and PDMS implementation |
| nuScenes | Cross-model reproduction and a secondary transfer check where the native model supports it | ST-P3 and UniAD protocols remain separate; pin masks, collision implementation and time-horizon averaging |
| Bench2Drive | Reactive closed-loop evidence once the existing runner is stable | Same CARLA version, routes, repetitions, sensor budgets, controller and traffic/scenario seeds |

NAVSIM's non-reactive simulation PDMS is not interchangeable with CARLA reactive
closed-loop driving, and neither is a synonym for nuScenes open-loop L2.
Do not force a model into an unsupported benchmark to make a dense table.
Report native sensor/input differences explicitly; cross-model rankings are
descriptive, while a within-model ablation holds those differences fixed.

## Staged experiment matrix

| Stage | Experiment | Fixed variables | Acceptance / stop gate |
|---|---|---|---|
| G0 | Asset and split audit | Source commits, checkpoint revisions/hashes, licenses, official train/val/test definitions | Missing train split or unavailable released weights is a blocker, not a random-weight replacement |
| G1 | Two real prediction samples per new adapter | Actual images, official weights, batch 1, seed, precision, coordinates | Finite canonical outputs, no target leakage, no ignored checkpoint mismatches |
| G2 | 100-token upstream versus wrapper parity | Same tokens/order, weights, preprocessing, sampler, seeds and backend | Predeclare model-specific numeric tolerance and compare native inputs and decoded outputs; diagnose mismatches before full runs |
| G3 | Official full baseline | No smoke limits, complete expected tokens/routes, fixed metric implementation | Save failure counts and denominators; retry failures or mark the result incomplete, never silently drop them |
| G4 | Diagnosis on a development split | Same model/weights, sensor count, compute and metric settings | Test one intervention at a time; continue only with a repeatable, practically relevant pattern |
| G5 | Minimal method and ablations | Same train split, steps, optimizer, loss, seed policy and data budget | Improvement must survive controls, show bounded clean-performance cost and satisfy the measured compute budget |
| G6 | Held-out confirmation and transfer | Freeze hyperparameters before final evaluation | Full primary benchmark, scenario breakdowns, multi-seed variation and a supported secondary setting |

Allocate a development split from training data, separated by log/scene to avoid
adjacent-frame leakage. Do not tune on navtest or final Bench2Drive routes.
If only test data is available, continue engineering/parity validation but do
not start hyperparameter search or call it a clean method evaluation.

Diagnosis candidates, after verifying their meaning for each model:

1. Clean input at the official observation timing.
2. Front-camera delay using earlier frames from the same scene, for example
   0.5 s and 1.0 s when available. Preserve the prediction anchor and targets;
   reject scene-boundary cases and record the common valid token intersection.
3. Controlled image degradation with fixed severity and perturbation seed.
4. Observation-only state/history perturbation under an explicit noise model;
   preserve coordinate consistency. Treat this separately from image delay.
5. Semantically equivalent language paraphrases only for models that actually
   consume free text. Do not replace navigation intent while retaining the old
   target trajectory and then interpret increased L2 as model failure.

Missing modality is not the same as replacing it with zero-valued tensors.
Unsupported inputs should remain unsupported; no silent padding, dummy history
or other-model feature caches. Every ablation must include a clean-input control.

## Minimum method ablations

Use a small pilot first; freeze the final ablation list before looking at final
test scores. Suggested controls:

- Released baseline and an equal-step fine-tuning baseline.
- Parameter/compute-matched learned fusion without a reliability objective.
- Constant gate, reliability branch disabled, and proposed full method.
- Predicted reliability versus a clearly labeled oracle upper bound.
- Clean and degraded observations at matched severity and token coverage.
- At least three seeds for the shortlisted baseline/method under fixed topology;
  retain per-seed numbers, not only the best checkpoint.

Primary metric and acceptable clean-performance/latency regression must be set
from the development pilot before final testing. Report PDMS components, route
completion/failure where applicable, and failure cases in addition to averages.
Use paired resampling at independent log/scene/route level, not thousands of
correlated frames as independent trials. Missing/failed samples must not improve
the reported mean by changing the denominator.

Measure end-to-end inference latency and peak GPU memory with fixed precision,
batch size, warmup and synchronization. For cached VLM/UniAD features, report
cache extraction cost separately and do not present planner-only latency as
end-to-end latency. Include training compute for the proposed method and controls.

## Schedule and responsibilities

Proposed assignments for the lead to confirm, not claims of new work already done:

| Window | Lead: Pinhan | Qian | Ruijie | Exit artifact |
|---|---|---|---|---|
| Sep 14-20 | Freeze research question, asset inventory and ReCogDrive G1/G2 | Consolidate open-loop raw artifacts and training smoke | Stabilize closed-loop failures and preserve route logs | Two audited baselines and explicit remaining blockers |
| Sep 21-27 | Run a small diagnostic matrix and review overlapping literature | Verify training/dev split and comparable metric settings | Diagnose scenario-level failures on existing closed-loop outputs | A reproducible finding or a written no-go decision |
| Sep 28-Oct 11 | Implement one minimal method, with unchanged native baseline | Run equal-budget controls and training repeats | Prepare held-out closed-loop confirmation when compatible | Development improvement across repeated seeds, with clean/compute costs |
| Oct 12-25 | Freeze method and paper claim | Full primary benchmark and ablations | Supported secondary/closed-loop evidence | Complete result tables with manifests and failure accounting |
| Oct 26-Nov 8 | Draft narrative, figures, limitations and reproducibility appendix | Independent rerun and artifact audit | Qualitative cases and simulator/config audit | Results freeze and internal review |
| Nov 9-16 | Registration, author confirmation and paper submission | Recheck tables against immutable outputs | Recheck reported scope and limitations | Submitted main paper; supplement planned separately |

Stop or narrow scope if G2 fails, training assets are unavailable, the diagnostic
pattern is unstable, or gains disappear under equal-budget controls. If there
is no supported finding by September 27, spend the next week choosing a new
question rather than adding another integration. If the method has no credible
signal by October 11, reassess the venue/timeline or a genuinely distinctive
benchmark contribution; do not relabel routine integration as novelty.

## Run acceptance checklist

- Code commit plus dirty-state disclosure, all YAMLs and effective merged config.
- Model/native-source revisions, every loaded asset hash and license constraints.
- Train/dev/test identity, ordered sample IDs and a content hash of the token set.
- Executed seed policy, world size, batch/worker count, precision and backend settings.
- Prediction records with explicit coordinate/time conventions; no GT contamination.
- Metric protocol/version, masks, cache identity, sample/route coverage and failures.
- Optimization recipe, budgets, checkpoints, per-seed results and measured compute.
- A status label: interface-tested, real-prediction-tested, parity-passed, or reproduced.

The current `run_manifest.json` is useful but not sufficient for every item:
official `MODEL` assets can be directories or relative paths and are not all
automatically hashed; explicit ordered-token fingerprints and exact stochastic
resume remain follow-up engineering tasks. Do not infer evidence from an
unexecuted YAML field or a successful toy test.
