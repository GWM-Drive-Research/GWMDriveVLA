# v2 six-model migration acceptance, 2026-09-16

## Scope and source

This is an integration/engineering gate, not a six-model paper-reproduction
certificate. The existing adapters and experiment tooling were migrated onto
v2, rather than replacing v2 with an older feature branch.

| Input | Pinned revision |
|---|---|
| v2 baseline | `a3b809afcd7acaa43ed1bbceb3a40fc77ffda988` |
| ReCogDrive/MindDrive integration | `0461527492780738d1d9b233b3201394b91cc3fe` |
| Reproducible experiments, including that integration | `e5a79e1bcec29ff6d7983bf6dbb985061bd938db` |
| Additional readiness fixes inspected | `27f8d2f08ee90b5a24abf32a8cb4e3c8e5f0fe10` |

The four existing model packages, shared `BaseTrainer`, and official training
sampler implementations are unchanged from v2. ReCogDrive and MindDrive model
packages match the experiments branch. No root `third_party` checkout is used
to supply their model implementation. Native source whitespace was retained;
lint/format checks target framework-maintained code, not bulk upstream rewrites.

Three textual merge conflicts were resolved in the DataLoader builder, public
training entry, and checkpoint-compatibility tests. Semantic regression tests
then exposed and verified these repairs:

- Training seed priority is `--seed`, then `RUN.SEED`, then v2 default `42`.
  Invalid seeds fail before claiming an output directory.
- Explicit `DATALOADER.SAMPLER_SEED` wins for ordinary, same-prompt, and temporal
  samplers. Single-process shuffle has a separate sampler generator; worker
  generators retain the rank-offset process seed. The manifest records the
  effective sampler seed, not an inferred value that disagrees with execution.
- A plain closed-loop driving status `Failed` is terminal driving evidence,
  not an infrastructure error to retry.
- `RESUME=false` rejects existing results, progress, failure, recovery and
  CARLA-log files belonging to that worker, without touching prior evidence or
  rejecting sibling workers. This guard is checked before writing a new failure
  marker. No live CARLA routes were executed during this migration.

An independent read-only review found the single-process seed and incomplete
worker-state guards. Both were reproduced with failing tests, repaired, and
rechecked independently: 73 tests passed, no remaining findings in that scope.

## Executed checks

| Check | Observed result |
|---|---|
| Linux full suite, Torch 2.8 | **1106 passed, 5 skipped**, exit 0 |
| Linux CPU CI selection and JUnit no-skip gate | **217 passed**, zero skips/failures/errors |
| ReCogDrive/MindDrive/checkpoint tests in the relocated ReCogDrive environment | **59 passed**, zero skips |
| DriveMoE real-RNG optional tests in its existing environment | **2 passed** |
| OpenDriveVLA map compatibility in its existing environment | **2 passed** |
| UniDriveVLA native-runtime tests in its existing environment | **32 passed** |
| Local Windows conda `py2.3`, complete suite | **1087 passed, 18 failed, 6 skipped** |
| Local new-adapter/checkpoint/train-safety subset | **68 passed, 2 skipped** |
| Local final public-entry tests | **25 passed** |
| Local documentation/config contracts | **8 passed** |
| Shared-layer Ruff and CI-scoped Black | passed |
| Isolated wheel build, resource inspection and six installed entry imports | passed |

The Linux full-suite skips require model-specific map/TensorFlow/MMCV/ReCogDrive
dependencies. Those checks were subsequently exercised in the dedicated
environments above. This is not an instruction to combine incompatible model
dependencies into the shared test environment.

The 18 local failures are not relabeled as passes: 17 are the previously
observed missing Windows POSIX/bash support or old Torch safe-global API; the
new source-audit symlink test additionally needs a Windows privilege unavailable
here. The same suite passed on Linux. The local CI selection also hit that
symlink privilege limit; Linux is the CI target.

The first non-isolated wheel attempt used the old local setuptools and produced
an invalid `UNKNOWN` package. It was rejected. Retrying with the build dependencies
declared in `pyproject.toml` produced `cwmdrivevla_clean-0.1.0-py3-none-any.whl`
(5,084,838 bytes), containing 1,397 files, the new experiment YAMLs/notices and
11 MindDrive native headers. Installing that wheel into an isolated target
resolved all six model entries. This does not build MindDrive CUDA operators.

## Real-asset GPU checks

All model execution ran as the ordinary development account, not root, on
available H20 devices with bounded timeouts. Other users' jobs were not stopped.

| Model | Executed boundary | Result |
|---|---|---|
| AutoVLA | released weights, one NAVSIM input | finite `[10,3]` trajectory and native language output |
| DriveMoE | released weights, one Bench2Drive window | finite `[10,2]` actions/trajectory and both router classes |
| OpenDriveVLA | released weights, cached-feature diagnostic, one optimizer update | finite loss `0.46531417965888977`, gradient norm `5.255908966064453` |
| UniDriveVLA | released nuScenes weights, one frame | finite planning/detection/map/motion tensor outputs |
| ReCogDrive | released 2B VLM/planner, two real NAVSIM inputs through `tools/eval.py` | two finite `[8,3]` predictions |
| ReCogDrive | frozen VLM, native planner IL, two updates and fresh-process resume for two more | completed; model/optimizer/scheduler/scaler/step restored; VLM unchanged |
| ReCogDrive | real training split through public `tools/train.py`, one update | completed, seed `0`, finite loss `1.373188` |
| MindDrive | interface, packing, checkpoint policy and temporal/reset tests only | CPU contracts passed; full CUDA/official-weight forward **not run** |

OpenDriveVLA's update is a diagnostic on a validation fixture, not an experiment
training run, held-out score, or a new trained checkpoint. These four-model
checks establish migration smoke behavior only, not new official numerical
parity or benchmark metrics.

UniDriveVLA first failed because a clean Git source archive intentionally has
no machine-specific compiled operator. The already-working v2 operator was
copied into the candidate's corresponding native directory and its SHA256
verified as `471564b41fac5bf21b9b334c4fb5af218b7c50945d090ffeee683c4dbbb9561c`.
The rerun passed; no UniDriveVLA Python/model logic was changed.

ReCogDrive inference used fixed tokens `c600bf33d70453c4` and
`6ce25b12331255c3` from the previously documented feasibility log. This is not
the official full navtest filter. IL used the two official navtrain tokens and
10-frame eligibility described in [the original IL gate](2026-09-14-recogdrive-il-resume.md).
The two training invocations had mean losses `1.3358309864997864` and
`1.9629155397415161`, with approximately 7.03 GiB peak Torch allocation.
Four stochastic updates do not establish convergence. Resume restores saved
training state, not an exact uninterrupted RNG/sampler trajectory.

## Development-machine assets and evidence

Under `/file_system/goosefsx/whu/users/qian.zhou/code/`:

```text
GWMDriveVLAv2/                 framework destination
  .acceptance/                retained commands, logs, snapshots and manifests
model_assets/recogdrive/       released planner and complete VLM directory
model_assets/recogdrive-deps/  copied NAVSIM/nuPlan runtime sources
model_envs/recogdrive/         relocated Python 3.10.20 environment
```

Root was used only for the authorized asset/environment transfer. Source
directories were not edited. Destination ownership is `qian.zhou`; private
editable source links were replaced with paths owned by this account. Torch
is `2.4.1+cu121`, Transformers `4.45.2`, diffusers `0.32.2`; the native eager
attention fallback was used. `pip check` still reports unused inherited
DeepSpeed/mmsegmentation dependencies (`pynvml`, `mmcls`, `prettytable`), so this
environment is a verified ReCogDrive smoke environment, not an all-features
dependency lock. Failed offline-clone artifacts were retained separately.

Transferred weight SHA256 values matched the recorded releases:

- Planner: `4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443`.
- VLM: `79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c`.

No MindDrive checkpoint or dedicated environment was found in the checked
source locations. Its copied source is still an inference candidate; canonical
IL/PPO, full CUDA forward and a CARLA controller were not newly implemented.

The full-suite runtime snapshot has Git tree
`f32f8ff6fc15f742f26511fe7b209cc663bfd3b0` and archive SHA256
`8dff8b4bb74cae00cae4d60db8e11c91168147e7b8ae9f0f39c0961f6f6c9b7d`.
Subsequent edits are user documentation only. Deployment compares source files
against the retained baseline before extraction and verifies every deployed
regular file against its final Git archive. Logs, weight files, local overrides,
conda environments and generated checkpoints are not committed.

Evidence in `.acceptance/` includes `six-model-full-server-c.{log,xml}`,
`six-model-ci-server.{log,xml}`, `new-models-recog-env.{log,xml}`,
the four `six-*-inference*.json` / `six-opendrivevla-training.json` reports,
and the `recogdrive-infer-20260916`, `recogdrive-il-step2-20260916`,
`recogdrive-il-resume4-20260916`, `recogdrive-public-train-20260916`
directories. The public train/eval entrypoints and model guides contain the
reusable commands; machine-specific overrides remain in `.acceptance/`.

The migration is retained locally for manual review; this acceptance record
does not authorize a GitHub push or assert complete six-model reproduction.
