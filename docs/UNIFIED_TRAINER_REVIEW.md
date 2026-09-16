# Unified Trainer review snapshot

This snapshot keeps the shared training lifecycle. It does **not** include the
later experimental, model-specific full-training backends. Publishing this
snapshot does not stop or replace an existing experiment.

## Start the architecture review here

1. `tools/train.py`: validate the training split and fresh output directory,
   construct the data loader and trainer, then call `trainer.train()`.
2. `cwmdrivevla/models/discovery.py`: choose the model's optional Trainer subclass;
   otherwise use the shared Trainer. Model trainers must inherit that base.
3. `cwmdrivevla/engine/trainer.py`: own the common train loop, AMP, gradient
   accumulation/synchronization, optimization, progress and checkpoint lifecycle.
4. `cwmdrivevla/models/<model>/trainer.py`: retain model-specific policies, rather
   than dispatching another complete training loop.

| Model | Trainer used by this snapshot | Training-loop owner |
| --- | --- | --- |
| AutoVLA | `AutoVLATrainer(BaseTrainer)` | `BaseTrainer.train` |
| OpenDriveVLA | Default `BaseTrainer` | `BaseTrainer.train` |
| DriveMoE | `DriveMoETrainer(BaseTrainer)` | `BaseTrainer.train` |
| UniDriveVLA | `UniDriveVLATrainer(BaseTrainer)` | `BaseTrainer.train` |

There is no `TRAINER.ENGINE=official` dispatch, `training_backends.py`, or
`models/<model>/official_training.py` in this snapshot. Names such as
`official_runtime.py` describe model/configuration integration; they are not a
second training lifecycle selected by the training entry point.

## Included changes

- Common training safety, per-rank progress and atomic periodic checkpoints.
- Cluster training/test launchers and their regression tests.
- Model input/output and open-loop metric fixes.
- Bench2Drive worker supervision, route recovery and simulator lifecycle fixes.

The cluster launcher templates retain their existing machine-specific setup
block. Review `docs/CLUSTER_TRAINING_SCRIPTS.md` before using them elsewhere;
their default Conda/cache/repository paths are not portable installation defaults.
Private asset inventories, datasets, weights, logs and experimental output
directories are not part of this synchronization.

Additional review notes:

- `scripts/test_autovla_navsim.sh` defaults to an untracked local evaluation
  YAML. Supply that file locally or set `TEST_EVAL_CONFIG` explicitly.
- Launcher tests may require the retained cluster-specific Conda installation;
  they are not all machine-independent tests.
- The unused `scripts/lib/run_training.sh` helper still defaults to 100 steps.
  The five model training launchers do not call that helper.

## Validation boundaries

This is an architecture-review snapshot, not a claim that every model's full
official training recipe has been reproduced through the common Trainer.
Experimental results produced by excluded native training backends cannot be
used as evidence of parity for this shared loop. Model-specific sampling,
distributed execution, optimizer update order and full-state resumption still
need direct comparison before claiming official-training equivalence.

## CPU regression audit (2026-09-16)

The full suite was run on an isolated archive of the candidate source with
CUDA disabled. The target branch's original `0d2f393` revision was tested in
the same environment for comparison. No existing training job, Conda package,
or simulator installation was changed.

| Source | Passed | Failed | Skipped | Passed subtests |
| --- | ---: | ---: | ---: | ---: |
| Original target branch (`0d2f393`) | 750 | 2 | 1 | 12 |
| Initial shared-Trainer snapshot (`76b9e91`) | 896 | 11 | 1 | 41 |
| Regression fixes, Python 3.10 / Torch 2.6 CPU | 919 | 0 | 2 | 41 |

The two core-suite skips require optional environments: the real TensorFlow RNG
test and an existing pinned UniDriveVLA MMCV/OpenCV integration test. The TensorFlow
test was additionally run with **real TensorFlow 2.15 and Torch 2.11**, together
with legacy-checkpoint and UniDriveVLA scheduler tests: **29 passed, 0 skipped**.
Both Torch and TensorFlow were explicitly checked to have no visible CUDA device.
No dependencies were installed into the existing environments.

### What was fixed or reconciled

- **Model Trainer extensions are allowed.** DriveMoE/UniDriveVLA keep their
  `_prediction_pass` seed setup. Tests verify inheritance of the shared training
  and checkpoint lifecycle, instead of requiring exactly two subclass methods.
- **The train/test sequencing helper is retained.** Public-tool checks allow
  `tools/train_test_sequence.py`; its execution tests still verify that failed
  training cannot trigger evaluation and that successful evaluation receives
  the newly saved checkpoint.
- **The training fixture now actually selects `train`.** It previously selected
  `val` (not a missing split). The production guard rejecting validation/test
  training remains intact. Once past that guard, the tests exposed a real
  `len(loader)` logging failure for unsized iterables. Logging now reports
  `unknown` without consuming the iterator or blocking training. The failure
  was reproduced before the production fix.
- **Scheduler compatibility checks ignore only logging metadata.** Older/newer
  Torch scheduler states differ in the presence of `verbose`. All other fields
  remain strictly compared; new checks reject drift in LR values, counters and
  unexpected state. The committed UniDriveVLA checkpoint is also checked through
  three subsequent LR updates, plus resume tests with and without `verbose`.
  No training checkpoint or scheduler implementation was rewritten.
- **UniDriveVLA coordinates are converted exactly once.** Clean official
  revision `a93c175af893b35dc16618e659eca4d18bb1ec86` establishes the source
  contract: `nuScenes/tools/data_converter/vad_nuscenes_converter.py` defines
  positive lateral X as right; `qwenvl3_vla_planning_head.py` cumulatively sums
  predicted deltas; the detector forwards those points as `final_planning`.
  The framework's canonical frame is forward/left, so `(x, y) -> (y, -x)` is
  required. The older batching expectation was corrected. New end-to-end tests
  check asymmetric points, native/canonical GT, L2 and point/box collisions in
  both ST-P3 and UniAD protocols. An in-memory mutation omitting the conversion
  makes all four new cases fail; the actual implementation passes.
- **Optional dependencies are explicit.** The real DriveMoE Torch/TF RNG test
  skips only when TensorFlow is absent and passes in the supplementary actual-TF
  environment. Runtime TensorFlow requirements are not bypassed or mocked away.

These CPU results do not establish full-data accuracy, GPU/distributed
correctness, closed-loop simulator success, or official-training equivalence.
