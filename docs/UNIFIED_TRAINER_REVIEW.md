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
| Current shared-Trainer snapshot | 896 | 11 | 1 | 41 |

This is **not a green test suite**. The outstanding failures are exposed for
review, not removed or weakened to obtain a passing report:

- **2 existing checkpoint compatibility failures:** UniDriveVLA scheduler
  dictionaries contain an additional `verbose=False` entry in this test
  environment. Both failures also occur on the original target branch.
- **1 dependency failure:** the new DriveMoE deterministic-inference test
  imports TensorFlow, which is absent from this CPU test environment.
- **3 Trainer-surface contract failures:** existing tests allow exactly the
  optimizer/scheduler methods; current DriveMoE/UniDriveVLA subclasses also
  override `_prediction_pass`. They still inherit the common training loop.
- **2 public-tool contract failures:** existing tests require exactly
  `tools/train.py` and `tools/eval.py`; the snapshot also has the train/test
  sequencing helper `tools/train_test_sequence.py`.
- **2 runner-wiring failures:** older synthetic configurations omit an explicit
  training split, and the current safety guard rejects them.
- **1 UniDriveVLA output-contract failure:** an older batching assertion expects
  unconverted coordinates, while the current adapter converts them to the
  canonical frame. The coordinate convention and test expectations need joint
  review before considering this contract settled.

The synchronization intentionally preserves the current implementation for
architecture review. These CPU results do not establish full-data accuracy,
GPU/distributed correctness, closed-loop simulator success, or official-training
equivalence.
