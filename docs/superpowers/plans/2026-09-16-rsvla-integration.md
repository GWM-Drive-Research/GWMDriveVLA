# RSVLA Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Integrate RSVLA FF Qwen3.5 into v2 with executable PD/Thoru training, prediction and open-loop evaluation.

**Architecture:** Preserve the native network and original numerical operations; adapt source data and model IO through the existing canonical sample and BaseModel/BaseTrainer lifecycle. Add independent dataset protocols rather than reusing similarly named metrics. Keep unavailable real assets explicit.

**Tech Stack:** Python >=3.10, PyTorch, supported Transformers Qwen3.5, NumPy, Pillow, safetensors, YAML; dependency-specific native tests run in an isolated server environment.

**Spec:** `docs/superpowers/specs/2026-09-16-rsvla-integration-design.md`.

## Global Constraints

- Baseline: `a93c1f3693492847daec39917049b517086003ad`.
- Preserve native forward, losses, parameter names and original action-to-XY integration.
- Canonical six sections stay `meta/sensors/ego/navigation/features/targets`.
- Training source annotations live in `targets.planning.source`; inference never consumes them.
- No runtime imports from root third_party, extracted archive, LLaMA-Factory, Cyber or private source roots.
- Existing six models remain unchanged; shared changes require regression coverage.
- No weights, private image examples, secrets, generated checkpoints or machine paths are committed.
- User has no real model/data assets; synthetic native execution is not official-weight reproduction.
- Do not push either remote without a new publication instruction.

## Execution environment

Use the isolated `codex/integrate-rsvla-v2` worktree and local conda `py2.3`.
Machine-specific paths are kept in ignored execution records. The source root
inside the archive is recorded in the spec and is read-only reference material,
never the code under test's import path. Native Qwen tests use a dedicated newer
Transformers environment on the server when the local runtime is insufficient.

### Task 1: Native network closure and action-space boundary

**Files:** Create `cwmdrivevla/models/rsvla/{__init__.py,action_space.py,NOTICE}`,
`cwmdrivevla/models/rsvla/native/`, and `tests/test_rsvla_native.py`.
Create a compact source/namespace change inventory in the model NOTICE or guide;
preserve all existing licenses belonging to copied components.

**Interfaces:** Export native `SeqMVModelWithQueryHead`, `SeqMVModelConfig` and
`ActionDecoderHead` from their original relative module names under `native`.
`action_space.build_action_space(config: Mapping) -> native action-space object`;
`action_space.actions_to_trajectory(actions, history_xyz, history_rot, action_space,
*, speed_mps=None) -> Tensor[B,T,2]` uses original normalization and integration.
Config supplies the full original `action_space_cfg`; no production defaults may
stand in for missing release statistics. Preserve optional query-side losses/heads.

- [ ] Add failing behavioral tests for closure imports without LLaMA-Factory,
  explicit invalid/missing action-space constants, and hand-derived integration:

```python
def test_zero_normalized_actions_preserve_constant_speed():
    # Fixture explicitly sets zero means, unit stds, dt=.1, n_waypoints=3.
    space = build_action_space(action_config)
    xy = actions_to_trajectory(torch.zeros(1, 3, 2), history_xyz, history_rot,
                               space, speed_mps=torch.tensor([2.]))
    torch.testing.assert_close(xy, torch.tensor([[[.2,0.],[.4,0.],[.6,0.]]]))
```

- [ ] Run `pytest -q tests/test_rsvla_native.py`; record RED before implementation.
- [ ] Copy only the transitive neural/geometry dependency closure from the archive,
  using apply_patch for code creation; preserve native logic, with only necessary
  import relocation or Python-version compatibility changes separately explained.
  No model loader from LLaMA-Factory and no full Alpamayo VLM are needed.
- [ ] Implement the boundary with original action-space code and strict validation.
- [ ] Verify original/copy normalization, integration and gradients on generated
  tensors using a reference imported only by tests, plus the hand-derived cases.
  Native main-model execution belongs to Task 5, not a stubbed parity claim.
- [ ] Run focused tests, inspect dependency closure and commit the task.

### Task 2: PD/Thoru readers and reproducible sample delivery

**Files:** Create `cwmdrivevla/datasets/pd/{__init__.py,dataset.py,readers/...}`,
`cwmdrivevla/datasets/thoru/{__init__.py,dataset.py}`, source helpers under
`cwmdrivevla/datasets/pd/`; modify `cwmdrivevla/datasets/__init__.py` only for
registration and necessary iterable/sharded loading; add `tests/test_pd_thoru_readers.py`.

**Interfaces:** Discoverable `PDDataset` and `ThoruDataset`, consuming
`DATA.SOURCE.TYPE: prepared_jsonl | anchor_jsonl`, `PATH`, `SENSOR_ROOT`,
`HISTORY_FRAMES`, `HISTORY_INTERVAL_SECONDS`, `CAMERAS`, and explicit root remaps.
`PATH` accepts an ordered file/directory list; directory inputs use explicit
`FILE_PATTERN` and sorted matches, preserving physical JSONL shard identity.
Source mixing uses `MIX_STRATEGY`, explicit `BUCKET_ORDER`, `INTERLEAVE_PROBS`
and optional `SHUFFLE_BUFFER_SIZE`; the finite training policy is
`DATALOADER.TRAIN_SAMPLER: rsvla_source`. Probabilities are bound to the explicit
bucket order, not incidental row encounter order. Preserve original round-robin
interleave when probabilities are omitted. Training rank tails are explicitly
trimmed to equal counts without padding duplicates; evaluation retains full
no-padding split coverage.
When shuffle is enabled, preserve native per-bucket physical-shard permutation
as well as concat source-group permutation before the row shuffle buffer.
Produce standard six-section samples with XY `targets.planning.trajectory` and
lossless `targets.planning.source` containing normalized `waypoints_unicycle`
and optional original auxiliary labels. `meta.native_input` is input-only source
context with selected history, original prompt parts and ordering, documented
for Task 3. `meta.scenario_id` or `meta.bucket` retains behavior buckets.
The lossless source also retains bucket identity and `decode_context` containing
unaugmented current speed and native prompt/history inputs for standalone GT
action decoding. Preserve text-history inputs separately from image-history
sampling: the official decoder parses historical coordinates from the prompt
(and appends the current origin), not the image-history array. Prepared records
must retain that exact input text; anchor records retain enough unrounded input
context to reproduce the configured native text and its formatting.

- [ ] Write generated JSONL/gzip-sidecar tests before implementation. Fixtures have
  exact microsecond timestamps, three historical instants at -.5/0/.5 seconds
  relative to an anchor at .5, seven ordered cameras, and future annotations.

```python
def test_anchor_reader_preserves_unicycle_supervision_and_history(anchor_source):
    ds = PDDataset(anchor_source.config)
    sample = ds[0]
    assert set(sample) == {'meta','sensors','ego','navigation','features','targets'}
    np.testing.assert_allclose(sample['ego']['history'][:, :2],
                               [[-1.,0.],[-.5,0.],[0.,0.]])
    np.testing.assert_array_equal(sample['targets']['planning']['source']['waypoints_unicycle'],
                                  anchor_source.normalized_actions)
    assert 'waypoints_unicycle' not in sample['meta']['native_input']
```

- [ ] Record RED; implement sidecar lookup, original timestamp/frame selection,
  world-to-current-ego conversion, source camera order and explicit missing-view
  behavior. Never infer a different source time interval from filename alone.
- [ ] Preserve prepared native system/user text and input-only context; exclude
  assistant future-answer text. Keep storage IO in readers and model tokenization
  in Processor. Preserve raw source values needed to reproduce source prompts.
- [ ] Implement bounded JSONL indexing/streaming and explicit original bucket
  mixing when selected. Do not silently accept unsupported sampling policies.
  Test disjoint deterministic rank/worker delivery, reproducible epochs and limits.
- [ ] Compare controlled original HistoryExpander outputs against corresponding
  reader semantics; test missing/duplicate IDs, path remaps, invalid timestamps,
  horizon mismatch, incomplete labels and validation-vs-training split checks.
- [ ] Run targeted data and existing dataset/sampler tests and commit.

### Task 3: Full model/Processor/Trainer lifecycle

**Files:** Create `cwmdrivevla/models/rsvla/{rsvla.py,processor.py,trainer.py,configuration.py}`,
focused input helpers only where responsibilities merit a separate file,
and `tests/test_rsvla_{processor,model,training}.py`.
For source-equivalent resumed training, narrowly extend the shared Trainer's
opt-in replay-state hooks and add a focused shared-resume regression test. Keep
the existing six models' default lifecycle unchanged; RSVLA enables the new mode.

**Interfaces:** `Model = RSVLAModel(BaseModel)`, `Processor = RSVLAProcessor(BaseProcessor)`,
`Trainer = RSVLATrainer(BaseTrainer)`; standard `from_config`, `prepare(training=...)`,
`forward/get_loss/get_predictions`, checkpoint metadata hooks. Model config uses
`ASSET_ROOT`, `BACKBONE_PATH`, `CHECKPOINT`, `ACTION_SPACE_CONFIG`, `CONFIG` for native
nested qwen/mv/scene/query_head/history/image/auxiliary options. Full configuration
and asset requirements must be validated before model allocation.

- [ ] Add failing discovery and configuration tests, then generated input tests
  for image order/grid, empty-assistant template, scene token replacement,
  native navigation, training target packing and no GT dependence in inference:

```python
def test_inference_preparation_is_independent_of_future_labels(processor, sample):
    original = processor.prepare([sample], training=False)
    changed = copy.deepcopy(sample)
    changed['targets'] = {'planning': {'trajectory': [[999.,999.]], 'source': {}}}
    assert_native_batch_equal(original, processor.prepare([changed], training=False))
```

- [ ] Record RED; use native `forward` for train and `inference_action` for eval,
  do not regenerate a simpler network. Retain source tokenizer extension/resize,
  tied/frozen weights, checkpoint prefix/legacy-key mapping, strict mismatch
  reporting and sharded safetensors support without a LLaMA-Factory runtime.
- [ ] Implement exact resize/prompt/placeholder/history augmentation behavior.
  Refuse absent required calibration, optional-head labels or normalization.
  Native-only supervision is carried by lossless planning.source at unchanged
  horizon; resampled target sources are rejected rather than silently rebuilt.
- [ ] Export integrated absolute XY and native actions with explicit conventions.
  Reproduce the original initial-speed/history selection (explicit source speed
  takes precedence; otherwise use source prompt-parsed history), not an invented
  constant-speed fallback. Training uses the archive's fixed qwen_3_vl template;
  original inference uses the supplied processor's native chat template. Compare
  each path separately and fingerprint templates: current public Qwen3.5 may add
  an empty think block absent from the fixed training template.
  Preserve optional lane/TL outputs in separately named payloads, not fake nuScenes
  map/detection predictions. Fixed-width/heading prompts and configured auxiliary
  losses remain selectable for the FF family; disabled features remain absent.
- [ ] Implement original AdamW group/decay/beta/eps policy and warmup/cosine hook;
  preserve per-recipe freeze behavior and gradient accumulation 1 (both selected
  source recipes). Other RSVLA accumulation values fail early: original token
  loss-kwargs handling and streaming epoch tails are not equivalent to the shared
  mean-loss accumulation loop. Do not introduce a guessed normalization repair.
  Shared replay tests at higher accumulation verify that opt-in framework mode,
  not source equivalence for the explicitly unsupported RSVLA override.
  Unsupported training mechanisms fail early rather than being ignored.
- [ ] Test real native heads/losses with controlled tensors, wrapper branching,
  strict checkpoint failures, optimizer LR trace, freeze state and resume.
  Resume acceptance must use distinct successive samples and stochastic model
  or processor operations: restore epoch/batch cursor and Python/NumPy/Torch RNG
  in addition to optimizer/scheduler/scaler/accumulation state. Store rank-local
  state when distributed; validate replay settings and reject unsupported or
  mismatched replay modes rather than silently restart at the first sample.
  Do not put an alternate training loop into the model-specific Trainer.
  Heavy Qwen integration is verified in Task 5; lightweight tests may inject a
  small native network only at the external asset boundary, not mock its results.
- [ ] Run adapter and shared lifecycle tests and commit.

### Task 4: Native open-loop protocols and public recipes

**Files:** Create `cwmdrivevla/evaluation/pd/{__init__.py,planning.py}` and shared
Thoru registration; adapt existing evaluator registry/GT provider; create
`cfgs/rsvla/{pd_train,pd_eval,thoru_train,thoru_eval}.yaml`,
`cfgs/evaluation/{pd,thoru}/planning_rsvla_v1.yaml`,
`tests/test_rsvla_evaluation.py`, and `docs/rsvla_integration.md`.
Update model-zoo/README links and CI selection where needed, preserving old entries.

**Interfaces:** Protocol IDs `pd.planning_rsvla_v1` and `thoru.planning_rsvla_v1`
accept canonical XY plus optional candidate trajectories and normalized actions.
GT is supplied by dataset/sample IDs, never copied from predictions. Output uses
native `l2_1s/l2_2s/l2_3s/l2_all/l2_avg123/minade/minade_3s/minade_6p4s/action_mse`,
actual candidate counts and per-bucket summaries with explicit unavailable horizons.
Native GT XY is reconstructed from dataset `targets.planning.source` normalized
actions and `decode_context` with the evaluator's explicit `ACTION_SPACE_CONFIG`,
matching original infer_eval_action_expert.py. Raw canonical future XY stays
available but must not silently replace this ground truth. Action decoding must
not require a model allocation, pretrained weights or Transformers runtime.

- [ ] Add RED tests with constant/linearly increasing error, unequal bucket sizes,
  missing/duplicate sample IDs and candidates; hand-check the native semantics:

```python
def test_horizon_l2_is_prefix_average_not_endpoint():
    # .5 s samples with distances [1,3,5,7,9,11].
    result = evaluate_fixture(errors=[1,3,5,7,9,11], interval=.5)
    assert result['l2_1s'] == 2.
    assert result['l2_2s'] == 4.
    assert result['l2_3s'] == 6.
    assert result['l2_avg123'] == 4.
```

- [ ] Preserve the source metric reductions and horizon selection; compare each
  function to source on random fixtures and test that missing horizons are not
  padded or silently scored. Deterministic FF predictions do not claim K=6 diversity.
  Include a fixture where raw future XY differs from action-reconstructed GT and
  prove the native protocol chooses the latter; test source speed/history and
  normalization mismatches explicitly.
- [ ] Integrate protocol registration and GT provider with strict split coverage.
- [ ] Translate full source FF PD and Thoru configurations, documenting the selected
  originals, exact trainable groups, optimizer, sampler and model knobs. Machine
  paths become explicit asset placeholders requiring user overrides, not baked paths.
- [ ] Document architecture, installation, data format, training/eval/resume usage,
  optional-head labels and unsupported non-FF routes. Preserve native numerical
  behavior; clearly separate known source quirks from any intentional repair.
- [ ] Run protocol, config, CLI and existing evaluation tests and commit.

### Task 5: Native random-model acceptance and regression evidence

**Files:** Create `scripts/validation/rsvla_native_parity.py`,
`tests/test_rsvla_native_parity.py`, an isolated environment specification after
the runtime is established, and `docs/experiments/2026-09-16-rsvla-acceptance.md`.
Temporary generated fixtures, native reference extraction, weights and logs stay
outside tracked paths. Do not mutate the already deployed v2 until acceptance.

**Interfaces:** Parity tool accepts `--reference-root`, `--output-dir`, `--device`
and creates a small random native Qwen3.5/checkpoint and controlled canonical/native
batches. Report input, output, loss, gradients, update, resume and metric comparisons
separately, with maximum errors and exact dtype/tolerance/seed and source hashes.

- [ ] Add tests showing the parity checker fails an intentionally perturbed
  prediction/state and refuses an unavailable requested real-asset mode.
- [ ] Use a dedicated supported Transformers environment; never upgrade the six
  existing model environments in place. Check concrete APIs from installed source.
- [ ] Compare original and integrated models from identical random small configs,
  copied state, inputs and RNG. Compare forward outputs, losses, gradients,
  AdamW update and scheduler sequence before doing any checkpoint round-trip claim.
- [ ] Run generated data through the public train/eval entrypoints, save/resume,
  strict full-coverage scoring and wheel installation resource checks.
- [ ] Run all feasible local py2.3 tests; report existing Windows/dependency limits
  individually. Transfer a hash-verified candidate snapshot to development-machine
  `.acceptance`, run Linux full/CI and native parity there, preserving existing v2.
- [ ] Independent final review, targeted fixes and covering re-tests; record exact
  commands, counts, artifacts, unresolved asset limits and no remote push status.
- [ ] Commit the acceptance record, keep the branch for user review, and report
  clearly which gates passed and which require unavailable real assets.
