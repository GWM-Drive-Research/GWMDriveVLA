# UniDriveVLA Lossless Native-Input Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the maintained UniDriveVLA Stage-3 nuScenes path reproduce the pinned official path byte-for-byte on the selected real two-frame sample while preserving the framework's canonical dataset interface.

**Architecture:** The nuScenes reader keeps its existing canonical planning target and adds optional immutable source evidence containing the original float32 future offsets and mask. Generic tasks and transforms retain that evidence only while the canonical trajectory is unchanged; the released UniDriveVLA processor requires it and builds exactly the upstream validation key surface. The wrapper strips framework-only temporal identity before calling the native model, and the strict parity harness compares call flags, every native input, temporal state, and outputs with zero tolerance.

**Tech Stack:** Python 3.10, NumPy, PyTorch, pytest, YAML, MMDetection3D-compatible UniDriveVLA native runtime on the development server.

**Spec:** `docs/superpowers/specs/2026-08-31-unidrivevla-lossless-native-input-parity-design.md`

## Global Constraints

- Keep the canonical `targets.planning` trajectory in `absolute` / `x_forward_y_left_z_up` form for ordinary model authors.
- Do not add a UniDrive-specific trainer or change `BaseTrainer`.
- Do not import the upstream dataset pipeline at framework runtime.
- Released Stage-3 evaluation must fail closed when exact source evidence is unavailable or stale.
- Existing configurations without `SOURCE.CONTEXT_FIELDS` retain their current context-overlay behavior.
- The public released Stage-3 inference config must use `TRAINER.AMP: false` and `TRAINER.MODEL_DTYPE: null`.
- Only `EXACT_PASS` with `atol=0` and `rtol=0` is a passing parity result.
- Preserve all unrelated and pre-existing working-tree changes.

---

### Task 1: Preserve exact nuScenes planning source and restrict VAD context overlay

**Files:**
- Modify: `cwmdrivevla/datasets/nuscenes/readers/_shared.py`
- Modify: `cwmdrivevla/datasets/nuscenes/readers/info.py`
- Test: `tests/test_unidrivevla_lossless_source.py`

**Interfaces:**
- Consumes: raw info rows containing `gt_ego_fut_trajs`, `gt_ego_fut_masks`, and an optional token-keyed context cache.
- Produces: `_info_planning(raw, config) -> dict[str, Any]` with canonical values plus optional `source`; `NuScenesInfoReader._merge_context(...)` with a validated `CONTEXT_FIELDS` projection.

- [ ] **Step 1: Write failing reader tests**

```python
def test_info_planning_preserves_official_float32_source_bytes():
    trajectory = np.array([[0.0, -0.0], [1.25, -2.5]], dtype=np.float32)
    mask = np.array([1.0, 0.0], dtype=np.float32)
    planning = _info_planning(
        {"gt_ego_fut_trajs": trajectory, "gt_ego_fut_masks": mask}, {}
    )
    assert planning["source"]["format"] == "nuscenes_info.gt_ego_fut_trajs"
    assert planning["source"]["trajectory"].dtype == np.float32
    assert planning["source"]["mask"].dtype == np.float32
    assert planning["source"]["trajectory"].tobytes() == trajectory.tobytes()
    assert planning["source"]["mask"].tobytes() == mask.tobytes()

def test_selective_context_overlay_only_replaces_requested_history(tmp_path):
    reader = build_reader_with_primary_and_context(
        tmp_path, context_fields=["gt_ego_his_trajs"]
    )
    merged = reader._merge_context(reader.records[0], "sample-1", {"planning_annotation"})
    assert merged["cams"] == reader.records[0]["cams"]
    assert merged["gt_ego_fut_trajs"] is reader.records[0]["gt_ego_fut_trajs"]
    np.testing.assert_array_equal(merged["gt_ego_his_trajs"], [context history])
```

- [ ] **Step 2: Run focused tests and verify the new expectations fail**

Run: `python -m pytest tests/test_unidrivevla_lossless_source.py -q`

Expected: failures because `source` and selective `CONTEXT_FIELDS` do not yet exist.

- [ ] **Step 3: Implement source capture and configuration validation**

```python
source = None
if key == "gt_ego_fut_trajs":
    source_mask = array(
        first(raw, "gt_ego_fut_masks", default=np.ones(len(source_trajectory))),
        np.float32,
    )
    source = {
        "format": "nuscenes_info.gt_ego_fut_trajs",
        "trajectory": source_trajectory.copy(),
        "mask": source_mask.copy(),
        "representation": "offset",
        "coordinate_system": "x_right_y_forward",
        "interval_seconds": float(config.get("INTERVAL_SECONDS", 0.5)),
    }
```

Validate `CONTEXT_FIELDS` in `NuScenesInfoReader.__init__`: it must be a non-string sequence containing only non-empty strings. When configured, copy only present selected keys from the token-matched context row; otherwise keep the legacy whole-row overlay.

- [ ] **Step 4: Run focused reader tests**

Run: `python -m pytest tests/test_unidrivevla_lossless_source.py -q`

Expected: all Task 1 tests pass, including malformed-field-list rejection and missing-selected-field preservation.

- [ ] **Step 5: Commit the reader contract**

```bash
git add cwmdrivevla/datasets/nuscenes/readers/_shared.py cwmdrivevla/datasets/nuscenes/readers/info.py tests/test_unidrivevla_lossless_source.py
git commit -m "feat: preserve exact UniDrive planning source"
```

### Task 2: Propagate and invalidate lossless source evidence safely

**Files:**
- Modify: `cwmdrivevla/datasets/tasks/planning.py`
- Modify: `cwmdrivevla/datasets/transforms/trajectory.py`
- Test: `tests/test_unidrivevla_lossless_source.py`

**Interfaces:**
- Consumes: `planning_annotation["source"]` produced by Task 1.
- Produces: optional `targets.planning.source`; `convert_trajectory_xy(...)` with a dtype-preserving identity path.

- [ ] **Step 1: Add failing propagation and invalidation tests**

```python
def test_planning_task_keeps_source_only_without_resampling():
    unchanged = PlanningTask.build(fields, {"FUTURE_STEPS": 6, "INTERVAL_SECONDS": 0.5})
    changed = PlanningTask.build(fields, {"FUTURE_STEPS": 3, "INTERVAL_SECONDS": 1.0})
    assert unchanged["source"]["trajectory"].tobytes() == raw.tobytes()
    assert "source" not in changed

def test_jitter_removes_lossless_source_after_numeric_mutation():
    result = RandomTrajectoryJitter(std=0.1, seed=1)(sample)
    assert "source" not in result["targets"]["planning"]

def test_identity_conversion_preserves_float32_signed_zero_bytes():
    value = np.array([[0.0, -0.0]], dtype=np.float32)
    result = convert_trajectory_xy(
        value,
        source_coordinate_system="x_right_y_forward",
        source_representation="offset",
        target_coordinate_system="x_right_y_forward",
        target_representation="offset",
    )
    assert result.numpy().tobytes() == value.tobytes()
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `python -m pytest tests/test_unidrivevla_lossless_source.py -q`

Expected: source is absent or stale and identity conversion does unnecessary float operations.

- [ ] **Step 3: Implement fail-closed propagation**

Track whether `PlanningTask.build` resampled or changed the horizon. Copy the source mapping and its arrays only when no such change occurred. In `RandomTrajectoryJitter.__call__`, remove `planning["source"]` immediately before assigning a changed trajectory. Add normalized-name equality checks before tensor conversion:

```python
if source_representation == target_representation and source_coordinate == target_coordinate:
    tensor = torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    return tensor[..., :2].clone()
```

- [ ] **Step 4: Run Task 2 and existing trajectory tests**

Run: `python -m pytest tests/test_unidrivevla_lossless_source.py tests/test_dataset_transforms.py -q`

Expected: all tests pass and ordinary non-identity conversion behavior is unchanged.

- [ ] **Step 5: Commit provenance propagation**

```bash
git add cwmdrivevla/datasets/tasks/planning.py cwmdrivevla/datasets/transforms/trajectory.py tests/test_unidrivevla_lossless_source.py
git commit -m "feat: invalidate stale planning source evidence"
```

### Task 3: Match the official UniDriveVLA validation input surface

**Files:**
- Modify: `cwmdrivevla/models/unidrivevla/processor.py`
- Test: `tests/test_unidrivevla_batching.py`
- Test: `tests/test_unidrivevla_lossless_source.py`

**Interfaces:**
- Consumes: canonical samples with optional `targets.planning.source`.
- Produces: `UniDriveVLAProcessor.prepare(...)` batches with exact official Stage-3 validation keys and float32 future targets.

- [ ] **Step 1: Add failing processor contract tests**

```python
def test_released_stage3_eval_uses_exact_source_and_omits_focal():
    processor = UniDriveVLAProcessor(
        {"FLAVOR": "nuscenes", "CHECKPOINT_ROLE": "released_stage3_overlay"}
    )
    batch = processor.prepare(canonical_batch_with_source(), training=False)
    assert "focal" not in batch
    assert batch["gt_ego_fut_trajs"].dtype == torch.float32
    assert batch["gt_ego_fut_masks"].dtype == torch.float32
    assert batch["gt_ego_fut_trajs"][0].numpy().tobytes() == raw_trajectory.tobytes()
    assert batch["gt_ego_fut_masks"][0].numpy().tobytes() == raw_mask.tobytes()

@pytest.mark.parametrize("mutation", [drop_source, wrong_dtype, wrong_shape, wrong_coordinate, wrong_interval])
def test_released_stage3_eval_rejects_invalid_source(mutation):
    with pytest.raises(ValueError, match="lossless planning source"):
        processor.prepare(mutation(canonical_batch_with_source()), training=False)
```

- [ ] **Step 2: Run processor tests and verify failure**

Run: `python -m pytest tests/test_unidrivevla_batching.py tests/test_unidrivevla_lossless_source.py -q`

Expected: current eval emits `focal`, omits future trajectory, converts mask dtype, or silently accepts missing evidence.

- [ ] **Step 3: Implement exact released-eval target handling**

Add `_released_stage3_eval_targets(planning, sample_id)` that validates exact format, representation, coordinate, interval, `(6, 2)`/`(6,)` shape, and NumPy float32 dtype before returning `torch.from_numpy(np.array(value, copy=True))`. Call it only for released Stage-3 nuScenes evaluation. Omit `focal` in all nuScenes evaluation calls matching the upstream validation pipeline; retain it where existing training/Bench2Drive contracts require it.

- [ ] **Step 4: Run processor and model-entry tests**

Run: `python -m pytest tests/test_unidrivevla_batching.py tests/test_unidrivevla_model_entry.py tests/test_unidrivevla_lossless_source.py -q`

Expected: exact key, dtype, shape, byte, and fail-closed assertions pass.

- [ ] **Step 5: Commit the native input adapter**

```bash
git add cwmdrivevla/models/unidrivevla/processor.py tests/test_unidrivevla_batching.py tests/test_unidrivevla_lossless_source.py
git commit -m "fix: match official UniDrive validation inputs"
```

### Task 4: Match native invocation flags and public precision policy

**Files:**
- Modify: `cwmdrivevla/models/unidrivevla/unidrivevla.py`
- Modify: `cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml`
- Test: `tests/test_unidrivevla_temporal_state.py`
- Test: `tests/test_unidrivevla_model_entry.py`

**Interfaces:**
- Consumes: native batches containing framework-private temporal metadata.
- Produces: native detector calls with private metadata removed and `return_loss=False, rescale=True` for evaluation.

- [ ] **Step 1: Add failing invocation and config tests**

```python
def test_eval_native_call_uses_official_flags_and_strips_private_identity():
    model, native = _model()
    model.eval()
    model(_batch(("scene", 0.0, "sample", "", "next")))
    assert native.last_return_loss is False
    assert native.last_rescale is True
    assert "_cwmdrivevla_temporal" not in native.last_batch["img_metas"][0]

def test_stage3_public_config_preserves_official_mixed_dtypes():
    config = yaml.safe_load(Path(CONFIG).read_text())
    assert config["TRAINER"]["AMP"] is False
    assert config["TRAINER"]["MODEL_DTYPE"] is None
```

- [ ] **Step 2: Run focused tests and verify failure**

Run: `python -m pytest tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_model_entry.py -q`

Expected: eval call lacks `rescale=True` and public config still requests BF16 casting/autocast.

- [ ] **Step 3: Implement invocation and precision changes**

```python
native_kwargs = {"return_loss": self.training, **official_batch}
if not self.training:
    native_kwargs["rescale"] = True
output = self.native_model(**native_kwargs)
```

Set `AMP: false` and `MODEL_DTYPE: null` in the released Stage-3 inference YAML while leaving `AMP_DTYPE` documented but inactive.

- [ ] **Step 4: Run temporal, model, and configuration tests**

Run: `python -m pytest tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_model_entry.py -q`

Expected: all tests pass, including prior temporal discontinuity and failure-recovery coverage.

- [ ] **Step 5: Commit invocation parity**

```bash
git add cwmdrivevla/models/unidrivevla/unidrivevla.py cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_model_entry.py
git commit -m "fix: reproduce official UniDrive eval invocation"
```

### Task 5: Strengthen strict identity and invocation evidence

**Files:**
- Modify: `tools/unidrivevla_strict_parity.py`
- Modify: `tools/verify_unidrivevla_integrated_weight.py`
- Modify: `tools/verify_unidrivevla_official_weight.py`
- Test: `tests/test_unidrivevla_strict_parity.py`

**Interfaces:**
- Consumes: official and integrated native batches plus actual native-call flags.
- Produces: parity artifacts that resolve private identity only as fallback, prove it is stripped at the native boundary, and compare invocation flags.

- [ ] **Step 1: Add failing identity and invocation tests**

```python
def test_extract_identity_uses_private_values_only_when_outer_values_are_absent():
    batch = {"img_metas": [{"timestamp": 1.0, "_cwmdrivevla_temporal": private_identity()}]}
    assert extract_identity(batch)["sample_token"] == "sample-1"

def test_extract_identity_rejects_outer_private_conflict():
    batch = {"img_metas": [{"token": "wrong", "timestamp": 1.0, "_cwmdrivevla_temporal": private_identity()}]}
    with pytest.raises(ValueError, match="conflict"):
        extract_identity(batch)

def test_comparator_rejects_different_invocation_flags():
    official, integrated = _artifact_pair()
    integrated["samples"][0]["invocation"] = {"return_loss": False, "rescale": False}
    assert _compare(official, integrated)["status"] == "FAIL"
```

- [ ] **Step 2: Run strict tests and verify failure**

Run: `python -m pytest tests/test_unidrivevla_strict_parity.py -q`

Expected: private-only identity fails and invocation differences are not yet captured or compared.

- [ ] **Step 3: Implement fallback identity and call evidence**

Resolve aliases from outer metadata and `_cwmdrivevla_temporal` independently. For every populated field, reject unequal outer/private values; otherwise use outer first and private only when outer is absent. Capture invocation as exactly `{"return_loss": False, "rescale": True}` around the actual native call. Add a captured-native-metadata assertion that `_cwmdrivevla_temporal` is absent after wrapper stripping, and include invocation in artifact validation/comparison/digests.

- [ ] **Step 4: Run all strict parity tests**

Run: `python -m pytest tests/test_unidrivevla_strict_parity.py -q`

Expected: all schema, digest, native input, temporal-state, identity, invocation, and exact-comparison tests pass.

- [ ] **Step 5: Commit strict evidence changes**

```bash
git add tools/unidrivevla_strict_parity.py tools/verify_unidrivevla_integrated_weight.py tools/verify_unidrivevla_official_weight.py tests/test_unidrivevla_strict_parity.py
git commit -m "test: verify exact UniDrive invocation parity"
```

### Task 6: Run regression and real official-weight server gate

**Files:**
- Modify: `docs/experiments/2026-08-30-drivemoe-unidrive-official-parity.md`

**Interfaces:**
- Consumes: the completed reader/processor/wrapper and pinned official assets recorded in the experiment document.
- Produces: reproducible hashes, commands, exact-comparison outcome, and an honest scope statement.

- [ ] **Step 1: Run the dependency-light regression suite locally**

Run: `python -m pytest tests/test_unidrivevla_lossless_source.py tests/test_unidrivevla_batching.py tests/test_unidrivevla_model_entry.py tests/test_unidrivevla_temporal_state.py tests/test_unidrivevla_strict_parity.py -q`

Expected: all focused tests pass.

- [ ] **Step 2: Run the full local regression suite**

Run: `python -m pytest tests -q`

Expected: all tests pass; any unrelated pre-existing failure is recorded separately and does not get hidden.

- [ ] **Step 3: Sync only changed files to the development-machine checkout**

Use the configured password-backed SSH access and verify SHA-256 for each transferred file before execution. Do not delete or overwrite unrelated server output.

- [ ] **Step 4: Run the integrated path twice on the fixed H20 GPU**

Use the same two consecutive sample tokens, Stage-3 checkpoint, Stage-1 VLM, OccVAE, K-means anchors, CUDA UUID, and seed as the completed official artifact. Save each `parity_tensors.pt`, `parity_summary.json`, and independent SHA-256 under distinct output directories.

- [ ] **Step 5: Compare official and integrated artifacts with zero tolerance**

Run the strict comparator with `--atol 0 --rtol 0`. Expected status: `EXACT_PASS`. Also compare the two integrated repeats; any repeat mismatch is nondeterminism and blocks an equivalence claim.

- [ ] **Step 6: Update the experiment record with evidence**

Record exact commits, asset paths and hashes, environment/device identity, sample order, commands, artifact hashes, first mismatch if any, and scope: sampled official-weight inference parity only, not full nuScenes metric parity or independent OccVAE provenance.

- [ ] **Step 7: Run final verification and commit**

```bash
git diff --check
python -m pytest tests -q
git add docs/experiments/2026-08-30-drivemoe-unidrive-official-parity.md
git commit -m "docs: record exact official-weight parity evidence"
```

