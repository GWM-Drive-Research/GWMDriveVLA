# RSVLA FF Qwen3.5 integration

## Approved scope

The user approved complete integration of the supplied RSVLA model using the v2
native-network/thin-adapter design. The initial supported family is the archive's
FF Qwen3.5 Query Head, with PD/Thoru training, inference and open-loop evaluation.
Complete means executable data-to-loss and data-to-metrics paths, not an import
stub. Flow-matching/cascade/autoregressive variants, Cyber deployment, TensorRT,
CARLA control and cross-dataset retraining are not silently claimed as supported.

Baseline: `a93c1f3693492847daec39917049b517086003ad`.
Input archive: `rs_vla-ff_qwen3.5.tar.gz`, SHA256
`180b7ccfd43d84e8bc1ffb471c87b8c070f53505914bab23b6e4e7bd10487df5`.
Inspected source root inside the archive (not a runtime dependency):
`rs_vla-ff_qwen3.5/flex_project/FlexDrive`.

The user confirmed that pretrained/backbone weights, Alpamayo config, real
PD/Thoru data and a nominated acceptance checkpoint are unavailable. Therefore
small randomly initialized native Qwen3.5 and generated fixtures are the
execution gate; official-weight and real-data reproduction remain unverified.
Missing assets must cause actionable errors, never random fallback in production.

## Architecture and ownership

- `models/rsvla/rsvla.py`: conventional `Model(BaseModel)`, native construction,
  strict checkpoint loading, `forward/get_loss/get_predictions` and metadata.
- `models/rsvla/native/`: only the original network dependency closure: Query
  Head, Flex scene encoder, Qwen helpers, model configs, losses and optional
  query-side perception components. Retain natural module names and parameters.
- `models/rsvla/action_space.py`: original normalized unicycle conversion boundary;
  action-space constants must be explicit and fingerprinted.
- `models/rsvla/processor.py`: exact image transforms, camera/time packing,
  chat template, scene-placeholder rewriting and training-only label packing.
- `models/rsvla/trainer.py`: original AdamW parameter-group and scheduler policy
  only; shared BaseTrainer owns loops, AMP/DDP, optimization and resume.
- `datasets/pd` and `datasets/thoru`: model-independent source readers for
  prepared records and anchor JSONL plus sidecar. Reuse temporal/source helpers
  without importing a model or LLaMA-Factory. Raw-data generation is a separate
  preparation step, not a hidden training operation.
- Existing planning Task retains XY targets and lossless `targets.planning.source`
  for normalized unicycle and auxiliary supervision at the original horizon.
  Never hide targets in `features` or feed future annotations into inference.
- `evaluation/pd` plus a shared Thoru protocol: native horizon-average L2,
  minADE, normalized action MSE and per-bucket aggregation. Reuse the standard
  evaluation CLI and complete-split checks; do not relabel nuScenes metrics.
  The original scorer reconstructs GT XY from stored normalized actions using
  the same action-space constants and current/past decode state as predictions;
  it does not score against the source's raw future XY. Preserve raw canonical
  XY targets separately. The native protocol requires its explicit action-space
  config and dataset-owned decode context; no GT is recovered from predictions.
- Public recipes under `cfgs/rsvla`; model guide and acceptance evidence in docs.

Data boundary: canonical six sections stay `meta/sensors/ego/navigation/features/targets`.
Reader source-specific *input-only* context may be retained in
`meta.native_input` (native prompt parts, selected history, camera ordering and
navigation), with an explicit allowlist excluding future waypoints/actions and
assistant answers. Training source annotations live in `targets.planning.source`.
The Processor cannot read that annotation subtree when `training=False`.
For standalone native scoring, `targets.planning.source` also retains an
unaugmented `decode_context` (current speed and native prompt/history context)
and bucket identity. This allows scoring from dataset-owned targets even when
the shared evaluator retains only sample IDs and targets. The model's inference
decode state comes from `meta.native_input`, never this target copy. Kinematic
decoding is an asset-free utility: scoring must not construct the Qwen network
or load backbone/RSVLA weights.

## Fidelity constraints

1. Preserve native forward, losses, parameter names and original action-to-XY
   integration. Namespace/import compatibility changes must be recorded.
2. Preserve seven-view frame-major order, configured history spacing, missing-view
   policy, image resize rules, empty-assistant template, image-grid dimensions,
   scene-token replacement, vocabulary extension and optional navigation inputs.
3. Preserve native SmoothL1/MSE/NLL, temporal weighting, integrated-XY and
   centerline losses. Optional lane/traffic-light heads retain their native
   labels and returned predictions when enabled; absent required labels fail.
4. Preserve freeze policies, optimizer groups/betas/eps/decay, LR warmup/cosine,
   effective batch/gradient accumulation and checkpoint/resume state. Streaming
   and bucket mixing are explicit configurations, with bounded IO and reproducible
   rank/worker sharding; do not silently replace them with uniform sampling.
   RSVLA resume also restores the data cursor and stochastic state. Implement
   this as a narrowly scoped opt-in shared lifecycle feature, preserving the
   existing six models' defaults. Unsupported replay conditions fail explicitly.
   The selected PD and Thoru recipes both use gradient accumulation 1. This
   release explicitly rejects other RSVLA accumulation values: the archived
   wrapper accepts token-loss kwargs without applying their normalization, and
   HF streaming versus finite-loader epoch tails differ. Do not replace those
   unverified paths with guessed mean-loss/per-epoch flushing behavior. Shared
   replay tests with accumulation greater than 1 verify the framework's own
   opt-in lifecycle only, not RSVLA source-training equivalence.
5. Predictions declare absolute ego x-forward/y-left coordinates, interval and
   horizon. Export raw action predictions as well as integrated XY. Evaluation
   never obtains its ground truth from the prediction record.
6. No runtime imports from root third_party, extracted archive, LLaMA-Factory,
   Cyber, private source roots or undeclared editable installs. Hugging Face,
   PyTorch and explicitly declared ordinary libraries are allowed dependencies.
7. Existing six models and public contracts remain unchanged except narrowly
   necessary dataset/evaluator registration and general loader support.
8. No weights, private image examples, secrets, generated checkpoints or machine
   paths are committed. Do not push to either GitHub repository without a new
   publication instruction for this integration.

## Acceptance

- Source-closure inventory and native key compatibility; lazy entry discovery.
- Reader fixture parity for prepared and sidecar inputs, history/order/masks,
  malformed/missing inputs, split coverage, rank/worker sampling and target isolation.
- Processor parity against original preparation with real tokenizer/image processor
  where available, plus generated controlled fixtures without model assets.
- Original versus integrated small native Qwen3.5: same state/input/dtype/RNG;
  forward, scalar/component losses, gradients, one AdamW update and LR trace.
- Checkpoint round-trip, resumed step, trainable/frozen groups and finite outputs.
- Original versus integrated unicycle integration and each open-loop metric on
  hand-checkable and randomized fixtures, including bucket aggregation.
- Public train/eval CLI lifecycle, wheel resources, regression tests locally in
  conda py2.3 and on the development server using an isolated candidate snapshot.
- Explicit evidence matrix: synthetic versus real, exercised versus unavailable.
  No claim of paper reproduction or complete real-data validation without assets.
