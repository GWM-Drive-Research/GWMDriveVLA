# RSVLA native integration acceptance

This record concerns a small **randomly initialized real Qwen3.5** model,
generated RGB images and generated PD/Thoru annotations. It is not an RSVLA
checkpoint release, private-data validation, paper reproduction, trained-model
quality measurement, or large-scale training benchmark. No production path
synthesizes missing weights, action statistics or data.

## Scope and provenance

Tasks 1–4 integrated the archived feed-forward query network, native optional
heads/losses, readers, public lifecycle and dataset-owned scoring. Acceptance
uses the original wrapper, LF input template/plugin, HF optimizer helpers and
original metric functions as references **only inside validation processes**.
The installed production package imports neither the archive nor LLaMA-Factory.

The supplied reference archive SHA256 is
`180b7ccfd43d84e8bc1ffb471c87b8c070f53505914bab23b6e4e7bd10487df5`.
Public tokenizer-only assets are from `Qwen/Qwen3.5-0.8B`, revision
`2fc06364715b967f1860aea9cf38778875588b17` (248077 tokenizer entries, image token
248056). Their transferred archive SHA256 is
`48c6ca4d0921479926cef12a5c4a8103b3704bcc380c24ce151fab2030e7dce9`.
The public NVIDIA action-schema test asset is revision
`d72c6a2757b10cacb69b688ca66ccfad3dafbf37`, JSON SHA256
`4a73d36eff2d76e5d222d3ffac3045236bc0c745cb8ee7ca438cdaf588cb4f03`.
These statistics are not asserted to match private RSVLA preprocessing.

Every numerical run writes `parity.json`, including exact per-file tokenizer,
reference-module and generated-backbone hashes, tool hash, runtime versions,
seeds, flags and individual gate outcomes. Generated assets/checkpoints/logs
remain outside the tracked checkout. Validation creates a new output directory
and refuses overwriting an existing one. `--real-assets` fails explicitly:
unavailable trained assets can never silently become a random-model pass.

## Isolated tested runtime

[Package constraints](../../scripts/validation/requirements-rsvla-acceptance.txt)
record Python 3.10.19, Torch 2.8.0+cu128, torchvision 0.23.0+cu128,
Transformers 5.3.0, tokenizers 0.22.2, NumPy 2.2.6 and the directly exercised
dependencies. This is a tested package specification, not a hash-locked set of
every transitive wheel or a claim of compatibility with arbitrary newer versions.

The actual Linux environment was a new `venv --system-site-packages` reusing
the existing read-only Torch 2.8 runtime, with RSVLA-specific packages isolated
in that venv. The six existing model environments were not upgraded. `pip check`
returned `No broken requirements found.` The local Windows Torch 2.3 environment
was not upgraded; read-only ignored dependency overlays supplied test utilities.

For a fresh dedicated environment (never run this against an existing model
environment):

```bash
python3.10 -m venv /new/dedicated/rsvla-env
/new/dedicated/rsvla-env/bin/python -m pip install \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
/new/dedicated/rsvla-env/bin/python -m pip install \
  -r scripts/validation/requirements-rsvla-acceptance.txt
/new/dedicated/rsvla-env/bin/python -m pip check
```

Acceptance exercises SDPA and native Torch linear-attention fallbacks. Optional
fused linear-attention kernels, FlashAttention2, accelerate, PEFT, DeepSpeed and
Liger were not installed or validated. The maintained Thoru recipe retains its
original `flash_attention_2` request and therefore needs an additional compatible
kernel installation; the accepted test override is explicitly SDPA. The pinned
environment alone does **not** establish the default full-size Thoru FA2 launch.

## Numerical gates

[rsvla_native_parity.py](../../scripts/validation/rsvla_native_parity.py) creates
and saves a real tied Qwen3.5 backbone with text hidden size 64, two alternating
linear/full-attention layers, four attention heads, and a one-layer hidden-32
vision encoder. It then loads both integrated and original wrappers normally.
No neural modules, tokenizer outputs or processor images are mocked.

All numerical tolerances are `rtol=0, atol=0`. The recursive checker rejects
shape/dtype/None-mask/key mismatches and nonfinite values, and records maximum
absolute error, observed tensor dtypes and tensor counts for every gate.

Run both acceptance tools with ordinary Python, without `-O`, `-OO` or a
nonzero `PYTHONOPTIMIZE`. Their assertion-based gates require normal mode.
Both entrypoints, the reusable comparator and the callable CLI subprocess gate
explicitly reject optimized execution before acceptance work or output creation.
Review reproduced a false pass under optimization before this guard was added;
the recorded normal-mode numerical and lifecycle results are unaffected.
Subprocess regressions cover `-O` and `PYTHONOPTIMIZE=1`, including corrupted
values and a successful child command where rejection was required. Normal-mode
corruption, subprocess exit and specific rejection-message checks remain strict.

1. Initial state is compared **before** copying state, using seed 17. Random
   backbone creation uses seed 4. Inner input/output embeddings remain tied;
   the wrapper compatibility head and entire vision tower are frozen.
2. Actual original LF training template/plugin and original inference
   `process_sample` compare IDs, masks, pixels and grids; inference also compares
   camera/time indices. The isolated LF worker supplies only unused PEFT
   checkpoint filename constants, not model/adapter operations.
3. Identical state, canonical/native inputs and seed 23 compare complete forward
   dictionaries, each loss component and every gradient/None mask.
4. Actual HF `Trainer.create_optimizer`, parameter grouping, scheduler factory
   and warmup helpers are called on a configuration-only uninitialized Trainer.
   This is not a full HF training job or an accelerate orchestration test.
5. Three clipped AdamW steps, seeds 30–32, include nonzero post-warmup updates.
   Parameter groups/defaults, model state, optimizer state and scheduler runtime
   state are exact; the complete six-step LR trace includes warmup and zero end.
6. Evaluation compares public mean/TL classes and original internal full LD/TL
   payload, then decoded XY against the original action class/inference helper.
   The documented integrated `return_full` payload repair does not modify the
   original oracle's behavior.
7. Original AST-extracted metric functions compare random, linear and constant
   trajectories, actual K=3 candidates, action MSE, global reductions and
   unequal one-/two-sample buckets. No NumPy substitute or relaxed ULP tolerance
   is used for source Torch metric arithmetic.

The matrix covers FP32 ordinary AdamW, FP32 fused AdamW, FP32 combined
integrated-XY/centerline/TL/LD, and BF16 backbone loading followed by full-tuning
FP32 weights plus BF16 outer/head autocast with the combined optional heads.
Positive TL targets and a nonempty centerline exercise supervised auxiliary
heads, not empty-label smoke tests.

Acceptance findings corrected so far:

- Ordinary AdamW had explicitly passed `fused=False`, disabling the CUDA
  foreach default selected by the source's omitted flag. Three-step drift was
  `1.8189894035458565e-12`. Commit `942d2f7` omits that keyword for ordinary
  AdamW while preserving the explicit fused policy/CUDA guard. The real source
  re-probe passed both policies with 67 updated tensors and maximum error zero,
  without the earlier diagnostic override.
- HF serializes its scheduler `functools.partial` metadata as `[{}]`, while the
  local closure serializes as `[None]`. These are not numerical scheduler state.
  Only `lr_lambdas` is excluded from cross-implementation state comparison;
  every other field and the entire LR trace remain exact. Public resume compares
  each implementation's complete own scheduler state. A regression deliberately
  perturbs the actual LR and proves the comparator rejects it.
- Public online evaluation exposed canonical collation converting the explicit
  Python speed-presence flag into `numpy.bool_`; the scorer had rejected it even
  though offline dataset scoring passed. Commit `e352116` converts only NumPy
  scalar presence/speed values back to Python scalars before the same strict
  boolean/numeric checks. Real collate-to-unbatch-to-provider tests cover speed
  zero, speed two and absent speed; integer/string presence flags still reject.
  The covering evaluator/CLI/checker set passed 52 tests.

Representative portable invocation (set the paths to your own local assets):

```bash
PYTHONPATH="$CANDIDATE" "$PYTHON" \
  "$CANDIDATE/scripts/validation/rsvla_native_parity.py" \
  --reference-root "$REFERENCE_ROOT" --tokenizer-path "$TOKENIZER_ONLY" \
  --action-config "$PUBLIC_ACTION_JSON" --output-dir "$NEW_OUTPUT" --device cuda
```

Use fresh output directories for `--fused`, `--auxiliary --device cpu`, and
`--bf16 --auxiliary`. The FP32 CUDA auxiliary diagnostic is retained as a failed
repeatability gate, not silently replaced by the CPU pass. Exact output values
are evidence about this random fixture,
not expected open-loop performance on PD or Thoru.

## Public lifecycle and scoring gate

[rsvla_cli_acceptance.py](../../scripts/validation/rsvla_cli_acceptance.py) is a
separate focused runner to keep subprocess lifecycle evidence separate from
neural source comparison. It reuses only fixture/config/comparison utilities,
not duplicate model or evaluator math.

```bash
PYTHONPATH="$CANDIDATE" "$PYTHON" \
  "$CANDIDATE/scripts/validation/rsvla_cli_acceptance.py" \
  --repo-root "$CANDIDATE" --backbone-path "$NUMERICAL_OUTPUT/tiny-qwen" \
  --action-config "$PUBLIC_ACTION_JSON" --output-dir "$NEW_CLI_OUTPUT" --bf16
```

The runner invokes the public `tools/train.py` and `tools/eval.py` entrypoints
for both prepared PD and anchor Thoru. It uses three distinct records, 21
generated patterned images, distinct actions, nonempty centerlines, stochastic
scene dropout and source sampling, with unequal bucket counts. It deliberately
sets raw future XY to 99 so scoring must use action-decoded dataset GT.

Training runs seven steps with the same total scheduler horizon throughout.
The otherwise completed run retains a periodic step-four checkpoint with
cursor epoch 1 / batch 1; a separate output directory resumes that checkpoint
to epoch 2 / batch 1 and step 7. No process kill, shorter horizon or fabricated
checkpoint is used. Final model, gradients, optimizer, scheduler, scaler,
Python/NumPy/Torch/CUDA RNG and replay cursor are compared exactly, followed by
public predictions and offline rescoring. Byte hashes identify checkpoint
artifacts; value equality does not require identical Torch ZIP container bytes.

Strict negative CLI runs must reject duplicate prediction IDs and missing
full-split IDs. Reports contain each exact subprocess command, data/checkpoint
hashes, metric output and separate resume gates. These small SDPA fixtures test
public execution, not full-size recipe throughput or FA2/distributed equivalence.

## Packaging and regression evidence

The noneditable wheel check builds with `pip wheel --no-deps --no-build-isolation`,
installs to a new isolated target and runs `python -I` outside the checkout with
`PYTHONPATH` unset. It verifies all package modules originate in that target,
loads native model/processor/trainer/data/scoring modules, reads four recipes,
two protocol configs, NOTICE and the Apache license, checks the declared SciPy
dependency, and rejects archive/checkout imports and CWD log creation.

The first corrected-production wheel (`942d2f7`) passed this check; SHA256
`ffd9263dede1612c5d4fa7e38def71c4224687060c4c1b66e262a358226e647d`.
This was a true noneditable package execution, not a from-scratch install of
all GPU dependencies. Final candidate results are recorded below when complete.

Source inventory review found only curated initializers, opt-in logging,
documented `return_full` handling and formatting differences in the copied
native closure; no neural-math rewrite. Acceptance restored the NVIDIA geometry
SPDX header and full action-space Apache header without changing executable math.

Public CPU CI includes the deliberate corruption/missing-real-assets tests and
generated reader fixtures. It explicitly deselects only the two optional
reference functions (three parameterized cases) requiring the private archive;
the zero-skip CI policy remains intact. Full acceptance sets
`RSVLA_SOURCE_ROOT` and runs those source oracles, including native action tests,
without a machine-specific reference symlink.

Reproducible regression commands, from the candidate checkout (keep log/JUnit
paths outside it and supply the separate optional test-dependency overlay):

```bash
RSVLA_SOURCE_ROOT="$REFERENCE_ROOT" PYTHONPATH="$CANDIDATE:$TEST_DEPS" \
  "$PYTHON" -m pytest -q --tb=short -ra --junitxml="$EVIDENCE/full.xml"
PYTHONPATH="$CANDIDATE:$TEST_DEPS" \
  "$PYTHON" -m pytest -c pytest-ci.ini --junitxml="$EVIDENCE/ci.xml"
"$PYTHON" scripts/ci/check_junit.py "$EVIDENCE/ci.xml"
"$PYTHON" -m pip wheel --no-deps --no-build-isolation \
  --wheel-dir "$EVIDENCE/wheels" "$CANDIDATE"
"$PYTHON" -m pip install --no-deps --target "$NEW_WHEEL_TARGET" "$WHEEL_FILE"
```

Run the wheel verification with `python -I` from a clean directory outside both
checkout and reference. Insert only the new wheel target in `sys.path`, verify
`cwmdrivevla.__file__` and every loaded project module are under that target,
and inspect resources using `importlib.resources`. Do not add an editable
checkout or reference root to that process. The controller retains the exact
portable verification script with the wheel logs; it never becomes a production
dependency.

### Initial acceptance ledger

Numerical implementation candidate: `5101633`; subsequent `f551dd5` changes
only Black formatting, `e352116` repairs collated decode scalars, and `9bf9a82`
guards unsupported CUDA LD exact replay and corrects the CLI harness's specific
duplicate-error matching. The `5101633` full candidate archive SHA256 is
`1f49a26a740c023772355b80e253475244892aff5163e2f089429d28f1138f2e`.
First full-lifecycle candidate `9bf9a82` archive SHA256 is
`600049decd131229ee711cdce64fe7e127b0e6818976060efa3843ca26cd3612`;
its final Linux, FP32/BF16 public-CLI and noneditable-wheel gates passed.

| Gate | Fresh result |
|---|---|
| Local focused | 57 passed, 13.76 s |
| Local full, unchanged Windows/Torch 2.3 | 1376 passed, 18 failed, 6 skipped, 238.42 s |
| Linux full, reference oracles enabled | 1396 passed, 4 optional skips, 85.35 s |
| Linux public CPU CI | 249 passed, 3 intentionally deselected, 14.30 s; zero skips/errors/failures |
| Exact workflow Ruff / Black scope | Passed; 16 Black-selected files unchanged after formatting-only repair; 24 randomness tests passed |
| Formal FP32 ordinary | 41 gates passed, maximum absolute error zero, 67 updated tensors |
| Formal BF16 with all optional heads | 43 gates passed, maximum absolute error zero, 305 initial state tensors / 207 updated tensors |
| Original input matrix | Four evaluation + four batch-two training resize cases and slim mode, all exact |
| Final 9bf9a82 Linux full, reference oracles enabled | 1409 passed, 4 optional skips, 78.35 s; zero failures |
| Final 9bf9a82 public CPU CI | 257 passed, 3 private-oracle cases deselected, 15.08 s; JUnit zero skips/errors/failures |
| Final 9bf9a82 full workflow Ruff / Black / diff | Passed; 16 Black-selected files unchanged |
| Final 9bf9a82 FP32 public PD + Thoru lifecycle | 16 exact gates, 14 public commands, maximum error zero |
| Final 9bf9a82 BF16 public PD + Thoru lifecycle | 16 exact gates, 14 public commands, maximum error zero |
| Final 9bf9a82 noneditable wheel | Eight resources, isolated imports, no archive dependency or CWD log |
| Final local documentation/config/trainer/checker/CI contracts | 124 passed, 13.35 s |

Input-matrix evaluation patch counts are 224/84/200/248. Training token shape
is [2,146], patch counts 592/168/404/496; slim 21-image inputs contain 38 training
and 42 inference tokens. The original LF slim oracle was rerun. Evidence JSON
is `rsvla-input-matrix-5101633.json`; raw-log SHA256 is
`1812a84d33f50d3c9d80a7d80083f1c6a834d85f75f821cdfb92d3a07cade720`.
Formal JSON/log stems are `rsvla-parity-5101633-fp32` and
`rsvla-parity-5101633-bf16-aux`. Full/CI log and JUnit stems are
`rsvla-full-5101633` and `rsvla-ci-5101633`.

All 18 local failures match the previously recorded platform boundaries:
one missing Windows `os.getpgid`, seven cluster Bash/WSL tests, eight training
shell-wrapper/WSL tests, one Windows symlink privilege error, and one unavailable
Torch 2.3 `torch.serialization.get_safe_globals`. No RSVLA case failed. Local
skips cover optional OpenDrive map dependencies, POSIX SIGTERM, TensorFlow RNG,
two ReCog planner cases and pinned UniDrive MMCV/OpenCV. The four Linux skips
are OpenDrive map dependencies, TensorFlow RNG, ReCog native planner dependencies
and the pinned UniDrive runtime. These are not advertised as all-platform passes.

Formal fused FP32 also passed 41 exact gates with 67 updated tensors. The
5101633 noneditable wheel passed all eight resource/import-isolation checks;
SHA256 `4b8d38bff3768cfa11a3509e86c10afda1fd68389e08d1dc145d27b7c19c9865`.

The FP32 combined-auxiliary run exposed a gradient mismatch of
`9.313225746154785e-10` in the LD reference-points bias after exact initial
state/forward/loss gates. A bounded same-state/RNG source-only diagnostic
reproduced exactly that mismatch inside the original implementation itself;
all losses stayed `2.8944191932678223`, and source-versus-integrated baseline
gradients were exact. Neither model math nor tolerances were changed. A
deterministic-algorithms diagnostic failed on the original source's first
backward with `upsample_linear1d_backward_out_cuda does not have a deterministic
implementation`. The native LD path uses linear interpolation with
`align_corners=True`; this is a measured upstream CUDA operator limit, not an
integration-math discrepancy. Evidence stems are `rsvla-ld-repeat-5101633` and
`rsvla-ld-repeat-deterministic-5101633`. Exact FP32 optional-head acceptance
passed separately with `--auxiliary --device cpu`, using the same graph:
43 gates, maximum error zero, 305 initial FP32 state tensors and 207 updated
tensors, including the complete LR trace. Evidence is
`rsvla-parity-e352116-cpu-aux-path/parity.json`.
Do not weaken tolerance or retry GPU runs until one happens to pass. The earlier
single-run BF16 GPU pass does not certify repeatable CUDA LD gradients.

The e352116 public CLI rerun passed PD seven-step/middle-checkpoint replay,
online evaluation and offline rescoring. The next strict-negative check exposed
only a harness expectation mismatch: the public provider correctly rejected
`duplicate ground-truth sample_id`, while the harness expected `duplicate sample_id`.
Commit `9bf9a82` accepts these two specific rejection messages; successful exits
or unrelated errors still fail. An actual public-CLI regression covers this
earlier rejection boundary. The final FP32 PD/Thoru rerun passed all 16 gates
and 14 public commands, including strict duplicate/missing coverage rejection.
Both three-sample datasets used unequal 1/2 buckets; periodic step-four cursor
1/1 resumed to step-seven cursor 2/1. All model/optimizer/scheduler/scaler/
gradient/replay state, predictions and offline metrics matched exactly.
BF16 passed the same complete lifecycle, with identical counts and zero error.
Evidence stems are `rsvla-cli-9bf9a82-fp32` and `rsvla-cli-9bf9a82-bf16`.
Their JSON SHA256 values are respectively
`c3fa940a6ba4f77acaa4f734910cd5a4e54d193b0ed3ab241c55b28892e7beb2` and
`ac4b5a9f15e3722ab381bdc559e35e3662ca0518afaf6c6adef51e1d7171a363`.
Final Linux full/CI
logs and JUnit stems are `rsvla-full-9bf9a82` and `rsvla-ci-9bf9a82`.
The rebuilt final wheel passed the same eight resource/import-isolation checks;
SHA256 `bdb2349cdb2810de6216efcc6186f9b8e255175c5a0f9f0ccfbf73dfe8dd98ab`,
log `rsvla-wheel-9bf9a82`. All controller evidence paths above are relative to
the development machine's isolated `.acceptance` directory; they are not shipped
weights or repository artifacts.

## Final whole-branch review corrections

Normal-mode revalidation at `ac3ac9e` passed Linux full 1422 tests (four optional
dependency skips), public CI 270 tests with zero skips, 41 exact native GPU
gates and 16 exact public lifecycle gates. These counts precede the following
final scoring-boundary corrections; they are not substituted for their recheck.

The accepted/default non-slim anchor route now shares the source codec-format
note construction between Processor and standalone scorer, derived from the
explicit action document. Scoring still renders and parses the dataset-owned
history at source precision; it does not decode unrounded raw history or trust
prediction-supplied history. Local real reader/Processor/scorer regressions cover
both explicit and default non-slim selection, rotated history rounded to two
decimals, explicit speed and history-derived speed. Only the external tokenizer
is a lightweight test boundary; this local test is not neural parity evidence.
At corrected snapshot `7210e54`, actual tiny-Qwen non-slim public CLI passed
in both FP32 and BF16: each eight exact gates with maximum error zero and seven
public commands. Three distinct samples with 1/2 buckets trained to step seven;
periodic step-four cursor [1,1] resumed at unchanged horizon to step-seven cursor
[2,1]. Online/offline scores matched and duplicate/missing IDs were rejected.
This follows an actual pre-fix `ac3ac9e` public evaluation failure after successful
train/resume, not merely a test-double reproduction.

Named horizon availability now checks actual `steps * interval` coverage before
the unchanged source index rounding and Torch FP32 reductions. Dense/default
20-step 0.1-second trajectories do not report 3-second metrics; four 0.7-second
steps do not report 3-second coverage, and nine do not report 6.4 seconds.
Covered off-grid horizons retain source rounding, and full 64-step/0.1-second
original metric oracles remain exact. The final local covering evaluation,
processor, reader and documentation suite passed 146 tests. README's obsolete
GPU-pending claim and the TL supervision field description were also corrected.

The non-slim GPU check reuses `rsvla_cli_acceptance.prepare_case` and `run_case`:
generate Thoru normally, set `DATA.SOURCE.PROMPT.query_head_slim=false`,
`TEXT_HISTORY_FRAMES=2` and `TEXT_HISTORY_INTERVAL_SECONDS=0.5` in both generated
train/eval configs, then call the existing lifecycle runner with a new output
directory and real tiny backbone. No production CLI or duplicated runner is added.

The `7210e54` Linux full suite passed 1439 tests with four optional dependency
skips (88.38 s); public CI passed 283 tests with three explicitly deselected
private-oracle cases (27.86 s) and zero JUnit skips/failures/errors. Original
source oracles were enabled in the full run. The rebuilt noneditable wheel passed
all eight resource/import-isolation checks with no archive dependency or CWD log;
SHA256 `79d7aa9c2d8a420318e3cb9a4c7b31cfccd2699cdf4ff667e4ec6eef2ead70a3`.
Candidate archive SHA256 is
`980be2ed4f85256575f5d03036ee220a3c8b6d81ac8ad74330322cc102e7a8f3`.
Evidence uses `.acceptance/rsvla-{full,ci,wheel,legacy-cli}-7210e54` prefixes.
Fresh native FP32 GPU parity passed all 41 gates with maximum error zero.
Legacy CLI JSON SHA256 values are
`6e0de736017e014d20984b668163674314eeddb23621f6241b7fe3198382b1af` (FP32) and
`44cbe5c8412c931e431290f074e68f3f71c8e85f0bb651f8aa010c5432df7c7a` (BF16).
Final standard PD/slim-Thoru reruns also passed in both FP32 and BF16, each
16 exact gates, maximum error zero and 14 public commands. Their JSON SHA256
values are `4bf64632a8a4d77cb737c3fb9ba7eee5887c10babfb3135ab367f87275b5cd86`
(FP32) and `5c7cd7c465dabb924b4292ba0848b5b161288cbdd41d1e21e83fdbec8695f613`
(BF16), at `.acceptance/rsvla-cli-7210e54-{fp32,bf16}/cli-acceptance.json`.
All corrected-snapshot controller jobs completed; the remaining review is scoped
to the final fix diff. Real-asset/full-scale gates remain outside these passes.

Fresh local Windows/Torch 2.3 full regression at `7210e54` finished with
**1419 passed, six skipped, 18 failed in 265.65 s**. Comparing JUnit failure IDs
against `5101633` found the identical 18 platform/dependency failures listed
above, no added/removed failures and no RSVLA failure. The log is
`.review/task5-full-7210e54.log`, SHA256
`86844b82ac5c273f9e2e77d223af34afa324b87d35590b75696d74d4eab1b95d`;
JUnit XML SHA256 is
`091346f055269799e98c5f519a6e0d9af23a417ab859c0204f245a88dd2d2c73`.
This remains a disclosed failing Windows full suite, not an all-platform pass.

## Explicit limits

No trained RSVLA checkpoint, actual Qwen pretrained weights, matched private
action statistics, private PD/Thoru data or nominated PD-to-Thoru warm-start
was available. Real-asset/paper gates remain unavailable. No deployment or
remote push was performed; the branch is retained for review.

Exact replay is scoped to finite known samplers, immutable data, zero workers,
unchanged precision/runtime/world size and source-selected accumulation 1.
CUDA training with the optional LD head and `TRAINER.EXACT_REPLAY: true` is
rejected before model allocation because its source interpolation backward is
nondeterministic even with identical state and RNG. Use
`TRAINER.EXACT_REPLAY: false` for ordinary CUDA LD training, or CPU for exact
replay. CPU exact replay and evaluation remain allowed. The selected PD/Thoru
recipes do not enable LD; restoring complete
replay state cannot make an intrinsically nondeterministic operator deterministic.
Source workers=4, FA2, DeepSpeed ZeRO-2, Liger, distributed launch/performance
and full-scale training are not silently claimed equivalent. Inherited
`norm_first` nested-tensor and LD tensor-to-float diagnostic warnings are
recorded rather than blanket-suppressed or fixed by altering neural operations.
