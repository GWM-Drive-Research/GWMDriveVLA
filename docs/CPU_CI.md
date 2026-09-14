# CPU Contract CI

The `CPU Contracts` workflow validates shared framework behavior without a GPU,
downloaded model weights, a NAVSIM installation, datasets, or CARLA. It runs on
pushes and pull requests to all branches, including the active integration
branches, plus manual dispatch. It does not merge PRs or enable branch protection.

## What Is Covered

`pytest-ci.ini` explicitly lists the required tests for:

- Convention-based model discovery and lazy imports.
- Model/Processor/BaseTrainer contracts, optimizer and scheduler behavior.
- Framework checkpoint validation, restoration, and legacy compatibility.
- Synthetic train/checkpoint/predict/score lifecycle through the public runners.
- Seed application, manifests, sample limits, configuration and documentation.
- Simulation dispatch boundaries without launching a simulator.
- A real two-process CPU Gloo test for record gathering and main-rank output.
- ReCogDrive parity-preflight bookkeeping with synthetic assets, not native inference.

Toy lifecycle tests inject a small fixture model and data loader; they do not
load a released VLA checkpoint or establish real-dataset performance. The toy
fixture is not a standalone public model recipe. Do not substitute an obsolete
toy YAML CLI invocation for these lifecycle tests.

The JUnit gate rejects missing/empty reports and skipped, xfailed, failed or
errored cases. Tests requiring optional native environments remain in the
separate full/server suites; they are not added here only to be skipped.
The CLI smoke steps verify `tools/train.py --help` and `tools/eval.py --help`.
No third public experiment entry point was added.

## Environment and Local Run

GitHub runs Ubuntu 24.04 / Python 3.10 / Torch 2.4.1 CPU. Important test-package
versions are pinned in `requirements-ci.txt`; transitive dependencies are not
a complete lockfile. Actual installed versions are archived with each run.
Use a separate test environment, not a model's existing CUDA environment:

```bash
python -m pip install -r requirements-ci.txt
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python -m pip check
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m pytest -c pytest-ci.ini --junitxml=output/ci/junit.xml
python scripts/ci/check_junit.py output/ci/junit.xml
```

These install commands target Linux. On macOS use a compatible existing Torch
environment for development; Linux Gloo verification remains mandatory in CI.
JUnit validation checks executed cases, not whether someone changed the curated
selection: review changes to `pytest-ci.ini` as changes to the required coverage.

## Lint and Safety

Ruff checks public tools, shared engine/utils, CI helpers and the new parity
preflight files. Black currently checks only the explicitly listed, consistently
formatted new files. Several older shared files do not yet pass Black; this
work does not bulk-format colleagues' code or claim repository-wide formatting.
Exact commands are in `.github/workflows/ci.yml`.

Actions are pinned to full revisions. Permissions are `contents: read`, checkout
does not persist credentials or fetch submodules, and no secret or server SSH
key is required. Jobs time out after 20 minutes; newer runs cancel stale runs on
the same ref. JUnit and dependency versions are retained for seven days, including
on test failure. This is a test gate, not a sandbox for untrusted code.

After the first successful hosted run, an owner can require the exact check name
`CPU contracts (Python 3.10)` in protection rules for the intended target branch.
A workflow file alone does not prevent direct pushes or enforce PR review.

## Verification Record

2026-09-14 local development environment: Python 3.11 / Torch 2.12; 171 tests
passed, one Gloo test explicitly deselected due to the documented Mac limitation.
Scoped Ruff and Black passed. This local subset is not the hosted Linux result;
the workflow runs the complete curated selection with no deselection.

The first hosted run at `761d87e` ran all 172 cases: 171 passed, including real
two-process Gloo, and one legacy-checkpoint assertion failed. Torch 2.4 adds
`verbose=False` to the restored LambdaLR state, while the committed fixture
lacks that logging field. The test now permits only this absent default field;
stored fields, learning rates, steps and unexpected extra keys remain strictly
checked. A regression test rejects changed/missing training state or
`verbose=True`. Neither checkpoint fixtures nor production loading were changed.
At `87b6b11`, hosted [push](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34835843146)
and [PR](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34835847214)
runs both succeeded. Downloaded JUnit evidence confirms 173 passed, zero skipped,
failed or errored cases. Python was 3.10.21 and Torch was 2.4.1+cpu. The initial
failure remains in GitHub's history. Local revalidation passed 172 cases with
the single Gloo case deselected, not skipped in hosted CI.

Those successful runs warned about Node 20 actions being forced onto Node 24.
The workflow now pins the official Node 24 releases (checkout 7.0.1, setup-python
7.0.0, upload-artifact 7.0.1), with each action's `runs.using` verified from its
pinned source. Subsequent runs verify this workflow-only maintenance change.

At `dab16bd`, four lightweight real-IL-validator policy tests were added to the
curated selection. Hosted [push](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34838292825)
and [PR](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34838297856)
runs succeeded; downloaded PR JUnit evidence confirms **177 passed, zero
skipped/failed/errored**. Local revalidation passed 176 with the same one Gloo
case explicitly deselected. These policy tests use tiny tensors/modules, not
GPU training; the independent [real server IL run](experiments/2026-09-14-recogdrive-il-resume.md)
has its own manifests and scope.

At `348ac59`, four reference-source/checkpoint-audit policy tests bring hosted
[PR CI](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34840494265)
to **181 passed, zero skipped/failed/errored**, checked from downloaded JUnit.
Local selection passed 180 with the one Mac Gloo deselection. The new tests
use fixtures, not upstream code or official weights; actual server evidence
is recorded [separately](experiments/2026-09-14-recogdrive-reference-audit.md).

At `3dcba65`, twelve recording-split/export cases bring the hosted selection
to **193 passed, zero skipped/failed/errored**, verified in downloaded
[PR JUnit](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34849230946).
Local selection passed 192 with the same one Mac Gloo deselection. Full NAVSIM
metadata checks ran separately on the server; see the
[research split record](experiments/2026-09-14-navsim-research-split.md).
