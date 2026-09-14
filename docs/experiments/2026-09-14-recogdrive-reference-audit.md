# ReCogDrive independent reference audit, 2026-09-14

## Result

**PASS: pinned reference source, real Agent import and strict released planner
loading on CPU.** Runtime code: `348ac59f3845b6e99b0275cba74b73a400398b18`.
The dedicated server checkout was clean. No native or colleague-owned model,
shared dataset, pretrained asset or public data file was modified.

| Check | Result |
|---|---|
| Upstream source/config comparison | 163 files match their pinned Git blob IDs, including all 127 NAVSIM Python files |
| Unexpected reference Python files | None |
| Actual upstream `ReCogDriveAgent` import | Passed from the pinned source directory, no stub or import removal |
| Released full-size small-DiT planner | Constructed from the original upstream config factory, on CPU |
| Official checkpoint coverage | 347/347 state entries; zero missing/unexpected/shape-mismatched entries |
| Strict load and tensor-state identity | Passed; full loaded state matches the released planner tensors |
| GPU usage / VLM load / predictions / PDMS | Not run by this audit |
| Entire CPU audit duration | 22.661 seconds |

This is not construction/execution of the full GPU Agent, official prediction
parity, a complete scoring environment, training or a quality result. The
reference is the actual upstream planner, not the integrated planner used as
its own oracle. The previous [real IL/resume check](2026-09-14-recogdrive-il-resume.md)
is a separate framework training result.

## Reference dependency isolation

The base `~/miniforge3/envs/recogdrive` environment was left unchanged. Added
packages live only in `~/recogdrive-deps/reference-imports-20260914` (51 MB on
disk), activated through `PYTHONPATH` for reference commands:

| Package | Version |
|---|---|
| pytorch-lightning | 2.4.0 |
| torchmetrics | 1.4.2 |
| lightning-utilities | 0.11.9 |
| decord | 0.6.0 |

These are locally selected and tested reference-import pins, **not** a claim
that the upstream repository supplied a complete version lock. Release metadata
is available for [Lightning 2.4.0](https://pypi.org/project/pytorch-lightning/2.4.0/)
and [TorchMetrics 1.4.2](https://pypi.org/project/torchmetrics/1.4.2/).
The pinned file is
[requirements-recogdrive-reference.txt](../../scripts/parity/requirements-recogdrive-reference.txt).
The existing environment supplies Python 3.10.20, Torch 2.4.1+cu121,
Transformers 4.45.2, timm 1.0.12, diffusers 0.32.2 and NumPy 1.26.4, plus NAVSIM
and nuPlan dependencies recorded by earlier runs. This overlay is not a
standalone replacement for those dependencies or platform requirements.

Installation used the Tsinghua PyPI index and `--no-deps --target` after a
dependency-resolution dry run confirmed the first three packages would not
require base-environment upgrades. The initial import then exposed missing
`decord`; installing its wheel into the same overlay resolved that failure.
No import was patched or suppressed. A fresh base-only process confirmed all
four modules remained absent unless the overlay was explicitly selected.

For a fresh overlay on an equivalent base environment:

```bash
~/miniforge3/envs/recogdrive/bin/python -m pip install \
  --no-deps --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --target ~/recogdrive-deps/reference-imports-20260914 \
  -r scripts/parity/requirements-recogdrive-reference.txt
```

## Source and checkpoint identity

Source root: `~/recogdrive-deps/navsim-6b8d8f5`.
Official commit: `6b8d8f5e01346c71094651c81dcaf66405dbc04e`.
Its root Git tree is `96f93c464e4789187ec559e194fa0db3e151f3c9`, obtained from the
[official commit metadata](https://api.github.com/repos/xiaomi-research/recogdrive/git/commits/6b8d8f5e01346c71094651c81dcaf66405dbc04e).
The complete recursive tree was downloaded from GitHub by tree SHA. The audit
rejects truncated/wrong-tree manifests, unexpected Python files, source
symlinks, missing files and changed Git blob contents. It checks tracked
`.py`, `.yaml` and `.yml` files under `navsim/`, not the entire repository,
all external packages or checkpoint-local VLM code.

The trusted released planner is checked for exact size and SHA256 **before**
its pickle payload is loaded: 412,357,272 bytes,
`4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443`.
Every `state_dict` key must start with `agent.action_head.`. No unmatched tensor
is silently filtered out, despite the original Agent initializer allowing
partial loads. The stricter audit does not modify that initializer.
Loaded full planner tensor-state SHA256:
`6a9b7ba9ab68c4896a936a89ae40ba6c9deb7ebcd26d2d4c97b614608dee7037`.

## Re-run and retained evidence

The machine-readable `report.json`, pinned commit metadata and recursive tree
JSON are retained on both machines under
`output/recogdrive/reference-audit-20260914/`, excluded from Git. No weights
were transferred to the Mac. The small audit script, pins, tests and this record
are tracked. From `~/GWM-Drive-VLA-research-readiness` on vlaH20:

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
export PYTHONPATH="$HOME/recogdrive-deps/reference-imports-20260914:$HOME/recogdrive-deps/navsim-6b8d8f5:$PWD"
timeout --signal=TERM --kill-after=15s 180s \
  ~/miniforge3/envs/recogdrive/bin/python -u \
  scripts/parity/audit_recogdrive_reference.py \
  --source-root ~/recogdrive-deps/navsim-6b8d8f5 \
  --source-tree output/recogdrive/reference-audit-20260914/recogdrive-source-tree-96f93c4.json \
  --asset-root ~/GWM-Drive-VLA-recogdrive-smoke/weights/recogdrive \
  --output-dir output/recogdrive/reference-audit-new-run
```

Use a new output directory. The validator is a maintainer audit under
`scripts/parity/`; public entrypoints remain `tools/train.py` and `tools/eval.py`.
Its four new lightweight regression tests cover source identity, missing/extra
files, path boundaries, and strict checkpoint coverage using fixtures. Local
curated tests passed 180 with one Mac Gloo deselection; hosted PR CI at
`348ac59` passed 181 with zero skips/failures/errors, confirmed by downloaded JUnit.

## Remaining data blocker and handoff

The frozen 100-token selection must not change. A fresh full asset audit at
`348ac59` again recovered all 100 tokens across 59 logs, then failed before
processing inputs because the same three front images were missing. Both
machines retain `output/recogdrive/parity-asset-recheck-20260914/`, including
the failure manifest and complete selected-asset report. The token-list SHA256
remains `4a8f96c967dff996bd3cd73a6214152f965408b1d28d2cd8b1b0665450d2f86f`.
The exact missing paths are listed in the
[parity input audit](2026-09-14-recogdrive-parity-preflight.md#missing-assets).
Further read-only discovery found:

- `/file_system/goosefsx/public_data/navsim_test/navsim_dataset/dataset/sensor_blobs/test`
  exists but is empty; none of the three files is present.
- `/file_system/goosefsx/public_data/dataset/navsim/dataset` provides maps/logs,
  not another sensor copy within the inspected directory layout.
- `/file_system/goosefsx/public_data/navsim_test/navsim-v1.1` is owned by root
  with mode `0700`. Directory search returned `Permission denied`; its contents
  were not inspected. It is **not known** to contain the missing images.

No permission change, privileged access, colleague-home scan or bulk archive
download was attempted. Please ask the data maintainer for an authorized,
readable sensor root containing the three exact relative paths, or for those
files to be restored into an agreed project-owned data directory. Preserve
relative paths, sample IDs and asset provenance; do not alter shared public data.

After resolution, rerun the full 100-token asset and actual-input preparation
checks. Only then proceed to matched-input/backend/RNG official-versus-platform
prediction comparison. Successful import and planner loading alone are not
enough to start or claim that comparison.
