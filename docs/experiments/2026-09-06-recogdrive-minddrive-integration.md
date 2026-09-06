# ReCogDrive / MindDrive integration validation, 2026-09-06

## Revision and scope

Base: `origin/codex/fix-release-readiness`, commit
`0d2f3933f573d43e07bc2d906bdc7c6069695536`.
Implementation branch: `feat/recogdrive-minddrive-integration`.

ReCogDrive source: `6b8d8f5e01346c71094651c81dcaf66405dbc04e`.
MindDrive source: `1a4085dab1c20895a0c8d2b67b4f8e65712fa8de`.
Provenance and licenses live in each model's `NOTICE` and `LICENSE` files.

This is a candidate integration, not measured checkpoint or benchmark parity.
No official model weights, datasets, GPU inference/training, CARLA routes,
PDMS scores or paper-result claims were produced.

## Local environment

CPU checks ran on macOS arm64, Python 3.11.15, Torch 2.12.0, NumPy 2.4.6.
Optional test dependencies were installed in a temporary target, not into the
working environments of the existing models. The native planner check used
transformers 4.45.2, diffusers 0.32.2, timm 1.0.12, torchvision 0.27.0,
huggingface-hub 0.36.0 and pytest 8.4.2. These are a local CPU test record,
**not** a validated CUDA environment lock for either full VLM.

## Executed checks

New tests:

```bash
python -m pytest -q tests/test_recogdrive_integration.py \
  tests/test_minddrive_integration.py tests/test_new_vla_checkpoint.py
```

Result: **56 passed**. Covers:

- Convention-based lazy discovery and configuration validation.
- Strict native checkpoint key/shape checks, prefix handling and no partial
  mutation on invalid tensor mappings.
- ReCogDrive prompt, four-pose history, four-way NAVSIM command plus 2+2
  kinematics, target masks/headings, cache dimensions and frozen VLM state.
- Original ReCogDrive planner at reduced dimensions: CPU forward, native
  diffusion loss, backward and DDIM sampling. No released 2B weights involved.
- Shared trainer optimizer update and framework checkpoint resume using an
  injected small planner, explicitly a contract test rather than native parity.
- MindDrive RGB/BGR packing, calibrated pose composition, no second cumulative
  sum, retention of the twenty-point spatial path, temporal reset and failed
  forward recovery, shared prediction JSONL export without GT.
- Original MindDrive collate container unwrapping, lazy CARLA Runner import,
  foreign-MMCV rejection and namespace cleanup after a failed native import.
- Camera path precedence and fallback for the shared NAVSIM reader.

Broad regression command:

```bash
python -m pytest -q -rs -k \
  'not gloo and not disabled_one_rank_context_rejects_live_backend_mismatch and not map_average_precision_uses_official_numpy_tie_order'
```

Result: **801 passed, 2 skipped, 5 deselected**. The two skips need the existing
OpenDriveVLA optional map stack and UniDriveVLA pinned MMCV/OpenCV environment.
This is not an unconditional full-suite pass.

The unfiltered initial run encountered local Gloo process timeouts, missing
OmegaConf, a NumPy-dependent tie-order assertion and dependency doubles left
by older cold-import tests. OmegaConf was added only to the temporary test
target. New native planner tests now run in clean subprocesses, so older
dependency doubles cannot impersonate transformers or Hugging Face packages.

Baseline comparison used an untouched detached worktree at `0d2f393`:

- `test_disabled_one_rank_context_rejects_live_backend_mismatch` also timed out.
- `test_map_average_precision_uses_official_numpy_tie_order` also returned 1.0
  where its assertion expected 0.5 under this NumPy version.
- The distributed prediction test passed with `GLOO_SOCKET_IFNAME=lo0`, but
  Gloo timeout behavior varied between full local runs. Distributed parity
  remains a Linux/server check, not a passed gate here.

The final regression selection excludes the above map assertion and four
distributed tests. No existing test or model was rewritten to make them pass.

Additional checks: Ruff and Black passed for new wrapper/test files;
Wrapper/config/documentation whitespace checks passed; vendored source keeps
its upstream formatting. A source-only wheel built successfully and includes
both licenses/notices, new configs, MindDrive native setup/configs and 46
CUDA/C++ header resources. CUDA extensions themselves were not compiled.

## Change boundaries and next gates

Existing AutoVLA, OpenDriveVLA, UniDriveVLA and DriveMoE model packages are
unchanged. The only shared reader change accepts upstream NAVSIM camera
`.image` paths/RGB arrays when `.camera_path` is absent. Packaging additionally
includes `.h` and `.hpp` resources. Native model math is retained; documented
local source edits only isolate imports and make backbone inputs follow the
actual device. No central registration or second training lifecycle was added.

Server validation is pending; the SSH authentication probe did not succeed.
This record covers local validation only; publishing the feature branch does
not imply a merge, server deployment or completed official-weight reproduction.

Next: review these candidates, resolve isolated GPU environments, pin/download
official weights on the server, pass two-sample real prediction checks, then
100-sample upstream parity. Only then run full NAVSIM or implement MindDrive's
native path-aware CARLA controller and closed-loop benchmark. Follow the
[ReCogDrive guide](../recogdrive_integration.md) and
[MindDrive guide](../minddrive_integration.md) for the separate asset and
training boundaries.
