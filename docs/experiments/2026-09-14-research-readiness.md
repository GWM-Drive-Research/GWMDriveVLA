# Research readiness validation, 2026-09-14

Runtime code tested: `e58a4de`, based on candidate integrations at `0461527`.
The changes are opt-in RNG handling, manifest evidence and documentation.
No existing model algorithm or model registry was added or changed.

## Executed checks

| Check | Result | Boundary |
|---|---|---|
| Local targeted seed/CLI/DataLoader/documentation tests | 52 passed | Python 3.11, CPU; no released-weight inference |
| Local broad regression selection | 826 passed, 4 skipped, 5 deselected | Not an unconditional full-suite pass |
| Server targeted plus native planner and distributed regression | 99 passed, 2 warnings | Python 3.10.20, Torch 2.4.1+cu121; CUDA hidden for this test run |
| Ruff on eight touched Python files | Passed | Existing untouched native source excluded |
| Black on the two new Python files | Passed, line length 100, Python 3.10 target | Existing files were not wholesale reformatted |
| Transfer receiver-response validation | 8 invalid responses rejected, 2 valid responses accepted | Ignored operational downloader, not a new public CLI |

Local broad selection:

```bash
python -m pytest -q -rs -k \
  'not gloo and not disabled_one_rank_context_rejects_live_backend_mismatch and not map_average_precision_uses_official_numpy_tie_order'
```

The exclusions retain the previously documented Mac Gloo/tie-order limitations.
Skipped checks require OpenDriveVLA map dependencies, UniDriveVLA MMCV/OpenCV,
or ReCogDrive's optional native planner dependencies. The initial local run also
failed because OmegaConf was absent; installing `omegaconf==2.3.0` into a temporary
test-dependency directory resolved it without changing model code or installing
GPU/model packages on the Mac.

Server command, from `~/GWM-Drive-VLA-research-readiness`, using the isolated
`~/miniforge3/envs/recogdrive/bin/python`:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH="$PWD" python -m pytest -q -rs \
  tests/test_randomness.py tests/test_public_runner_wiring.py \
  tests/test_unified_eval_cli.py tests/test_dataloader_max_samples.py \
  tests/test_simulation_dispatch.py tests/test_public_documentation_contract.py \
  tests/test_recogdrive_integration.py tests/test_new_vla_checkpoint.py \
  tests/test_trainer_distributed_records.py tests/test_autovla_grpo_runtime.py \
  tests/test_unidrivevla_temporal_state.py
```

This includes actual two-process Gloo checks and reduced native-planner tests.
The two warnings concern existing framework `torch.load(weights_only=False)`
calls with self-generated test checkpoints, not a weakened official-weight load.
No shared server environment or colleague's model implementation was overwritten.

## NAVSIM training-input check: filter matters

Observed assets under
`/file_system/goosefsx/public_data/navsim_test/navsim-main/download`:

- `trainval_navsim_logs/trainval`: 1,310 `.pkl` files.
- `trainval_sensor_blobs/trainval`: 1,192 top-level log directories.
- Pinned NAVSIM `scene_filter/navtrain.yaml`: 1,192 log names and 103,288 tokens.

Directory counts are not a complete asset audit. The first check selected the
first two route-bearing scenes from a log without the official token filter.
It failed opening:

```text
trainval_sensor_blobs/trainval/2021.06.09.17.37.09_veh-12_04489_04816/CAM_F0/c5db30cdb10952f8.jpg
```

Rechecking the **same log** with official navtrain tokens passed. The initial
failure must not be reported as proof that the official training subset lacks
that image. Arbitrary log frames and released training-token coverage differ.

The successful CPU-only check loaded `cfgs/recogdrive/navsim_il_train.yaml`, set
`RUN.SEED: 0`, and applied these source overrides in memory:

```python
from pathlib import Path
import yaml
from cwmdrivevla.utils.config import load_config

config = load_config("cfgs/recogdrive/navsim_il_train.yaml")
config["RUN"]["SEED"] = 0
asset_root = "/file_system/goosefsx/public_data/navsim_test/navsim-main/download"
filter_path = Path.home() / (
    "recogdrive-deps/navsim-6b8d8f5/navsim/planning/script/config/common/"
    "train_test_split/scene_filter/navtrain.yaml"
)
official = yaml.safe_load(filter_path.read_text())
config["DATA"]["SOURCE"].update(
    LOG_PATH=asset_root + "/trainval_navsim_logs/trainval",
    SENSOR_ROOT=asset_root + "/trainval_sensor_blobs/trainval",
    LOG_NAMES=["2021.06.09.17.37.09_veh-12_04489_04816"],
    TOKENS=official["tokens"],
    FUTURE_FRAMES=official["num_future_frames"],
    MAX_SCENES=2,
)
config["DATALOADER"].update(MAX_SAMPLES=2, NUM_WORKERS=0, SHUFFLE=False)
```

Then `build_dataloader(config, training=True)` and
`ReCogDriveProcessor(config).prepare(batch, training=True)` succeeded for:

| Token | Future pose at 4 s: x, y, heading |
|---|---|
| `84e0560b9f5a5af1` | `16.71316, 6.64300, 0.69024` |
| `3c59740acdca5ee5` | `17.16645, 0.26171, 0.01793` |

Both produced finite pixels `[9,3,448,448]`, history `[1,4,3]`, navigation
`[1,4]`, status `[1,8]` and target `[1,8,3]`. The official filter requires 10
future frames for sample eligibility; the planner target still uses the first
8 poses, at 0.5 s intervals. These are distinct configuration choices.

This verifies two training **inputs**, not an optimizer update, full training
coverage, or a completed training run. Future formal recipes must materialize
the official filter, record its revision/hash, and audit all required files.
`DATA.SPLIT: train` alone does not apply official NAVSIM token selection.

## Remaining research gates

The [research roadmap](../CVPR2027_RESEARCH_PLAN.md) distinguishes engineering
checks, released-weight prediction, upstream parity, full reproduction and
method evidence. Initial primary-paper screening found relevant existing work
on corruption, reasoning reliability and stale-cache driving; no novelty claim
is made for simply combining perturbations and a lightweight gate.

Exact RNG checkpoint resume, sample-ID-stable stochastic inference, full loaded
asset hashing and complete token/route coverage audits remain outstanding.
