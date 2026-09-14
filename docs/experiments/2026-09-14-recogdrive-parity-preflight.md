# ReCogDrive 100-token parity preparation, 2026-09-14

Status: **blocked by three missing front-camera images**. The initially missing
reference imports and strict planner loading passed a later
[independent CPU audit](2026-09-14-recogdrive-reference-audit.md); full GPU reference
execution is not yet validated. No 100-token prediction parity, PDMS or training run
was executed. The earlier two-sample prediction smoke remains valid evidence
within its [documented scope](2026-09-14-research-readiness.md).

## What Ran

Dedicated server checkout: `~/GWM-Drive-VLA-research-readiness` on `vlaH20`.
Environment: `~/miniforge3/envs/recogdrive`. Both new checks used CPU only,
`CUDA_VISIBLE_DEVICES=""`, four Torch threads, existing Dataset/Processor code,
and no new packages. No colleague's model, shared dataset implementation or
public data files were changed.

| Check | Observed result |
|---|---|
| Fixed official selection | 100 unique tokens from the pinned navtest file's 12,146 listed tokens |
| Loader coverage | All 100 selected tokens recovered, across 59 logs |
| Planner and VLM main weights | Expected byte counts and SHA256 reverified; no weights deserialized |
| Selected front images | 97 readable/hashable, 3 missing; not 97 decoded/model-tested images |
| Initial actual input preparation | Six samples prepared, then stopped at the seventh, with no replacement |
| Aggregate asset audit | All 100 examined; failed before input processing because 3 images are unavailable |
| Local relevant tests | 43 passed, 2 optional native-dependency tests skipped |
| Server new preflight tests | 18 passed, CPU; not upstream model inference |
| Formatting/lint | New Python files pass Black (100 columns, Python 3.10) and Ruff |

The selected log count does not prove that every official log or sensor exists.
Hashable image bytes do not prove that every image decodes correctly. The script
must still complete actual processing of all 100 after the missing data is resolved.

## Frozen Selection

Upstream source pin: `6b8d8f5e01346c71094651c81dcaf66405dbc04e`.
Filter: `navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml`.
Its server SHA256 was independently matched against the file downloaded from
the [pinned official source](https://raw.githubusercontent.com/xiaomi-research/recogdrive/6b8d8f5e01346c71094651c81dcaf66405dbc04e/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml):

```text
61284edf5003c0291f843ce9817c822ba306609a62d54544223adae3fc7fc9cd
```

Selection ranks every listed official token by `SHA256("0:" + token)` and takes
the first 100, before inspecting assets or predictions. This is a reproducible
parity probe, not the full official benchmark or a specially balanced quality set.
Both attempts produced the same ordered `tokens.json` SHA256:

```text
4a8f96c967dff996bd3cd73a6214152f965408b1d28d2cd8b1b0665450d2f86f
```

Official eligibility parameters are history 4, future 10, frame interval 1,
and route required. The planner still predicts eight poses at 0.5 s. Only the
latest front camera is loaded; current-ego history and numeric status are
retained. This limited sensor audit is not validation of all cameras/LiDAR or
the full default loader's I/O path. No target fields are requested.

## Missing Assets

### Owner-confirmed server paths

The owner supplied the following paths on 2026-09-14. All five directories were
accessible to `pinhan.fu`; directory accessibility is not full asset validation.
Use these explicit roots for subsequent server-local configurations and audits,
without changing portable experiment YAMLs or colleagues' configurations.

| Asset | Confirmed path |
|---|---|
| Test logs | `/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_navsim_logs/test` |
| Test sensors | `/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_sensor_blobs/test` |
| Trainval logs | `/file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_navsim_logs/trainval` |
| Trainval sensors | `/file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_sensor_blobs/trainval` |
| Maps | `/file_system/goosefsx/public_data/dataset/nuplan/dataset/maps` |

The map directory contains `nuplan-maps-v1.0.json` and the Singapore, Boston,
Las Vegas and Pittsburgh map directories. Map loading/version compatibility
has not been tested in this check. Maps do not replace the per-token PDMS
metric cache required by `cfgs/evaluation/navsim/planning_pdms_v1.yaml`.

A fresh CPU audit at `c5da2dc` paired the owner-specified test logs with the
owner-specified test sensors. It again recovered all 100 selected tokens,
then failed on the same three missing images before input preparation. The
token-list SHA256 remains the frozen hash above. Across the **59 selected logs**,
file SHA256 values match the previously used
`/file_system/goosefsx/public_data/dataset/navsim/dataset/navsim_logs/test`
copy exactly; all selected image paths also match. Thus these missing images
are not explained by differences between those selected log copies. This is
not an assertion that both entire datasets are identical or complete.

Both machines retain `output/recogdrive/parity-user-paths-20260914/` with the
failure manifest, `tokens.json` and `selected_assets.json`. The three affected
scene directories were inspected again: each contains `MergedPointCloud` only,
with no `CAM_F0`. A bounded search under the owner's `download/` directory
found no additional copies of those scene directories outside the test sensor
root, and no `.tgz`, `.tar`, `.tar.gz` or `.zip` files within three levels.
This did not scan every image file or inspect inaccessible directories.

The historical `download_test.log` records successful camera archive downloads
and extraction in March 2026, followed by archive removal. It also reports a
metadata-directory failure. Those historical messages do not establish current
file completeness or explain when the camera directories became absent.
No shared data, permissions or downloader were changed; no download was started.

### Exact missing paths

Sensor root:
`/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_sensor_blobs/test`.
Each relative path below is missing under that root:

| Anchor token | Relative image path |
|---|---|
| `1542482ff0ad537e` | `2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/16b05c3122615717.jpg` |
| `23742ff81ee85c96` | `2021.08.30.16.16.44_veh-40_01099_01351/CAM_F0/d7f6fc436aaa5fa5.jpg` |
| `39bcaa3072bc5198` | `2021.06.28.16.29.11_veh-38_01415_01821/CAM_F0/b08f841d655e5831.jpg` |

Directory inspection found only `MergedPointCloud` in all three log directories,
with no camera directory. This observation concerns this root, not every copy
of NAVSIM on the server. The other checked root,
`/file_system/goosefsx/public_data/dataset/navsim/dataset`, contains `maps` and
`navsim_logs`, not another sensor directory. No exhaustive filesystem search
or bulk data download was performed.

Do not replace these tokens, substitute nearby images, pad missing images, or
report a 97-token subset as a successful 100-token run. First locate a complete,
matching sensor root with the data maintainer, or restore authorized source
assets to an agreed project-owned location. Do not overwrite shared public data.

## Reference Environment

During the initial preparation, importing the actual pinned `navsim.agents.recogdrive.recogdrive_agent.ReCogDriveAgent`
failed at `navsim/agents/abstract_agent.py:4`:

```text
ModuleNotFoundError: No module named 'pytorch_lightning'
```

That is the first observed missing dependency, not necessarily the only one.
The original planner also imports NAVSIM reward/scoring modules eagerly, and
its preprocessing has upstream-specific dependencies. Resolve the reference
environment separately and record exact versions before claiming official
parity. Do not stub Lightning, remove upstream imports, weaken checkpoint
validation, or use the integrated planner as its own independent reference.
The shared training architecture does not need to adopt Lightning merely to
install the official reference's import-time requirements.

Follow-up: an isolated reference-only dependency overlay resolved Lightning
and the next missing import, `decord`. All 163 tracked NAVSIM Python/YAML files
match the official source tree, the actual Agent imports, and 347/347 released
planner state entries strictly load on CPU. See the
[reference audit record](2026-09-14-recogdrive-reference-audit.md) for versions,
commands and boundaries. This does not resolve missing input images or prove
full GPU Agent execution, backend matching or prediction parity.

## Reproduce and Artifacts

From the dedicated checkout, after correcting the asset root as needed:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH="$PWD" \
  ~/miniforge3/envs/recogdrive/bin/python scripts/parity/prepare_recogdrive_parity.py \
  --source-root ~/recogdrive-deps/navsim-6b8d8f5 \
  --log-root /file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_navsim_logs/test \
  --sensor-root /file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_sensor_blobs/test \
  --asset-root ~/GWM-Drive-VLA-recogdrive-smoke/weights/recogdrive \
  --output-dir output/recogdrive/parity-preflight-next-attempt \
  --count 100 --selection-seed 0
```

Use a fresh output directory; existing artifacts are intentionally not overwritten.
The script uses trusted NAVSIM pickle logs, verifies selected-token coverage,
records source/asset hashes and keeps failure status. Source Python hashes are
observations of the installed archive, not independent proof of the full source
revision. This turn independently checked only the official filter against GitHub.

Both machines retain these ignored run directories under `output/recogdrive/`:

- `parity-preflight-20260914/`: code `39789d5`, failed after six actual prepared
  inputs; `tokens.json`, partial `inputs.jsonl`, `manifest.json` with failed token.
- `parity-asset-audit-20260914/`: code `b1b1279`, complete selected-asset audit;
  `tokens.json`, `selected_assets.json`, and failure manifest. It has zero newly
  prepared inputs because asset validation now precedes all image processing.
- `parity-asset-recheck-20260914/`: code `348ac59`, fresh recheck after the
  reference-import audit. The same token-list hash and three missing images
  were confirmed across 59 selected logs, with zero newly processed inputs.
- `parity-user-paths-20260914/`: code `c5da2dc`, rechecked with the owner's
  explicitly supplied test-log/test-sensor pair; same 100 tokens and three
  missing images. Selected log bytes match the earlier log-root copy.

Independent reference import and strict planner weight coverage verification
subsequently passed. The next gates remain: all 100 input checks, full GPU
reference execution, matched-backend/RNG prediction comparison, then quality
scoring. A method diagnosis or full training job must not be triggered by this
preparation script.
