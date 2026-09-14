# NAVSIM candidate research split and asset metadata audit

Date: 2026-09-14. This is a candidate split for new research experiments, not
a replacement for official NAVSIM splits or the team's existing reproduction
recipes. It requires owner review before experiment selection or full training.

## Observed result

The first CPU audit at `f471010` completed on all 1,192 official navtrain logs
and recovered exactly 103,288 official tokens. All selected latest-front-camera
paths resolved to nonempty files; there were zero missing files in this scope.
Source validation checked the pinned upstream Python/YAML tree before importing
and calling the actual upstream `filter_scenes`, one log at a time. No model,
GPU, image decoding or public-data modification was involved.

| Candidate fold | Original recordings | Log segments | Selected tokens | Missing latest-front files |
|---|---:|---:|---:|---:|
| Train | 146 | 1,110 | 92,497 | 0 |
| Development | 16 | 82 | 10,791 | 0 |
| Total official navtrain | 162 | 1,192 | 103,288 | 0 |

The first audit's manifests are preserved in
`output/recogdrive/navtrain-split-20260914/` on the server. Its prototype
source overlays did not explicitly override the base config's split label;
do **not** use those overlays for experiments. The exporter was subsequently
tightened to set `DATA.NAME: navsim`, `DATA.SPLIT: train/dev`, and
`SOURCE.TYPE: scene_log`, clear inherited sample caps and disable development
shuffling. A regression test guards against inheriting a `navtest` label.

The complete audit was rerun at **`3dcba651a89f15a536c9fb2de2b5c9b399bb910d`**,
again with a clean server tree and no GPU. It completed with the same counts,
zero missing latest-front files, and identical hashes for log assignment, both
token lists, source-log inventory and selected-image metadata. Use only the
corrected `output/recogdrive/navtrain-split-verified-20260914/` overlays for
subsequent preparation. Its small manifests, assignments, token lists and YAMLs
are mirrored locally; the 45 MB full selected-image inventory remains on the
server. No images, model weights or checkpoints were downloaded to the Mac.

| Corrected artifact | SHA256 |
|---|---|
| `log_assignment.json` | `e5101866486d7ea1e31c3816b9356819a8567265788e0d578a8956d122e284bf` |
| `train_tokens.txt` | `d3cc4ea98187577ded4d63ccc23377f8192fae7b22da1b922fb3aa1e8e625cea` |
| `dev_tokens.txt` | `1ca143b199286fe6a613dd660bf0baf62895ec611fd43542c6f1c4542f059a1b` |
| `train_source.yaml` | `11520db6dbe9f1f6e81abbca832617df91dac0458e1f5abcd3b1122988804597` |
| `dev_source.yaml` | `50590e18790b576b76de604014791a5e5b213b8a858df259582b698e9c3586c1` |

Local configuration merge with the maintained ReCogDrive inference recipe
confirmed `SPLIT: dev`, 10,791 tokens, 82 logs, future-frame eligibility 10,
no inherited sample cap and `SHUFFLE: false`. This parsed configurations only;
it did not execute the actual Dataset/Processor or score any sample.

Twelve new split/export regression cases are included in CPU CI. At `3dcba65`,
downloaded [hosted PR JUnit](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/actions/runs/34849230946)
confirms 193 passed with zero skipped/failed/errored; the matching push run also
passed. Local curated validation passed 192 with one Mac Gloo case explicitly
deselected. Scoped Ruff and Black passed. These fixture-based tests do not
substitute for the actual server audits above.

## Selection and leakage boundaries

- Input is the pinned official `navtrain.yaml`, not arbitrary trainval frames.
  Its 103,288 unique tokens and 1,192 unique log names are validated.
- A recording is the log filename prefix before the final start/end segment
  fields, for example `2021.06.09.17.37.09_veh-12`. All segments sharing that
  prefix stay together. Unknown naming patterns fail rather than falling back
  to random sample splitting.
- Rank the 162 recording IDs by `SHA256("0:" + recording_id)` and select
  `round(162 * 0.1) = 16` for development. Assignment is written before checking
  image availability; no samples are replaced based on file availability or
  model performance. The requested fraction is by recording, not exactly by
  token count. Input enumeration order does not affect assignment.
- The two folds partition all official navtrain tokens exactly once. Missing,
  extra, duplicate or misassigned tokens fail validation. Official navtest is
  separately checked for token, log and recording overlap; all are zero for
  the pinned filters. Navtest is never used to select this development split.
- Recording separation addresses adjacent-segment overlap; it does not claim
  geographic, city or semantic independence. City/scenario balance has not been
  audited yet.

**Released checkpoints may already have trained on all of navtrain.** Therefore
this development set is held out only from subsequent controlled training,
not necessarily unseen by the released model or its pretrained VLM. Use equal
initialization/data exposure across experimental controls, disclose provenance,
and reserve untouched navtest for final evaluation. Do not report development
results as unseen-test performance or an official paper reproduction.

## Scope of the asset check

The audit uses official history 4, future 10, interval 1 and route requirements.
The planner's eight target poses remain a separate model/task setting. Each
selected anchor's latest `CAM_F0` path is checked for file type and nonzero size.
Each source log is SHA256-hashed. A complete selected-image inventory and
missing-file list are retained, without modifying or dropping tokens.

This does **not** decode images, hash image contents, validate numeric targets,
check all history cameras/LiDAR, read map databases or generate metric caches.
The default shared scene loader can request additional sensor/history assets
beyond the latest front image. Its actual input path still needs testing even
though every latest-front file exists. Accordingly, manifests retain
`training_ready: false` even when the metadata audit completes successfully.
The three known **navtest** image gaps are separate and remain unresolved.

## Reproduce on vlaH20

Use `~/GWM-Drive-VLA-research-readiness` and the existing dedicated ReCogDrive
environment. Data roots are the ones confirmed by the owner. The trusted
upstream pickle logs stay on the server; no weights are required by this audit.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH="$PWD" \
timeout --signal=TERM --kill-after=15s 900s \
  ~/miniforge3/envs/recogdrive/bin/python -u \
  scripts/validation/prepare_navsim_train_dev.py \
  --source-root ~/recogdrive-deps/navsim-6b8d8f5 \
  --source-tree output/recogdrive/reference-audit-20260914/recogdrive-source-tree-96f93c4.json \
  --log-root /file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_navsim_logs/trainval \
  --sensor-root /file_system/goosefsx/public_data/navsim_test/navsim-main/download/trainval_sensor_blobs/trainval \
  --output-dir output/recogdrive/navtrain-split-new-run \
  --dev-fraction 0.1 --seed 0
```

Use a fresh output directory; overwriting a previous run is rejected. A missing
image leaves all tokens in the candidate split and produces a failed audit with
an explicit missing-file report, rather than silently constructing an easier
development set. The 900-second timeout bounds the CPU job; inspect manifest
status rather than assuming that an existing output directory means success.

| Artifact | Purpose |
|---|---|
| `run_manifest.json` | Code/config/source identity, counts, status and output hashes |
| `log_assignment.json` | Recording-consistent log assignment frozen before file checks |
| `train_tokens.txt`, `dev_tokens.txt` | Exact canonical token lists |
| `train_source.yaml`, `dev_source.yaml` | Ignored, machine-local source overrides for maintained scene-log recipes |
| `log_assets.jsonl` | Hash and size of every processed source log |
| `selected_assets.json`, `missing_assets.json` | Full latest-front file metadata inventory and explicit gaps |
| `loader.log` | Upstream loader diagnostics |

Overrides are not complete training/evaluation recipes. Apply one after the
model recipe and asset-path overrides, never both folds together. Do not append
an old two-token smoke override afterward. `RUN.MODE`, `RUN.SEED`, optimization,
model assets, task fields and evaluation protocols remain the caller's job.
Selection seed 0 does not automatically set training/inference random seeds.
Canonical token-list order identifies the set; it does not by itself force
the existing upstream loader or distributed sampler to execute that order.

## Next experiment gates

1. Review this candidate assignment and audit city/scenario coverage before
   fixing it for experiments; do not change it in response to measured gains.
2. Freeze at most 100 development anchors independently of model outputs and
   run actual decode/Processor checks, including targets for training probes.
3. Verify the full shared training input path, then run bounded short training
   on the train fold. Keep the developer's feasibility checkpoints separate
   from official initialization and paper baselines.
4. Build/verify a metric cache for these development tokens before PDMS scoring;
   an official navtest cache cannot stand in for navtrain-derived development.
5. Compare baseline, equal-budget fine-tuning and the proposed diagnostic or
   method under the same split, assets, seeds and compute budget. No innovation
   or improvement has been demonstrated by this data preparation alone.

The helper lives under `scripts/validation/`, not a new public `tools/`
entrypoint. No registry, colleague-owned model change or shared-reader behavior
change was introduced.
