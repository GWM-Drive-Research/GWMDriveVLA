# UniDriveVLA Dataset ground-truth evaluation validation

Date: 2026-08-31

## Outcome

The unified `tools/eval.py` path now performs distributed UniDriveVLA
prediction and immediate nuScenes map/motion scoring without a separate
framework-generated `perception_ground_truth.pkl`. The official info Dataset
is the single source for model inputs and map/motion targets.

This record validates the implementation boundary and a two-sample two-GPU
run. It does not claim reproduction of the paper's full 6019-sample numbers.

## Implemented boundary

- Combined prediction/scoring gathers compact canonical targets from every
  distributed rank and gives them only to evaluation configs that explicitly
  declare `DATA.GROUND_TRUTH_SOURCE: dataset`.
- Target collection itself is also conditional on that opt-in, so protocols
  backed by an explicit official GT asset do not pay the distributed memory
  cost.
- Offline rescoring accepts the experiment configs together with
  `--predictions`, constructs a target-only Dataset, skips images, model input
  transforms, model construction, and checkpoint loading, and still checks
  full split coverage.
- Explicit protocol `DATA.GROUND_TRUTH` assets continue to take precedence.
  Detection, tracking, NAVSIM, and other external scorers do not receive the
  Dataset provider accidentally.
- The official UniDriveVLA motion boundary is preserved exactly: object
  translations are in global nuScenes coordinates, while future trajectories
  remain in the current nuScenes LiDAR frame. Records identify this as
  `nuscenes_motion_official` with separate translation/trajectory coordinate
  metadata.
- Official motion class folding and class ranges are applied on both prediction
  and target sides. Range filtering uses the ego origin after `lidar2ego`, as
  the upstream nuScenes conversion/evaluator does. Official NumPy tie ordering
  is used for vector-map AP.

## Development-machine assets

Repository:

```text
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
```

Raw nuScenes root:

```text
/file_system/goosefsx/public_data/nuScenes
```

Complete official val assets (6019 records each):

```text
third_party/unidrivevla/nuScenes/data/infos/nuscenes_infos_val.pkl
third_party/unidrivevla/nuScenes/data/infos/vad_nuscenes_infos_temporal_val.pkl
third_party/unidrivevla/nuScenes/data/kmeans/kmeans_det_900.npy
third_party/unidrivevla/nuScenes/data/kmeans/kmeans_map_100.npy
third_party/unidrivevla/nuScenes/data/kmeans/kmeans_motion_6.npy
```

Released model assets:

```text
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Nusc_Base_Stage1
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/occvae_latest.pth
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Stage3_Nuscenes_2B.pt
```

## Validation evidence

### Full-val target-only construction

The complete official val info was loaded without model inputs. The Dataset
contained 6019 unique IDs; both the first and last records exposed map and
motion evaluation targets, and camera images remained unloaded.

```text
FULL_VAL_TARGET_ONLY_PASS 6019
```

### Independent ground-truth comparison

For both smoke samples, nuScenes `PredictHelper` independently reconstructed
the official six-second agent futures from the raw devkit tables. Framework
targets matched all 29 and 28 filtered agents respectively.

```text
sample 1: max center delta 1.8052697418685596e-06 m
          max trajectory delta 1.8061780053812981e-06 m
sample 2: max center delta 1.8713363282273109e-06 m
          max trajectory delta 1.8067030040924692e-06 m
GROUND_TRUTH_PARITY_PASS
```

### Two-GPU inference and immediate scoring

The smoke override used `MAX_SAMPLES: 2` and `EVAL_SAMPLER: strided` solely so
both ranks processed one sample. Full official evaluation must retain the
public `scene_contiguous` sampler because UniDriveVLA is temporal.

Output:

```text
output/smoke/unidrive_gt_provider_2gpu_20260831_g
```

The manifest reports `world_size: 2`, `status: completed`, and two predictions.
The same invocation wrote both map and motion metric files. Smoke metrics were:

```text
map:       0.27160493827160487
divider:   0.4444444444444444
boundary:  0.3703703703703703
crossing:  0.0

car EPA:   0.3404255319148936
car ADE:   0.7328378012353276
car FDE:   0.8933114043055264
car MR:    0.19697374089994546
ped EPA:   0.0
ped ADE:   2.7582599303934083
ped FDE:   5.293080774359719
ped MR:    1.0
```

These values describe only two samples and are not paper-comparable.

The earlier two-GPU prediction file was also rescored through the final
target-only Dataset path at:

```text
output/smoke/unidrive_gt_provider_rescore_20260831_f
```

All values matched that prediction file's original online metrics exactly,
which validates online/offline scoring equivalence.

The fresh final run above was not bitwise identical to the earlier inference
run: its prediction JSON hash changed, including map and planning outputs that
are independent of the range-filter correction. Consequently its motion smoke
metrics also moved slightly. This is upstream GPU/model run-to-run numerical
variation, not a scoring-path discrepancy. The record therefore establishes
official protocol parity for fixed predictions and targets, but does not claim
bitwise deterministic inference across independent runs.

### Official metric-code comparison

The same predictions and targets were passed directly to the upstream
UniDriveVLA map `AP.py`/`distance.py` and motion `motion_utils.py` algorithms.
Every reported map AP, EPA, ADE, FDE, and miss-rate value had absolute delta
`0.0` against the framework output.

### Regression suite

Focused coordinate/range/tie-order tests:

```text
4 passed
```

The complete test-file set was split into three invocations after the
development machine twice stalled in its shared-storage wait state during a
single monolithic pytest process. The three disjoint groups completed with:

```text
184 passed, 16 warnings
76 passed
421 passed, 1 skipped
total: 681 passed, 1 skipped
```

## Full-val local override

Keep this machine-specific file outside version control, for example
`cfgs/local/unidrivevla_nuscenes_val.yaml`:

```yaml
DATA:
  ROOT: /file_system/goosefsx/public_data/nuScenes
  SOURCE:
    TYPE: unidrive_info
    ANN_FILE: /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/third_party/unidrivevla/nuScenes/data/infos/nuscenes_infos_val.pkl
    CONTEXT_CACHE: /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/third_party/unidrivevla/nuScenes/data/infos/vad_nuscenes_infos_temporal_val.pkl
    CONTEXT_FIELDS: [gt_ego_his_trajs]

MODEL:
  ASSET_ROOT: /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/third_party/unidrivevla/nuScenes
  ASSETS:
    VLM: /file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Nusc_Base_Stage1
    OCCVAE: /file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/occvae_latest.pth
    DATA_INFOS: /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/third_party/unidrivevla/nuScenes/data/infos
  CHECKPOINT: /file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA/UniDriveVLA_Stage3_Nuscenes_2B.pt
```

Do not add `MAX_SAMPLES` or change `EVAL_SAMPLER` in the full run.

## Full-val cluster command

```bash
source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate
conda activate cwmdrivevla-unidrivevla

cd /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA

torchrun \
  --nproc_per_node="$GPU_PER_NODE" \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  tools/eval.py \
  --config cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml \
  --config cfgs/local/unidrivevla_nuscenes_val.yaml \
  --eval-config cfgs/evaluation/nuscenes/map_official_v1.yaml \
  --eval-config cfgs/evaluation/nuscenes/motion_official_v1.yaml \
  --output-dir output/unidrivevla_nuscenes_val
```

Rank zero writes `predictions.jsonl`, both files under `metrics/`, the metrics
index, and `run_manifest.json`. No second manual scoring command is required.
