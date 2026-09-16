# Cluster training launchers

These launchers target the **current** framework at
`/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA`, not `GWMDriveVLAv1`.
The scheduler and cache block before `source` is preserved verbatim from the
requested cluster template. Invoke each file with **`bash`**; the unchanged
template deliberately has no shebang.

| Launcher in `scripts/` | `TRAIN_STAGE` | Default Conda environment |
| --- | --- | --- |
| `train_autovla_navsim.sh` | `sft` (default), `grpo` | `cwm-navsim-autovla` |
| `train_opendrivevla_nuscenes.sh` | not applicable | `cwm-navsim-opendrivevla` |
| `train_drivemoe_bench2drive.sh` | `1` (default), `2` | `cwmdrivevla-drivemoe` |
| `train_unidrivevla_nuscenes.sh` | `1` (default), `2` | `cwmdrivevla-unidrivevla` |
| `train_unidrivevla_bench2drive.sh` | `1` (default), `2` | `cwmdrivevla-unidrivevla-b2d` |

UniDriveVLA selects the checked-in **2B** configurations only. A separate Stage 3
training recipe is not supplied by these launchers. All listed environments were
found on the shared filesystem; another cluster must provide compatible
environments or set `TRAIN_CONDA_ENV`.

## Submission pattern

After preparing a **training** local YAML containing the required dataset,
pretrained-weight and predecessor-checkpoint paths, use the selected launcher:

```bash
cd /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
GPU_NUM_PER_NODE=8 \
TRAIN_STAGE=1 \
TRAIN_LOCAL_CONFIG=/absolute/path/to/your/training_local.yaml \
RUN_TAG=drivemoe_stage1_full \
bash scripts/train_drivemoe_bench2drive.sh
```

The local YAML is loaded **after** the base YAML, so its values override the base.
Do not reuse evaluation/smoke YAMLs or validation data as training inputs. GRPO
and later stages require their own reward assets or predecessor checkpoints;
the launcher does not download or generate them.

- Use `DRY_RUN=1` to activate the environment and print the command without
  starting training. This does **not** validate model imports, assets or GPUs.
- Set `TRAIN_EPOCHS` or `TRAIN_MAX_STEPS` only for an intentional override, never
  both. The old implicit 25/100-step smoke cap has been removed.
- Without an override, YAML/model defaults determine duration: AutoVLA SFT 5
  epochs, GRPO 1 epoch; DriveMoE Stage 1/2 21,120/10,560 updates; UniDriveVLA uses
  the selected native configuration's iteration limit. The current OpenDriveVLA
  base configuration falls back to 1 epoch; this is not a claim of full paper
  training parity.
- `TRAIN_RESUME` resumes a supplied checkpoint. `TRAIN_OUTPUT_DIR` overrides the
  output location; otherwise a model/stage/run-tag-specific directory is used.
- `TRAIN_BASE_CONFIG`, `TRAIN_CONDA_ENV`, `TRAIN_PYTHON` and
  `TRAIN_EXTRA_PYTHONPATH` are optional overrides. The default launcher is
  `torchrun`; explicit `TRAIN_PYTHON` uses that interpreter's distributed runner.
- The shared framework's extended training CLI additionally accepts explicit
  `TRAIN_SEED` and `TRAIN_CHECKPOINT_EVERY_STEPS`. Older releases without those
  CLI options must leave them unset.

For multiple nodes, the unchanged template interprets `WORLD_SIZE` as the **node
count** and `RANK` as the **node rank**, not worker count/rank. Supply a reachable
master-node `MASTER_ADDR`, matching `MASTER_PORT`, and a common `RUN_TAG` or
`TRAIN_OUTPUT_DIR` on all nodes. Concurrent independent jobs need distinct ports
and output directories.

Only the launch interface has been checked here. Distributed command wiring does
not establish model-specific DDP parity, complete training prerequisites, or
paper-equivalent results. These scripts do not import `third_party` themselves;
model/runtime independence must still be validated in the selected environment.
