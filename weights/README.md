# Model assets

No checkpoint, backbone, codebook, action-space statistics or feature tensor is
bundled with this source candidate. Obtain each asset from its original
distribution and comply with the associated license.

Use `MODEL.ASSET_ROOT`, `MODEL.MODEL_PATH`, `MODEL.CHECKPOINT` or the model's
documented fields in a local override. These fields are model-specific; they
are not interchangeable. Keep the source revision and checkpoint identity
alongside experiment records.

Qwen-Drive needs the registered backbone/processor plus the intended
`planner-sft` or `planner-rl` asset. WAM-Flow needs its separate Fudoki and
WAM-Flow assets.

Framework training outputs are separate from native model assets. The generic
training entry writes `checkpoint.pt`, loaded with `--resume` for training or
`--checkpoint` for open-loop evaluation. DriveBase reproduction writes native
`final.pt` (and adaptation `final_LoRA.pt`); use the fields and resume procedure
in [its guide](../docs/6.drivebase.md).

See the [model zoo](../docs/1.model_zoo.md) for supported checkpoint routes.
