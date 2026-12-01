# Local path overrides

Copy the relevant `local/*.yaml` file to an untracked `local.yaml` and edit its
paths. For validation, create a separate `local.val.yaml` with validation
metadata, context and feature paths. Merge it **after** the complete model recipe:

The two OpenDriveVLA examples select the cached-feature route explicitly:
`opendrivevla_nuscenes_train.yaml` uses training caches and
`opendrivevla_nuscenes_val.yaml` uses validation caches. For online UniAD features,
keep `FEATURE_MODE: online` from the inference recipe and prepare its native
perception checkpoint and environment as described in the dataset guide.

```bash
python tools/eval.py --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config local.val.yaml --predict-only --output-dir output/validation_predictions
```

The example evaluates the original native model directory in `MODEL.MODEL_PATH`.
To evaluate a shared framework training run, add
`--checkpoint output/opendrivevla_train/checkpoint.pt`; keep `MODEL.MODEL_PATH`
as the original model/processor directory.

Repeated `--config` values are deep-merged from left to right. Overrides change
only the fields you supply; keep preprocessing, dtype, time intervals and
decoding settings from the experiment being reproduced.

For scoring, supply the benchmark evaluator config and its real ground-truth
or metric-cache assets. Example paths under `/datasets` and `/models` are
conventions for your own machine, not download locations.
