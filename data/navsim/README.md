# NAVSIM

Provide scene logs, sensor blobs, the correct nuPlan map version, and the
official metric cache for the exact evaluation split. Configure `LOG_PATH`
and `SENSOR_ROOT` through a local override and metric-cache paths through the
chosen evaluation YAML.

Feature caches are model-specific: match the VLM/adapter, preprocessing,
condition, split and token list. A cached feature is not an official score.
Do not silently substitute a partial split for a full benchmark.

See [dataset preparation](../../docs/2.prepare_dataset.md) and
[evaluation](../../docs/5.evaluation.md).
