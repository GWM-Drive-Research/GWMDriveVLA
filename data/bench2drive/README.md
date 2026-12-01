# Bench2Drive

Recorded data used for training and live CARLA closed-loop evaluation are
different routes. Select the model's Reader: camera layout, temporal sampling,
ego frame and action/trajectory targets are model-specific.

For live closed loop, provide CARLA 0.9.15, the matching Python API/runtime
dependencies, route XML and a compatible model checkpoint. Use a fresh output
directory and the registered model controller.

See [closed-loop evaluation](../../docs/5.evaluation.md#bench2drive-closed-loop).
