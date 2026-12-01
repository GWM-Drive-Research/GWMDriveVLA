# nuScenes

Prepare the original nuScenes split and metadata under your licensed data root.
Readers for different models require different derived records; select the
matching `cfgs/<model>/` experiment rather than sharing incompatible caches.

OpenDriveVLA additionally requires:

1. Split-matched temporal sensor metadata (`SOURCE.ANN_FILE`).
2. The real per-token ego state/history, navigation command and planning targets
   (`SOURCE.CONTEXT_CACHE`). A visual-feature cache cannot replace this context.
3. UniAD features for cached training, or the registered online vision-tower
   assets for online inference (`FEATURE_MODE` in the experiment).

ST-P3 scoring separately needs trajectory, validity-mask and occupancy assets
listed in `cfgs/evaluation/nuscenes/planning_stp3_v1.yaml`.
Retain the sample token and scene association for paired/scenario-level analysis.
See [dataset preparation](../../docs/2.prepare_dataset.md).
