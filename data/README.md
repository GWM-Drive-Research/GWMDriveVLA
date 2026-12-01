# Dataset assets

Only preparation instructions belong in this directory in Git.

- [nuScenes](nuscenes/README.md): temporal metadata, real ego-context cache, optional vision features and evaluator assets.
- [NAVSIM](navsim/README.md): scene logs, sensor blobs, maps and official metric cache.
- [Bench2Drive](bench2drive/README.md): recorded training data, route metadata and CARLA runtime assets.

Obtain data from its original distributor. Point an untracked `local.yaml` to
your storage or create local symlinks to these conventional directories.
Do not commit those symlinks or the underlying data to the source repository.
