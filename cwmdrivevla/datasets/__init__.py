"""OpenStereo-style explicit Dataset lookup and DataLoader construction."""

from .collate import canonical_collate
from .bench2drive import Bench2DriveDataset
from .config import normalized_config
from .errors import DatasetConfigError, MissingDependencyError
from .multimodal import MultimodalConversationDataset
from .navsim import NAVSIMDataset
from .nuscenes import NuScenesDataset
from .transformed import TransformedDataset
from .transforms import build_dataset_transforms
from .waymo import WaymoDataset
from cwmdrivevla.utils.config import experiment_data_config

DATASETS = {
    "bench2drive": Bench2DriveDataset,
    "multimodalconversation": MultimodalConversationDataset,
    "navsim": NAVSIMDataset,
    "nuscenes": NuScenesDataset,
    "waymo": WaymoDataset,
}


def _canonical_name(value):
    return "".join(character for character in str(value).lower() if character.isalnum()).removesuffix("dataset")


def available_datasets():
    return tuple(DATASETS)


def build_dataset(config):
    value = experiment_data_config(config)
    name = value.get("DATASET", value.get("NAME"))
    constructor = DATASETS.get(_canonical_name(name))
    if constructor is None:
        raise DatasetConfigError(
            f"Unknown Dataset {name!r}; available Datasets: {list(DATASETS)}"
        )
    return constructor(value)


def _limit_dataset(dataset, loader_config):
    max_samples = loader_config.get("MAX_SAMPLES")
    if max_samples is None:
        return dataset
    max_samples = int(max_samples)
    if max_samples <= 0:
        raise DatasetConfigError("DATALOADER.MAX_SAMPLES must be positive")
    if max_samples >= len(dataset):
        return dataset
    try:
        from torch.utils.data import Subset
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required to apply DATALOADER.MAX_SAMPLES"
        ) from exc
    original = dataset
    dataset = Subset(original, range(max_samples))
    for name in ("sample_ids", "scene_ids"):
        values = getattr(original, name, None)
        if callable(values):
            values = values()
        if values is not None:
            setattr(
                dataset,
                name,
                tuple(str(value) for value in values[:max_samples]),
            )
    return dataset


def build_ground_truth_dataset(config):
    """Build the configured Dataset without requesting model input fields."""

    value = normalized_config(config)
    data_config = experiment_data_config(value)
    data_config["INPUTS"] = []
    value["DATA"] = data_config
    loader_config = value.get("DATALOADER", {})
    if not isinstance(loader_config, dict):
        raise DatasetConfigError("DATALOADER configuration must be a mapping")
    return _limit_dataset(build_dataset(value), loader_config)


def build_dataloader(
    config,
    *,
    distributed=False,
    training=False,
):
    try:
        import torch
        from torch.utils.data import DataLoader, DistributedSampler
        from cwmdrivevla.engine.distributed import (
            ContinuousSceneDistributedEvalSampler,
            DistributedEvalSampler,
        )
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required to build a DataLoader; Dataset objects can still be used directly"
        ) from exc
    value = normalized_config(config)
    from cwmdrivevla.utils.randomness import experiment_seed, rank_seed, seed_worker

    base_seed = experiment_seed(value)
    loader_config = value.get("DATALOADER", {})
    if not isinstance(loader_config, dict):
        raise DatasetConfigError("DATALOADER configuration must be a mapping")
    dataset = _limit_dataset(build_dataset(value), loader_config)
    transform = build_dataset_transforms(
        experiment_data_config(value), training=training
    )
    if transform:
        dataset = TransformedDataset(dataset, transform)
    shuffle = bool(loader_config.get("SHUFFLE", value.get("SHUFFLE", False)))
    enabled = bool(getattr(distributed, "enabled", distributed))
    sampler = None
    rank = 0
    if enabled:
        rank = getattr(distributed, "rank", None)
        world_size = getattr(distributed, "world_size", None)
        if rank is None or world_size is None:
            try:
                from torch import distributed as torch_distributed

                rank = torch_distributed.get_rank()
                world_size = torch_distributed.get_world_size()
            except (RuntimeError, ValueError) as exc:
                raise DatasetConfigError(
                    "distributed DataLoader requires an initialized process group"
                ) from exc
        if training:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=0 if base_seed is None else base_seed,
            )
        else:
            eval_sampler = str(loader_config.get("EVAL_SAMPLER", "strided")).lower()
            if eval_sampler == "scene_contiguous":
                sampler = ContinuousSceneDistributedEvalSampler(
                    dataset, rank=rank, world_size=world_size
                )
            elif eval_sampler == "strided":
                sampler = DistributedEvalSampler(
                    dataset, rank=rank, world_size=world_size
                )
            else:
                raise DatasetConfigError(
                    "DATALOADER.EVAL_SAMPLER must be 'strided' or "
                    f"'scene_contiguous', got {eval_sampler!r}"
                )
        shuffle = False
    randomness = {}
    if base_seed is not None:
        randomness = {
            "generator": torch.Generator().manual_seed(rank_seed(base_seed, rank)),
            "worker_init_fn": seed_worker,
        }
    return DataLoader(
        dataset,
        batch_size=int(loader_config.get("BATCH_SIZE", value.get("BATCH_SIZE", 1))),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(loader_config.get("NUM_WORKERS", value.get("NUM_WORKERS", 0))),
        pin_memory=bool(loader_config.get("PIN_MEMORY", False)),
        drop_last=bool(loader_config.get("DROP_LAST", False)),
        collate_fn=canonical_collate,
        **randomness,
    )


__all__ = [
    "DATASETS",
    "available_datasets",
    "build_dataset",
    "build_ground_truth_dataset",
    "build_dataloader",
    "TransformedDataset",
]
