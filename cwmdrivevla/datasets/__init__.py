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

DATASETS = {
    "bench2drive": Bench2DriveDataset,
    "multimodalconversation": MultimodalConversationDataset,
    "navsim": NAVSIMDataset,
    "nuscenes": NuScenesDataset,
    "waymo": WaymoDataset,
}


def _canonical_name(value):
    return "".join(character for character in str(value).lower() if character.isalnum()).removesuffix("dataset")


def _dataset_config(config):
    value = normalized_config(config)
    nested = value.get("DATA_CONFIG")
    if isinstance(nested, dict):
        return nested
    # Dataset files intentionally use top-level keys, while evaluation files use
    # DATA for benchmark metadata and sidecars.  After config composition the
    # explicit top-level DATASET must therefore take precedence over evaluator
    # DATA; otherwise the evaluator section is mistaken for the physical reader.
    if "DATASET" in value:
        return value
    nested = value.get("DATA")
    if isinstance(nested, dict):
        return nested
    return value


def available_datasets():
    return tuple(DATASETS)


def build_dataset(config):
    value = _dataset_config(config)
    name = value.get("DATASET", value.get("NAME"))
    constructor = DATASETS.get(_canonical_name(name))
    if constructor is None:
        raise DatasetConfigError(
            f"Unknown Dataset {name!r}; available Datasets: {list(DATASETS)}"
        )
    return constructor(value)


def build_dataloader(
    config,
    *,
    distributed=False,
    training=False,
):
    try:
        from torch.utils.data import DataLoader, DistributedSampler, Subset
        from cwmdrivevla.engine.distributed import (
            ContinuousSceneDistributedEvalSampler,
            DistributedEvalSampler,
        )
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required to build a DataLoader; Dataset objects can still be used directly"
        ) from exc
    value = normalized_config(config)
    loader_config = value.get("DATALOADER", {})
    if not isinstance(loader_config, dict):
        raise DatasetConfigError("DATALOADER configuration must be a mapping")
    dataset = build_dataset(value)
    max_samples = loader_config.get("MAX_SAMPLES")
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples <= 0:
            raise DatasetConfigError("DATALOADER.MAX_SAMPLES must be positive")
        if max_samples < len(dataset):
            original = dataset
            dataset = Subset(original, range(max_samples))
            sample_ids = getattr(original, "sample_ids", None)
            if callable(sample_ids):
                sample_ids = sample_ids()
            if sample_ids is not None:
                dataset.sample_ids = tuple(
                    str(sample_id) for sample_id in sample_ids[:max_samples]
                )
            scene_ids = getattr(original, "scene_ids", None)
            if callable(scene_ids):
                scene_ids = scene_ids()
            if scene_ids is not None:
                dataset.scene_ids = tuple(
                    str(scene_id) for scene_id in scene_ids[:max_samples]
                )
    transform = build_dataset_transforms(_dataset_config(value), training=training)
    if transform:
        dataset = TransformedDataset(dataset, transform)
    shuffle = bool(loader_config.get("SHUFFLE", value.get("SHUFFLE", False)))
    enabled = bool(getattr(distributed, "enabled", distributed))
    sampler = None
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
                dataset, num_replicas=world_size, rank=rank, shuffle=shuffle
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
    return DataLoader(
        dataset,
        batch_size=int(loader_config.get("BATCH_SIZE", value.get("BATCH_SIZE", 1))),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(loader_config.get("NUM_WORKERS", value.get("NUM_WORKERS", 0))),
        pin_memory=bool(loader_config.get("PIN_MEMORY", False)),
        drop_last=bool(loader_config.get("DROP_LAST", False)),
        collate_fn=canonical_collate,
    )


__all__ = [
    "DATASETS",
    "available_datasets",
    "build_dataset",
    "build_dataloader",
    "TransformedDataset",
]
