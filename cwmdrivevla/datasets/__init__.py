"""OpenStereo-style explicit Dataset lookup and DataLoader construction."""

from .collate import canonical_collate
from .bench2drive import Bench2DriveDataset
from .config import normalized_config
from .errors import DatasetConfigError, MissingDependencyError
from .multimodal import MultimodalConversationDataset
from .navsim import NAVSIMDataset
from .nuscenes import NuScenesDataset
from .pd import PDDataset
from .thoru import ThoruDataset
from .transformed import TransformedDataset
from .transforms import build_dataset_transforms
from .waymo import WaymoDataset
from cwmdrivevla.utils.config import experiment_data_config

DATASETS = {
    "bench2drive": Bench2DriveDataset,
    "multimodalconversation": MultimodalConversationDataset,
    "navsim": NAVSIMDataset,
    "nuscenes": NuScenesDataset,
    "pd": PDDataset,
    "thoru": ThoruDataset,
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
    for name in ("sample_ids", "scene_ids", "bucket_ids", "source_shard_ids"):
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
        from torch.utils.data import DataLoader, DistributedSampler, RandomSampler
        from cwmdrivevla.engine.distributed import (
            ContinuousSceneDistributedEvalSampler,
            DistributedEvalSampler,
        )
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required to build a DataLoader; Dataset objects can still be used directly"
        ) from exc
    value = normalized_config(config)
    from cwmdrivevla.utils.randomness import (
        experiment_seed, rank_seed, seed_worker, training_sampler_seed,
    )

    base_seed = experiment_seed(value)
    sampler_seed = training_sampler_seed(value) if training else 0
    loader_config = value.get("DATALOADER", {})
    if not isinstance(loader_config, dict):
        raise DatasetConfigError("DATALOADER configuration must be a mapping")
    dataset = build_dataset(value)
    native_sampling = training and str(loader_config.get("TRAIN_SAMPLER", "distributed")).lower() == "rsvla_source"
    if isinstance(dataset, (PDDataset, ThoruDataset)) and training:
        from .pd.index import split_name

        if split_name(dataset.split) != "train":
            raise DatasetConfigError("PD/Thoru training DataLoader requires the training split")
        source_options = experiment_data_config(value).get("SOURCE", {})
        mixing_requested = any(key in source_options for key in (
            "MIX_STRATEGY", "INTERLEAVE_PROBS", "BUCKET_ORDER", "SHUFFLE_BUFFER_SIZE"))
        if mixing_requested and not native_sampling:
            raise DatasetConfigError("Native SOURCE sampling settings require TRAIN_SAMPLER=rsvla_source")
    if not native_sampling:
        dataset = _limit_dataset(dataset, loader_config)
    transform = build_dataset_transforms(
        experiment_data_config(value), training=training
    )
    if transform:
        dataset = TransformedDataset(dataset, transform)
    shuffle = bool(loader_config.get("SHUFFLE", value.get("SHUFFLE", False)))
    enabled = bool(getattr(distributed, "enabled", distributed))
    sampler = None
    rank, world_size = 0, 1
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
                seed=sampler_seed,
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
    batch_size = int(loader_config.get("BATCH_SIZE", value.get("BATCH_SIZE", 1)))
    worker_options = dict(
        num_workers=int(loader_config.get("NUM_WORKERS", value.get("NUM_WORKERS", 0))),
        pin_memory=bool(loader_config.get("PIN_MEMORY", False)),
        collate_fn=canonical_collate,
        **randomness,
    )
    if training:
        from .samplers import GroupInBatchSampler, SamePromptSampler, SequenceAugmentedDataset

        policy = str(loader_config.get("TRAIN_SAMPLER", "distributed")).lower()
        seed = sampler_seed
        if policy == "rsvla_source":
            from .pd.sampling import NativeSourceSampler

            source_config = experiment_data_config(value).get("SOURCE", {})
            buffer_size = int(source_config.get("SHUFFLE_BUFFER_SIZE", 0))
            if bool(loader_config.get("SHUFFLE", value.get("SHUFFLE", False))) and not buffer_size:
                raise DatasetConfigError("rsvla_source SHUFFLE requires explicit SOURCE.SHUFFLE_BUFFER_SIZE")
            sampler = NativeSourceSampler(
                dataset, strategy=source_config.get("MIX_STRATEGY", "concat"),
                probabilities=source_config.get("INTERLEAVE_PROBS"),
                bucket_order=source_config.get("BUCKET_ORDER"), seed=seed,
                shuffle_buffer_size=buffer_size, rank=rank, world_size=world_size, training=True,
                max_samples=loader_config.get("MAX_SAMPLES"),
            )
            shuffle = False
        elif policy == "same_prompt":
            sampler = SamePromptSampler(dataset, seed=seed,
                shuffle=bool(loader_config.get("SHUFFLE", value.get("SHUFFLE", False))))
            shuffle = False
        elif policy == "group_in_batch":
            if loader_config.get("DROP_LAST", False):
                raise DatasetConfigError("group_in_batch emits full infinite batches; DROP_LAST must be false")
            batch_sampler = GroupInBatchSampler(
                dataset, batch_size=batch_size, rank=rank, world_size=world_size, seed=seed,
                sequences_split_num=loader_config.get("SEQUENCES_SPLIT_NUM", 1),
                data_aug_conf=loader_config.get("DATA_AUG_CONF"),
            )
            return DataLoader(SequenceAugmentedDataset(dataset), batch_sampler=batch_sampler, **worker_options)
        elif policy != "distributed":
            raise DatasetConfigError(f"Unknown DATALOADER.TRAIN_SAMPLER {policy!r}")
        if sampler is None and shuffle and (base_seed is not None or "SAMPLER_SEED" in loader_config):
            # Sample order and worker seeds have different explicit overrides.
            sampler = RandomSampler(
                dataset, generator=torch.Generator().manual_seed(sampler_seed)
            )
            shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=bool(loader_config.get("DROP_LAST", False)),
        **worker_options,
    )


__all__ = [
    "DATASETS",
    "available_datasets",
    "build_dataset",
    "build_ground_truth_dataset",
    "build_dataloader",
    "TransformedDataset",
]
