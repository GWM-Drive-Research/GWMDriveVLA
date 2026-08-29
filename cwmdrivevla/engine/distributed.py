"""Small torchrun runtime for synchronized custom Trainer lifecycles."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Iterable, Iterator, Sequence

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


@dataclass(frozen=True, slots=True)
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str | None

    @property
    def is_main(self) -> bool:
        return self.rank == 0


class DistributedEvalSampler(Sampler[int]):
    """Shard evaluation indices without padding or duplication."""

    def __init__(self, dataset: Any, *, rank: int, world_size: int) -> None:
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = int(world_size)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        size = len(self.dataset)
        if self.rank >= size:
            return 0
        return (size - 1 - self.rank) // self.world_size + 1


class ContinuousSceneDistributedEvalSampler(Sampler[int]):
    """Keep every temporal scene intact on one evaluation rank."""

    def __init__(self, dataset: Any, *, rank: int, world_size: int) -> None:
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        scene_ids = getattr(dataset, "scene_ids", None)
        if callable(scene_ids):
            scene_ids = scene_ids()
        if scene_ids is None:
            raise ValueError(
                "scene-contiguous evaluation requires dataset.scene_ids"
            )
        scene_ids = tuple(str(value) for value in scene_ids)
        if len(scene_ids) != len(dataset):
            raise ValueError(
                "dataset.scene_ids must have the same length as the dataset"
            )

        groups: dict[str, list[int]] = {}
        for index, scene_id in enumerate(scene_ids):
            groups.setdefault(scene_id, []).append(index)
        ordered_scenes = tuple(groups)
        scenes_per_rank = len(ordered_scenes) // world_size
        start = rank * scenes_per_rank
        end = (
            len(ordered_scenes)
            if rank == world_size - 1
            else start + scenes_per_rank
        )
        self.indices = tuple(
            index
            for scene_id in ordered_scenes[start:end]
            for index in groups[scene_id]
        )

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def _integer_environment(name: str) -> int:
    raw = os.environ.get(name)
    if raw is None:
        raise ValueError(f"torchrun environment is missing {name}")
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"torchrun {name} must be an integer, got {raw!r}") from exc


def _runtime_device(local_rank: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    count = torch.cuda.device_count()
    if count == 0:
        return torch.device("cpu")
    if not 0 <= local_rank < count:
        raise ValueError(
            f"LOCAL_RANK {local_rank} is outside the {count} visible CUDA devices"
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def initialize_distributed() -> DistributedContext:
    names = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    present = [name in os.environ for name in names]
    if any(present) and not all(present):
        missing = [name for name, exists in zip(names, present, strict=True) if not exists]
        raise ValueError(f"incomplete torchrun environment; missing {missing}")
    if not any(present):
        device = _runtime_device(0)
        return DistributedContext(False, 0, 1, 0, device, None)

    rank = _integer_environment("RANK")
    world_size = _integer_environment("WORLD_SIZE")
    local_rank = _integer_environment("LOCAL_RANK")
    if world_size <= 0:
        raise ValueError("WORLD_SIZE must be positive")
    if not 0 <= rank < world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
    if local_rank < 0:
        raise ValueError("LOCAL_RANK must be non-negative")
    device = _runtime_device(local_rank)
    backend_override = os.environ.get("TORCH_DISTRIBUTED_BACKEND")
    backend = (
        backend_override or ("nccl" if device.type == "cuda" else "gloo")
    ).lower()
    if world_size == 1:
        return DistributedContext(False, rank, world_size, local_rank, device, None)
    if dist.is_initialized():
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError("existing process group conflicts with torchrun environment")
    else:
        dist.init_process_group(backend=backend, init_method="env://")
    return DistributedContext(True, rank, world_size, local_rank, device, backend)


def finalize_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_module(module: torch.nn.Module, context: DistributedContext) -> None:
    if not context.enabled:
        return
    for value in module.parameters():
        dist.broadcast(value.detach(), src=0)
    broadcast_buffers(module, context)


def broadcast_buffers(module: torch.nn.Module, context: DistributedContext) -> None:
    if not context.enabled:
        return
    for value in module.buffers():
        dist.broadcast(value.detach(), src=0)


def sync_gradients(
    parameters: Iterable[torch.nn.Parameter],
    context: DistributedContext,
) -> None:
    if not context.enabled:
        return
    values = [parameter for parameter in parameters if parameter.requires_grad]
    if not values:
        return
    presence_device = values[0].device
    presence = torch.tensor(
        [parameter.grad is not None for parameter in values],
        dtype=torch.int32,
        device=presence_device,
    )
    dist.all_reduce(presence, op=dist.ReduceOp.SUM)

    buckets: dict[tuple[torch.device, torch.dtype], list[tuple[int, torch.nn.Parameter]]] = {}
    for index, parameter in enumerate(values):
        if int(presence[index].item()) == 0:
            continue
        buckets.setdefault((parameter.device, parameter.dtype), []).append(
            (index, parameter)
        )

    for (_device, _dtype), entries in buckets.items():
        pieces = []
        for _index, parameter in entries:
            gradient = parameter.grad
            if gradient is None:
                pieces.append(torch.zeros_like(parameter).reshape(-1))
            else:
                if gradient.is_sparse:
                    gradient = gradient.to_dense()
                pieces.append(gradient.detach().reshape(-1))
        packed = torch.cat(pieces)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed.div_(context.world_size)
        offset = 0
        for _index, parameter in entries:
            count = parameter.numel()
            gradient = packed[offset : offset + count].view_as(parameter)
            if parameter.grad is None or parameter.grad.is_sparse:
                parameter.grad = gradient.clone()
            else:
                parameter.grad.copy_(gradient)
            offset += count


def reduce_sum_count(
    total: float,
    count: int,
    context: DistributedContext,
) -> tuple[float, int]:
    if not context.enabled:
        return float(total), int(count)
    value = torch.tensor(
        [float(total), float(count)],
        dtype=torch.float64,
        device=context.device,
    )
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return float(value[0].item()), int(value[1].item())


def gather_records(
    records: Sequence[dict[str, Any]],
    context: DistributedContext,
) -> list[dict[str, Any]]:
    if not context.enabled:
        return list(records)
    gathered: list[Any] = [None for _ in range(context.world_size)]
    dist.all_gather_object(gathered, list(records))
    if not context.is_main:
        return []
    result: list[dict[str, Any]] = []
    for rank_records in gathered:
        if not isinstance(rank_records, list):
            raise TypeError("distributed prediction gather returned a non-list shard")
        result.extend(rank_records)
    return result


def broadcast_error(
    error: str | None,
    context: DistributedContext,
) -> str | None:
    if not context.enabled:
        return error
    payload = [error if context.is_main else None]
    dist.broadcast_object_list(payload, src=0)
    value = payload[0]
    return None if value is None else str(value)


__all__ = [
    "ContinuousSceneDistributedEvalSampler",
    "DistributedContext",
    "DistributedEvalSampler",
    "broadcast_error",
    "broadcast_buffers",
    "broadcast_module",
    "finalize_distributed",
    "gather_records",
    "initialize_distributed",
    "reduce_sum_count",
    "sync_gradients",
]
