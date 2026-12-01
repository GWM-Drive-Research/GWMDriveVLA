"""Deterministic worker topology for simulator processes."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TypeVar


T = TypeVar("T")
CARLA_PORTS_PER_WORKER = 3


def _environment_integer(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True, slots=True)
class WorkerAssignment:
    """One simulator worker's stable identity and port allocation."""

    local_worker_id: int
    global_worker_id: int
    world_size: int
    rpc_port: int
    traffic_manager_port: int

    def shard(self, values: tuple[T, ...]) -> tuple[T, ...]:
        """Select this worker's strided share without padding or duplication."""

        return values[self.global_worker_id :: self.world_size]


@dataclass(frozen=True, slots=True)
class ClusterTopology:
    """Scheduler topology independent of torch distributed process groups."""

    num_nodes: int
    node_rank: int
    workers_per_node: int
    rpc_port_base: int
    traffic_manager_port_base: int

    def __post_init__(self) -> None:
        if self.num_nodes <= 0:
            raise ValueError("num_nodes must be positive")
        if not 0 <= self.node_rank < self.num_nodes:
            raise ValueError(
                f"node_rank must be in [0, {self.num_nodes}), got {self.node_rank}"
            )
        if self.workers_per_node <= 0:
            raise ValueError("workers_per_node must be positive")
        if not 1 <= self.rpc_port_base <= 65535:
            raise ValueError("RPC port base must be in [1, 65535]")
        if not 1 <= self.traffic_manager_port_base <= 65535:
            raise ValueError("traffic-manager port base must be in [1, 65535]")
        final_worker = self.world_size - 1
        if (
            self.rpc_port_base
            + CARLA_PORTS_PER_WORKER * final_worker
            + CARLA_PORTS_PER_WORKER
            - 1
            > 65535
        ):
            raise ValueError("RPC port allocation exceeds 65535")
        if self.traffic_manager_port_base + final_worker > 65535:
            raise ValueError("traffic-manager port allocation exceeds 65535")

    @property
    def world_size(self) -> int:
        return self.num_nodes * self.workers_per_node

    def worker(self, local_worker_id: int) -> WorkerAssignment:
        if not 0 <= local_worker_id < self.workers_per_node:
            raise ValueError(
                f"local worker must be in [0, {self.workers_per_node}), "
                f"got {local_worker_id}"
            )
        global_worker_id = self.node_rank * self.workers_per_node + local_worker_id
        return WorkerAssignment(
            local_worker_id=local_worker_id,
            global_worker_id=global_worker_id,
            world_size=self.world_size,
            rpc_port=self.rpc_port_base + CARLA_PORTS_PER_WORKER * global_worker_id,
            traffic_manager_port=self.traffic_manager_port_base + global_worker_id,
        )

    @classmethod
    def from_environment(
        cls,
        *,
        rpc_port_base: int,
        traffic_manager_port_base: int,
    ) -> "ClusterTopology":
        workers = os.environ.get("GPU_PER_NODE")
        if workers is None or workers == "":
            workers = os.environ.get("LOCAL_WORLD_SIZE")
        try:
            workers_per_node = 1 if workers in (None, "") else int(workers)
        except ValueError as exc:
            raise ValueError(
                f"GPU_PER_NODE must be an integer, got {workers!r}"
            ) from exc
        return cls(
            num_nodes=_environment_integer("NNODES", 1),
            node_rank=_environment_integer("NODE_RANK", 0),
            workers_per_node=workers_per_node,
            rpc_port_base=int(rpc_port_base),
            traffic_manager_port_base=int(traffic_manager_port_base),
        )


__all__ = ["CARLA_PORTS_PER_WORKER", "ClusterTopology", "WorkerAssignment"]
