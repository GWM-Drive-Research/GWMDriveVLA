from __future__ import annotations

import pytest

from cwmdrivevla.simulation.bench2drive.topology import ClusterTopology


def test_topology_computes_global_worker_ids_and_deterministic_route_shards():
    topology = ClusterTopology(
        num_nodes=2,
        node_rank=1,
        workers_per_node=4,
        rpc_port_base=30000,
        traffic_manager_port_base=50000,
    )

    worker = topology.worker(2)

    assert topology.world_size == 8
    assert worker.local_worker_id == 2
    assert worker.global_worker_id == 6
    assert worker.rpc_port == 30018
    assert worker.traffic_manager_port == 50006
    assert worker.shard(tuple(f"route-{index}" for index in range(19))) == (
        "route-6",
        "route-14",
    )


def test_topology_reads_scheduler_environment_without_torchrun(monkeypatch):
    monkeypatch.setenv("NNODES", "3")
    monkeypatch.setenv("NODE_RANK", "2")
    monkeypatch.setenv("GPU_PER_NODE", "8")
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    topology = ClusterTopology.from_environment(
        rpc_port_base=20000,
        traffic_manager_port_base=40000,
    )

    assert topology.num_nodes == 3
    assert topology.node_rank == 2
    assert topology.workers_per_node == 8
    assert topology.worker(0).global_worker_id == 16


def test_topology_reserves_three_consecutive_carla_ports_per_worker():
    topology = ClusterTopology(
        num_nodes=1,
        node_rank=0,
        workers_per_node=2,
        rpc_port_base=30000,
        traffic_manager_port_base=50000,
    )

    first = topology.worker(0)
    second = topology.worker(1)
    assert set(range(first.rpc_port, first.rpc_port + 3)).isdisjoint(
        range(second.rpc_port, second.rpc_port + 3)
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_nodes": 0}, "num_nodes"),
        ({"node_rank": 2, "num_nodes": 2}, "node_rank"),
        ({"workers_per_node": 0}, "workers_per_node"),
        ({"rpc_port_base": 65535, "workers_per_node": 2}, "RPC port"),
    ],
)
def test_topology_rejects_invalid_worker_or_port_layout(kwargs, message):
    values = {
        "num_nodes": 1,
        "node_rank": 0,
        "workers_per_node": 1,
        "rpc_port_base": 30000,
        "traffic_manager_port_base": 50000,
    }
    values.update(kwargs)

    with pytest.raises(ValueError, match=message):
        ClusterTopology(**values)
