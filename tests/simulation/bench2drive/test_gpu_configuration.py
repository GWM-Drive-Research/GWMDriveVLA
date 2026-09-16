"""Regression coverage for explicit Vulkan routing and native child environments."""
import json
import os
from pathlib import Path

import pytest

from cwmdrivevla.simulation.bench2drive import carla_process, runner


def test_carla_command_reserves_three_explicit_ports(tmp_path):
    (tmp_path / 'CarlaUE4.sh').touch()
    command = carla_process.build_carla_command(tmp_path, rpc_port=36120)
    assert '-carla-streaming-port=36121' in command
    assert '-carla-secondary-port=36122' in command


def test_carla_command_uses_vulkan_adapter_not_cuda_ordinal(tmp_path):
    (tmp_path / 'CarlaUE4.sh').touch()
    command = carla_process.build_carla_command(
        tmp_path, rpc_port=36120, graphics_adapter=7)
    assert '-graphicsadapter=7' in command


@pytest.mark.parametrize('adapter', [-1, True, '7'])
def test_invalid_vulkan_adapter_fails_before_launch(tmp_path, adapter):
    (tmp_path / 'CarlaUE4.sh').touch()
    with pytest.raises(ValueError, match='adapter'):
        carla_process.build_carla_command(tmp_path, rpc_port=36120,
                                          graphics_adapter=adapter)


def test_child_environment_override_does_not_change_model_environment(tmp_path, monkeypatch):
    (tmp_path / 'CarlaUE4.sh').touch()
    monkeypatch.setenv('LD_LIBRARY_PATH', '/model/conda/lib')
    process = carla_process.OwnedCarlaProcess(
        carla_root=tmp_path, rpc_port=36120,
        environment={'LD_LIBRARY_PATH': '/native/nvidia/lib'})
    assert process.environment['LD_LIBRARY_PATH'] == '/native/nvidia/lib'
    assert os.environ['LD_LIBRARY_PATH'] == '/model/conda/lib'


def test_eight_worker_dry_plan_records_distinct_vulkan_mapping(tmp_path, monkeypatch, capsys):
    (tmp_path / 'CarlaUE4.sh').touch()
    routes = tmp_path / 'routes.xml'
    routes.write_text('<routes>' + ''.join(
        f'<route id="{i}" town="Town12"><waypoints><position x="0" y="0" z="0"/></waypoints></route>'
        for i in range(8)) + '</routes>')
    adapters = [7, 5, 6, 4, 3, 1, 2, 0]
    config = {'MODEL': {'NAME': 'DriveMoE'}, 'SIMULATOR': {
        'ROOT': str(tmp_path), 'GRAPHICS_ADAPTERS': adapters},
        'CLOSED_LOOP': {'ROUTES': str(routes)}}
    monkeypatch.setenv('GPU_PER_NODE', '8')
    monkeypatch.setenv('NNODES', '1')
    monkeypatch.setenv('NODE_RANK', '0')
    runner.run(config, config_paths=(), evaluation_paths=(),
               output_dir=tmp_path / 'output', checkpoint=None, argv=(), dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert [w['graphics_adapter'] for w in plan['workers']] == adapters
    assert len({w['rpc_port'] for w in plan['workers']}) == 8
    assert len({w['traffic_manager_port'] for w in plan['workers']}) == 8


@pytest.mark.parametrize('adapters', [[1], [1, 1], [-1, 0], '0,1'])
def test_bad_multigpu_adapter_mapping_is_rejected(adapters):
    with pytest.raises(ValueError, match='GRAPHICS_ADAPTERS'):
        runner._graphics_adapters({'GRAPHICS_ADAPTERS': adapters}, 2)


def test_worker_passes_render_config_before_inference(tmp_path, monkeypatch):
    (tmp_path / 'CarlaUE4.sh').touch()
    config = {'MODEL': {'NAME': 'DriveMoE'},
              'SIMULATOR': {'ROOT': str(tmp_path), 'GRAPHICS_ADAPTERS': [7],
                            'ENV': {'LD_LIBRARY_PATH': '/native/nvidia/lib'}},
              'CLOSED_LOOP': {'ROUTES': str(tmp_path / 'routes.xml'), 'RESUME': False}}
    seen = {}
    class Server:
        def __init__(self, **kwargs): seen.update(kwargs)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
    route = runner.RouteDefinition('1711', 'Town12', (), (), ())
    from cwmdrivevla.simulation.bench2drive.runtime.statistics import compute_route_statistics, TrafficEvent
    with monkeypatch.context() as patch:
        patch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        runner._execute_worker(config, routes=(route,), output_dir=tmp_path / 'output',
            worker=runner.WorkerAssignment(0, 0, 1, 36120, 56120), signature='test',
            model_builder=lambda *_a, **_k: object(),
            processor_builder=lambda *_a, **_k: object(),
            policy_builder=lambda *_a, **_k: object(), carla_factory=Server,
            route_executor=lambda **_k: [compute_route_statistics(
                route_id='RouteScenario_1711_rep0',
                events=[TrafficEvent('ROUTE_COMPLETION', 'done', {'route_completed': 100.0})])])
    assert seen['graphics_adapter'] == 7
    assert seen['environment']['LD_LIBRARY_PATH'] == '/native/nvidia/lib'
