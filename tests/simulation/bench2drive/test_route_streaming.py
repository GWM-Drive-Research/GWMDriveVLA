"""A completed route must be observable before the next route can crash."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from cwmdrivevla.simulation.bench2drive.runtime import leaderboard as runtime
from cwmdrivevla.simulation.bench2drive.runtime.routes import RouteDefinition


def test_route_stream_yields_before_next_route_and_preserves_primary_exception(monkeypatch, tmp_path):
    class Client:
        def set_timeout(self, timeout):
            pass
        def get_world(self):
            raise RuntimeError('cleanup must not hide original load failure')
    module_values = {
        'carla': {'Client': lambda *a: Client()},
        'leaderboard.envs.sensor_interface': {'SensorInterface': object},
        'leaderboard.scenarios.route_scenario': {'RouteScenario': object},
        'leaderboard.scenarios.scenario_manager': {'ScenarioManager': object, 'TickRuntimeError': RuntimeError},
        'leaderboard.utils.route_parser': {'RouteParser': SimpleNamespace(parse_routes_file=lambda *a: [
            SimpleNamespace(name='RouteScenario_1'), SimpleNamespace(name='RouteScenario_2')])},
        'srunner.scenariomanager.carla_data_provider': {'CarlaDataProvider': object},
        'srunner.scenariomanager.timer': {'GameTime': object},
    }
    for name, attrs in module_values.items():
        module = ModuleType(name); module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, '_activate_carla_python_api', lambda *a: None)
    monkeypatch.setattr(runtime, 'activate_bundled_runtime', lambda: None)
    monkeypatch.setattr(runtime, '_initialize_traffic_manager', lambda *a: SimpleNamespace(shut_down=lambda: None))
    called = []
    def run_one(**kwargs):
        called.append(kwargs['config'].name)
        if len(called) == 2:
            raise RuntimeError('original load failure')
        return SimpleNamespace(status='Completed'), {}, {}
    monkeypatch.setattr(runtime, '_run_one', run_one)
    stream = runtime.run_routes(routes=[RouteDefinition('1','Town12',(),(),()),
                                       RouteDefinition('2','Town12',(),(),())],
        routes_path=tmp_path/'routes.xml', policy=object(), host='localhost',
        rpc_port=30000, traffic_manager_port=50000, config={'SIMULATOR': {'ROOT': str(tmp_path)}})
    first = next(iter(stream))
    assert first[0].status == 'Completed'
    assert called == ['RouteScenario_1']
    with pytest.raises(RuntimeError, match='^original load failure$'):
        next(stream)


def fake_route_case(monkeypatch, error, cleanup_error=False):
    config = SimpleNamespace(name='RouteScenario_1', repetition_index=0, index=0, town='Town12')
    world = SimpleNamespace(get_map=lambda: object())
    monkeypatch.setattr(runtime, '_load_world', lambda *a: world)
    monkeypatch.setattr(runtime, 'FrameworkAgent', lambda *a, **kw: SimpleNamespace(
        set_global_plan=lambda *a: None, telemetry={}))
    route = SimpleNamespace(ego_vehicles=[object()], gps_route=[], route=[],
        remove_all_actors=lambda: None, timeout_node=SimpleNamespace(timeout=False))
    def run():
        raise error
    def cleanup():
        if cleanup_error:
            raise RuntimeError('secondary cleanup failure')
    manager = SimpleNamespace(load_scenario=lambda *a: None, run_scenario=run,
        stop_scenario=lambda: None, cleanup=cleanup,
        scenario_duration_game=200, scenario_duration_system=300)
    monkeypatch.setattr(runtime, 'route_metadata', lambda *a: {})
    monkeypatch.setattr(runtime, '_events', lambda *a: [])
    monkeypatch.setattr(runtime, '_route_length', lambda *a: 100.)
    return dict(config=config, policy=object(), client=SimpleNamespace(set_timeout=lambda *a: None),
        carla=object(), data_provider=SimpleNamespace(cleanup=lambda: None),
        route_scenario_type=lambda **kw: route, scenario_manager_type=lambda *a: manager,
        sensor_interface_type=lambda: object(), game_time=object(), traffic_manager=object(),
        traffic_manager_port=50000, timeout=10, seed=0, debug=0)


@pytest.mark.parametrize('cleanup_error', [False, True])
def test_run_one_propagates_model_error_without_masking(monkeypatch, cleanup_error):
    args = fake_route_case(monkeypatch, ValueError('invalid model output'), cleanup_error)
    with pytest.raises(ValueError, match='^invalid model output$'):
        runtime._run_one(**args)


def test_official_tick_budget_is_a_route_failure_not_infrastructure(monkeypatch):
    class TickRuntimeError(RuntimeError):
        pass
    args = fake_route_case(monkeypatch, TickRuntimeError('RuntimeError, tick_count > 4000'))
    result, _, _ = runtime._run_one(**args, tick_runtime_error_type=TickRuntimeError)
    assert result.status == 'Failed - TickRuntimeError: RuntimeError, tick_count > 4000'


def test_model_failure_stops_manager_even_if_timeout_setup_fails(monkeypatch):
    args = fake_route_case(monkeypatch, ValueError('invalid model output'))
    stopped = []
    manager = args['scenario_manager_type']()
    manager.stop_scenario = lambda: stopped.append('stopped')
    def bad_timeout(*a):
        raise RuntimeError('timeout setup also failed')
    args['client'].set_timeout = bad_timeout
    with pytest.raises(ValueError, match='^invalid model output$'):
        runtime._run_one(**args)
    assert stopped == ['stopped']
    assert manager._running is False


@pytest.mark.parametrize('phase', ['run', 'load'])
@pytest.mark.parametrize('reporter_fails', [False, True])
def test_real_route_generator_reports_model_error_before_internal_cleanup(
    monkeypatch, tmp_path, phase, reporter_fails,
):
    args = fake_route_case(monkeypatch, ValueError('original model error'))
    events = []
    manager = args['scenario_manager_type']()
    def failing_load(*a):
        raise ValueError('original model error')
    if phase == 'load':
        manager.load_scenario = failing_load
    def stop():
        events.append('manager stop')
        raise RuntimeError('native crash during manager stop')
    def cleanup():
        events.append('manager cleanup')
        raise RuntimeError('native crash during manager cleanup')
    manager.stop_scenario = stop
    manager.cleanup = cleanup
    def report(exc):
        events.append(f'report: {exc}')
        if reporter_fails:
            raise RuntimeError('reporter unavailable')
    class TickRuntimeError(RuntimeError):
        pass
    module_values = {
        'carla': {'Client': lambda *a: args['client']},
        'leaderboard.envs.sensor_interface': {'SensorInterface': args['sensor_interface_type']},
        'leaderboard.scenarios.route_scenario': {'RouteScenario': args['route_scenario_type']},
        'leaderboard.scenarios.scenario_manager': {
            'ScenarioManager': args['scenario_manager_type'], 'TickRuntimeError': TickRuntimeError},
        'leaderboard.utils.route_parser': {'RouteParser': SimpleNamespace(
            parse_routes_file=lambda *a: [args['config']])},
        'srunner.scenariomanager.carla_data_provider': {'CarlaDataProvider': args['data_provider']},
        'srunner.scenariomanager.timer': {'GameTime': args['game_time']},
    }
    for name, attrs in module_values.items():
        module = ModuleType(name); module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, '_activate_carla_python_api', lambda *a: None)
    monkeypatch.setattr(runtime, 'activate_bundled_runtime', lambda: None)
    monkeypatch.setattr(runtime, '_initialize_traffic_manager', lambda *a: SimpleNamespace(
        shut_down=lambda: events.append('TM shutdown')))
    stream = runtime.run_routes(
        routes=[RouteDefinition('1', 'Town12', (), (), ())],
        routes_path=tmp_path / 'routes.xml', policy=object(), host='localhost',
        rpc_port=30000, traffic_manager_port=50000,
        config={'SIMULATOR': {'ROOT': str(tmp_path)}}, _error_reporter=report,
    )
    # Neither run_routes nor _run_one is substituted: the exception unwinds
    # through their real nested generator/manager/TM cleanup boundaries.
    with pytest.raises(ValueError, match='^original model error$'):
        next(stream)
    assert events[0] == 'report: original model error'
    assert 'manager cleanup' in events
    assert events[-1] == 'TM shutdown'
    if phase == 'run':
        assert events.index('report: original model error') < events.index('manager stop')


def test_driving_tick_budget_is_not_reported_as_model_error(monkeypatch):
    class TickRuntimeError(RuntimeError):
        pass
    args = fake_route_case(monkeypatch, TickRuntimeError('RuntimeError, tick_count > 4000'))
    reports = []
    result, _, _ = runtime._run_one(
        **args, tick_runtime_error_type=TickRuntimeError, _error_reporter=reports.append,
    )
    assert reports == []
    assert result.status == 'Failed - TickRuntimeError: RuntimeError, tick_count > 4000'
