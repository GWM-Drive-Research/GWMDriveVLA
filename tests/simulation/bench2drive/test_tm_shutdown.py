"""Framework teardown must not leave libcarla's TM polling a stopped server."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from cwmdrivevla.simulation.bench2drive.runtime import leaderboard as runtime
from cwmdrivevla.simulation.bench2drive.runtime.routes import RouteDefinition


@pytest.fixture
def session(monkeypatch, tmp_path):
    state = SimpleNamespace(tm_running=True, stopped=0, world_async=False,
                            cleanup_error=None, route_error=None)
    class TM:
        def shut_down(self):
            state.stopped += 1
            state.tm_running = False
        def set_synchronous_mode(self, value):
            pass
        def set_hybrid_physics_mode(self, value):
            pass
    class World:
        def apply_settings(self, settings):
            if not settings['synchronous_mode']:
                if state.tm_running:
                    raise RuntimeError('native TM still polling during world teardown')
                state.world_async = True
    class Client:
        def set_timeout(self, value):
            if state.cleanup_error:
                raise state.cleanup_error
        def get_world(self):
            return World()
    tm = TM()
    modules = {
        'carla': {'Client': lambda *a: Client(), 'WorldSettings': lambda **kw: kw},
        'leaderboard.envs.sensor_interface': {'SensorInterface': object},
        'leaderboard.scenarios.route_scenario': {'RouteScenario': object},
        'leaderboard.scenarios.scenario_manager': {'ScenarioManager': object, 'TickRuntimeError': RuntimeError},
        'leaderboard.utils.route_parser': {'RouteParser': SimpleNamespace(parse_routes_file=lambda *a: [
            SimpleNamespace(name='RouteScenario_1')])},
        'srunner.scenariomanager.carla_data_provider': {'CarlaDataProvider': object},
        'srunner.scenariomanager.timer': {'GameTime': object},
    }
    for name, attrs in modules.items():
        module = ModuleType(name); module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, '_activate_carla_python_api', lambda *a: None)
    monkeypatch.setattr(runtime, 'activate_bundled_runtime', lambda: None)
    monkeypatch.setattr(runtime, '_initialize_traffic_manager', lambda *a: tm)
    def run_one(**kwargs):
        if state.route_error:
            raise state.route_error
        return SimpleNamespace(status='Completed'), {}, {}
    monkeypatch.setattr(runtime, '_run_one', run_one)
    def stream():
        return runtime.run_routes(routes=[RouteDefinition('1', 'Town12', (), (), ())],
            routes_path=tmp_path/'routes.xml', policy=object(), host='localhost', rpc_port=30000,
            traffic_manager_port=50000, config={'SIMULATOR': {'ROOT': str(tmp_path)}})
    state.stream = stream
    return state


def test_success_closes_native_tm_before_restoring_world(session):
    assert len(list(session.stream())) == 1
    assert session.stopped == 1
    assert session.tm_running is False
    assert session.world_async is True


def test_cancelled_route_stream_closes_native_tm(session):
    stream = session.stream()
    next(stream)
    stream.close()
    assert session.stopped == 1
    assert session.tm_running is False


def test_route_failure_closes_tm_without_masking_original_error(session):
    session.route_error = ValueError('model output invalid')
    with pytest.raises(ValueError, match='model output invalid'):
        list(session.stream())
    assert session.stopped == 1


def test_timeout_setup_failure_still_closes_tm_and_fails_successful_run(session):
    stream = session.stream()
    next(stream)
    session.cleanup_error = RuntimeError('client timeout setup failed')
    with pytest.raises(RuntimeError, match='client timeout setup failed'):
        next(stream)
    assert session.stopped == 1


def test_cleanup_failure_does_not_mask_generator_consumer_error(session):
    stream = session.stream()
    next(stream)
    session.cleanup_error = RuntimeError('secondary cleanup failed')
    with pytest.raises(ValueError, match='checkpoint write failed'):
        stream.throw(ValueError('checkpoint write failed'))
    assert session.stopped == 1
