"""Regression: a native crash must not erase completed routes or rerun them."""
import json
from pathlib import Path

import pytest

from cwmdrivevla.simulation.bench2drive import runner
from cwmdrivevla.simulation.bench2drive.results import load_worker_results


def stats(name, status='Completed'):
    return {'route_id': f'RouteScenario_{name}_rep0', 'status': status,
            'scores': {'score_route': 100., 'score_penalty': 1., 'score_composed': 100.}}


def setup_case(tmp_path, monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    carla = tmp_path/'carla'; carla.mkdir()
    config = {'MODEL': {'NAME': 'DriveMoE'}, 'SIMULATOR': {'ROOT': str(carla)},
              'CLOSED_LOOP': {'ROUTES': str(tmp_path/'routes.xml'), 'RESUME': True,
                              'CARLA_CRASH_RETRIES': 1}}
    routes = tuple(runner.RouteDefinition(n, 'Town12', (), (), ()) for n in ['1','2'])
    return dict(config=config, routes=routes, output_dir=tmp_path/'out',
                worker=runner.WorkerAssignment(0,0,1,30000,50000), signature='same',
                model_builder=lambda *a,**k: object(), processor_builder=lambda *a,**k: object(),
                policy_builder=lambda *a,**k: object())


class Server:
    def __init__(self, **kwargs):
        self.code = None
        self.process = self

    def poll(self):
        return self.code

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_completed_route_survives_later_python_failure_and_resume_skips_it(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    args['carla_factory'] = Server
    def first(**kwargs):
        yield stats('1')
        raise ValueError('bad model output')
    with pytest.raises(ValueError, match='bad model output'):
        runner._execute_worker(**args, route_executor=first)
    assert not (tmp_path/'out/workers/worker-00000.done.json').exists()
    called = []
    def resume(**kwargs):
        called.extend(r.route_id for r in kwargs['routes'])
        yield stats('2')
    runner._execute_worker(**args, route_executor=resume)
    assert called == ['2']
    assert [r['sample_id'] for r in load_worker_results(tmp_path/'out',0,signature='same')] == [
        'RouteScenario_1_rep0','RouteScenario_2_rep0']


def test_only_confirmed_native_exit_retries_remaining_route(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    servers = []
    def factory(**kwargs):
        server = Server(**kwargs); servers.append(server); return server
    seen = []
    def execute(**kwargs):
        seen.append([r.route_id for r in kwargs['routes']])
        if len(seen) == 1:
            yield stats('1', 'Failed - Agent got blocked')
            servers[-1].code = 139
            raise RuntimeError('CARLA load timeout')
        yield stats('2')
    runner._execute_worker(**args, carla_factory=factory, route_executor=execute)
    assert seen == [['1','2'],['2']]
    event = json.loads((tmp_path/'out/workers/worker-00000.recovery.jsonl').read_text())
    assert event['native_exit'] == 139 and event['completed_routes'] == 1
    records = load_worker_results(tmp_path/'out',0,signature='same')
    assert records[0]['predictions']['closed_loop']['status'] == 'Failed - Agent got blocked'


def test_live_server_error_is_not_retried(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    seen = []
    def execute(**kwargs):
        seen.append(1)
        raise RuntimeError('model failed')
    with pytest.raises(RuntimeError, match='model failed'):
        runner._execute_worker(**args, carla_factory=Server, route_executor=execute)
    assert seen == [1]


def test_native_crash_retries_are_bounded(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    servers = []
    def factory(**kwargs):
        server = Server(**kwargs); servers.append(server); return server
    def execute(**kwargs):
        servers[-1].code = 139
        raise RuntimeError('native crash')
    with pytest.raises(RuntimeError, match='native crash'):
        runner._execute_worker(**args, carla_factory=factory, route_executor=execute)
    assert len(servers) == 2
    assert not (tmp_path/'out/workers/worker-00000.done.json').exists()


def test_wrong_route_is_rejected_before_checkpoint(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    def execute(**kwargs):
        yield stats('2')
    with pytest.raises(ValueError, match='expected'):
        runner._execute_worker(**args, carla_factory=Server, route_executor=execute)
    assert not (tmp_path/'out/workers/worker-00000.progress.json').exists()


@pytest.mark.parametrize('damage', ['signature', 'order', 'nonfinite'])
def test_damaged_progress_never_becomes_completed(tmp_path, monkeypatch, damage):
    args = setup_case(tmp_path, monkeypatch)
    def first(**kwargs):
        yield stats('1')
        raise ValueError('stop')
    with pytest.raises(ValueError, match='stop'):
        runner._execute_worker(**args, carla_factory=Server, route_executor=first)
    path = tmp_path/'out/workers/worker-00000.progress.json'
    value = json.loads(path.read_text())
    if damage == 'signature': value['signature'] = 'different'
    if damage == 'order': value['records'][0]['sample_id'] = 'RouteScenario_2_rep0'
    if damage == 'nonfinite': value['records'][0]['predictions']['closed_loop']['scores']['score_route'] = float('nan')
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        runner._execute_worker(**args, carla_factory=Server, route_executor=lambda **kwargs: [stats('2')])
    assert not (tmp_path/'out/workers/worker-00000.done.json').exists()


@pytest.mark.parametrize('number', [float('nan'), float('inf'), -float('inf'), 1e999])
def test_complete_nonfinite_checkpoint_cannot_be_promoted(tmp_path, monkeypatch, number):
    args = setup_case(tmp_path, monkeypatch)
    records = [runner._canonical_outcome(stats(n)) for n in ['1', '2']]
    records[0]['predictions']['closed_loop']['scores']['score_route'] = number
    path = args['output_dir']/'workers/worker-00000.progress.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'worker_id': 0, 'signature': 'same', 'records': records}))
    with pytest.raises(ValueError):
        runner._execute_worker(**args, carla_factory=Server, route_executor=lambda **kw: [])
    assert not path.with_name('worker-00000.done.json').exists()


@pytest.mark.parametrize('value', [True, 1.5, 3, -1, '2'])
def test_retry_budget_is_a_bounded_integer(tmp_path, monkeypatch, value):
    args = setup_case(tmp_path, monkeypatch)
    args['config']['CLOSED_LOOP']['CARLA_CRASH_RETRIES'] = value
    with pytest.raises(ValueError, match='CARLA_CRASH_RETRIES'):
        runner._execute_worker(**args, carla_factory=Server,
                               route_executor=lambda **kw: [stats('1'), stats('2')])


def test_successful_worker_resume_archives_stale_failure(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    failure = args['output_dir']/'workers/worker-00000.failed.json'
    failure.parent.mkdir(parents=True)
    failure.write_text('{"message": "old native crash"}')
    monkeypatch.setattr(runner, '_supervise_worker', lambda *a, **kw: None)
    runner._worker_process(args['config'], args['routes'], args['output_dir'], args['worker'], 'same')
    assert not failure.exists()
    archives = list((failure.parent/'failure_history').glob('*.json'))
    assert len(archives) == 1
    assert json.loads(archives[0].read_text())['message'] == 'old native crash'


@pytest.mark.parametrize('suffix', ['json', 'failed.json', 'recovery.jsonl', 'carla.log'])
def test_nonresuming_worker_preserves_all_prior_artifacts(tmp_path, monkeypatch, suffix):
    args = setup_case(tmp_path, monkeypatch)
    args['config']['CLOSED_LOOP']['RESUME'] = False
    artifact = args['output_dir'] / 'workers' / f'worker-00000.{suffix}'
    artifact.parent.mkdir(parents=True)
    artifact.write_text('previous run evidence')
    monkeypatch.setattr(runner, 'supervise', lambda *a, **kw: pytest.fail('launched with old state'))
    with pytest.raises(ValueError, match='fresh output'):
        runner._worker_process(args['config'], args['routes'], args['output_dir'], args['worker'], 'new')
    assert artifact.read_text() == 'previous run evidence'
    assert list(artifact.parent.iterdir()) == [artifact]


def test_nonresuming_worker_accepts_sibling_worker_state(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    args['config']['CLOSED_LOOP']['RESUME'] = False
    sibling = args['output_dir'] / 'workers' / 'worker-00001.progress.json'
    sibling.parent.mkdir(parents=True)
    sibling.write_text('sibling evidence')
    calls = []
    monkeypatch.setattr(runner, 'supervise', lambda *a, **kw: calls.append(True))
    runner._supervise_worker(args['config'], args['routes'], args['output_dir'], args['worker'], 'new')
    assert calls == [True]
    assert sibling.read_text() == 'sibling evidence'


def test_inference_failure_cannot_be_checkpointed(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='status'):
        runner._execute_worker(**args, carla_factory=Server,
            route_executor=lambda **kw: [stats('1', 'Failed - AgentError: CUDA out of memory')])
    assert not (args['output_dir']/'workers/worker-00000.progress.json').exists()


def test_plain_driving_failure_is_checkpointed_and_not_rerun(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    def first(**kwargs):
        yield stats('1', 'Failed')
        raise ValueError('later model error')
    with pytest.raises(ValueError, match='later model error'):
        runner._execute_worker(**args, carla_factory=Server, route_executor=first)
    seen = []
    def remaining(**kwargs):
        seen.extend(route.route_id for route in kwargs['routes'])
        yield stats('2')
    runner._execute_worker(**args, carla_factory=Server, route_executor=remaining)
    assert seen == ['2']
    records = load_worker_results(args['output_dir'], 0, signature='same')
    assert records[0]['predictions']['closed_loop']['status'] == 'Failed'


@pytest.mark.parametrize('marker', ['progress', 'done'])
def test_nonresuming_supervisor_requires_fresh_output_before_launch(tmp_path, monkeypatch, marker):
    args = setup_case(tmp_path, monkeypatch)
    args['config']['CLOSED_LOOP']['RESUME'] = False
    path = args['output_dir'] / 'workers' / f'worker-00000.{marker}.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"previous": "preserve this result"}')
    monkeypatch.setattr(runner, 'supervise', lambda *a, **kw: pytest.fail('must reject before launching'))
    with pytest.raises(ValueError, match='RESUME=False requires a fresh output directory'):
        runner._supervise_worker(args['config'], args['routes'], args['output_dir'],
                                 args['worker'], args['signature'])
    assert path.read_text() == '{"previous": "preserve this result"}'


def test_supervised_execution_disables_inner_native_retries(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    servers = []
    def factory(**kwargs):
        server = Server(**kwargs); servers.append(server); return server
    def execute(**kwargs):
        servers[-1].code = 139
        raise RuntimeError('native crash')
    with pytest.raises(RuntimeError, match='native crash'):
        runner._execute_worker(**args, carla_factory=factory, route_executor=execute,
                               _allow_native_retries=False)
    assert len(servers) == 1


def test_cleanup_errors_do_not_replace_model_failure(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    class Outcomes:
        def __iter__(self): return self
        def __next__(self): raise ValueError('original model failure')
        def close(self): raise RuntimeError('generator cleanup failure')
    class Policy:
        def close(self): raise RuntimeError('policy cleanup failure')
    args['policy_builder'] = lambda *a, **kw: Policy()
    with pytest.raises(ValueError, match='original model failure'):
        runner._execute_worker(**args, carla_factory=Server,
                               route_executor=lambda **kw: Outcomes())


def test_model_error_is_reported_before_generator_cleanup(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    events = []
    class ReportingServer(Server):
        def report_error(self, exc):
            events.append(str(exc))
    class Outcomes:
        def __iter__(self): return self
        def __next__(self): raise ValueError('original model failure')
        def close(self): events.append('generator closed')
    with pytest.raises(ValueError, match='original model failure'):
        runner._execute_worker(**args, carla_factory=ReportingServer,
                               route_executor=lambda **kw: Outcomes())
    assert events[:2] == ['original model failure', 'generator closed']


def test_replacement_resumes_progress_even_if_initial_resume_disabled(tmp_path, monkeypatch):
    args = setup_case(tmp_path, monkeypatch)
    args['config']['CLOSED_LOOP']['RESUME'] = False
    def first(**kwargs):
        yield stats('1')
        raise ValueError('stop')
    with pytest.raises(ValueError, match='stop'):
        runner._execute_worker(**args, carla_factory=Server, route_executor=first)
    seen = []
    def remaining(**kwargs):
        seen.extend(r.route_id for r in kwargs['routes'])
        yield stats('2')
    runner._execute_worker(**args, carla_factory=Server, route_executor=remaining,
                           _resume_progress=True)
    assert seen == ['2']
