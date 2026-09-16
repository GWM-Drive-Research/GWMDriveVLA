"""Direct-parent crash evidence and lifecycle tests; no GPU or CARLA needed.

Run independently with unittest, or alongside the simulation pytest suite.
Only the native executable is substituted; pipes, spawn, polling and cleanup
exercise the production supervisor with real operating-system processes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class LaggedPopen(subprocess.Popen):
    """Emulate parent descheduling before an authoritative OS status read."""
    def poll(self):
        time.sleep(.1)
        return super().poll()


class SmallNative:
    def __init__(self, *, directory, crash=False, startup_error=False,
                 stop_error=False, startup_crash=False, lagged_poll=False):
        self.directory = Path(directory)
        self.crash = crash
        self.startup_error = startup_error
        self.stop_error = stop_error
        self.startup_crash = startup_crash
        self.lagged_poll = lagged_poll
        self.process = None
        self.observed_exit_code = None
        self.pid = None

    def start(self):
        script = (
            "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
            "p.write_text(str(__import__('os').getpid())); "
            "trigger=pathlib.Path(sys.argv[2]); "
            "exec('while not trigger.exists(): time.sleep(0.01)'); "
            "sys.exit(int(sys.argv[3]))"
        )
        popen = LaggedPopen if self.lagged_poll else subprocess.Popen
        self.process = popen([
            sys.executable, '-c', script, str(self.directory / 'native.pid'),
            str(self.directory / 'crash'), '139' if self.crash else '0',
        ])
        self.pid = self.process.pid
        if self.startup_crash:
            (self.directory / 'crash').touch()
            self.process.wait(timeout=3)
            self.stop()
            raise RuntimeError('native exited during readiness')
        if self.startup_error:
            raise TimeoutError('readiness failed')
        return self

    def stop(self):
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                self.observed_exit_code = code
            else:
                self.process.terminate()
            self.process.wait(timeout=3)
            self.process = None
            if self.stop_error:
                raise RuntimeError('native cleanup failure')


def _attempt(attempt, factory, directory, mode):
    directory = Path(directory)
    (directory / f'child-{attempt}.pid').write_text(str(os.getpid()))
    if mode == 'silent_success':
        os._exit(0)
    if mode == 'unknown_operation':
        factory.connection.send(('surprise', None))
        time.sleep(30)
    if mode == 'done_then_abort':
        factory.connection.send(('done', None))
        os._exit(6)
    if mode == 'eof_alive':
        factory.connection.close()
        time.sleep(30)
    if mode == 'cached':
        return
    crash = mode in {'crash_block', 'crash_abort', 'exhaust', 'checkpoint', 'startup_crash'}
    crash = crash and (attempt == 0 or mode == 'exhaust')
    (directory / 'crash').unlink(missing_ok=True)
    server = factory(directory=str(directory), crash=crash,
                     startup_error=mode == 'startup_error',
                     stop_error=mode == 'model_error_cleanup',
                     startup_crash=mode == 'startup_crash' and attempt == 0,
                     lagged_poll=mode == 'error_before_crash')
    with server:
        if mode == 'missing_stop':
            os._exit(0)
        if mode in {'model_error', 'model_error_cleanup'}:
            raise ValueError('model output invalid')
        if mode == 'error_before_crash':
            server.report_error(ValueError('primary model error before cleanup crash'))
            os.kill(server.pid, signal.SIGTERM)
            time.sleep(30)
        if mode == 'active_done':
            factory.connection.send(('done', None))
            time.sleep(30)
        if mode == 'zero_native_exit':
            (directory / 'crash').touch()
            time.sleep(30)
        if mode == 'child_abort':
            os._exit(6)
        if mode == 'cleanup_error':
            try:
                raise ValueError('primary model failure')
            finally:
                # Proxy cleanup must never replace an already active exception.
                server.stop(error='primary model failure')
        if crash:
            if mode == 'crash_abort' and os.name == 'posix':
                def abort_after_recorded_crash(_signum, _frame):
                    import resource
                    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                    events = [json.loads(line) for line in
                              (directory / 'recovery.jsonl').read_text().splitlines()]
                    if any(event['event'] == 'native_crash' for event in events):
                        (directory / 'abort_after_evidence').touch()
                    os.abort()
                signal.signal(signal.SIGTERM, abort_after_recorded_crash)
            if mode == 'checkpoint':
                (directory / 'prefix.json').write_text('[{"sample_id":"route1"}]')
            (directory / 'crash').touch()
            if mode == 'crash_abort':
                # Poll until the direct parent observes exit, then abort Python.
                while server.process.poll() is None:
                    time.sleep(.01)
                os._exit(6)
            time.sleep(30)
        if mode == 'checkpoint':
            assert json.loads((directory / 'prefix.json').read_text()) == [{'sample_id': 'route1'}]
        if mode in {'cancel', 'healthy_sibling'}:
            (directory / 'ready').touch()
            if mode == 'cancel':
                time.sleep(30)
            time.sleep(.6)
    (directory / 'result').write_text(str(attempt))


def _cancelled_supervisor(directory):
    from cwmdrivevla.simulation.bench2drive.supervision import supervise
    supervise(_attempt, (directory, 'cancel'), carla_factory=SmallNative,
              recovery_path=Path(directory) / 'recovery.jsonl', max_restarts=2,
              deadline=time.monotonic() + 15, shutdown_timeout=.3)


def _stubborn_child(directory):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (Path(directory) / 'child_ready').touch()
    time.sleep(30)


def _canonical_attempt(attempt, factory, directory):
    """Real runner/checkpoint integration with only inference and native replaced."""
    from functools import partial
    from cwmdrivevla.simulation.bench2drive import runner
    directory = Path(directory)
    config = {
        'MODEL': {'NAME': 'DriveMoE'},
        'SIMULATOR': {'ROOT': str(directory), 'GRAPHICS_ADAPTERS': [3],
                      'ENV': {'NATIVE_LIBRARY_TEST': 'retained'}},
        'CLOSED_LOOP': {'ROUTES': str(directory / 'routes.xml'), 'RESUME': False,
                        'CARLA_CRASH_RETRIES': 2},
    }
    def execute(**kwargs):
        expected = ['1', '2'] if attempt == 0 else ['2']
        assert [route.route_id for route in kwargs['routes']] == expected
        for name in expected:
            yield {'route_id': f'RouteScenario_{name}_rep0',
                   'status': 'Failed - Agent got blocked' if name == '1' else 'Completed',
                   'scores': {'score_route': 100., 'score_penalty': 1., 'score_composed': 100.}}
            if attempt == 0:
                progress = directory / 'out/workers/worker-00000.progress.json'
                (directory / 'prefix.snapshot').write_bytes(progress.read_bytes())
                (directory / 'crash').touch()
                time.sleep(30)
    # Keep the real execution function; substitute only heavyweight boundaries
    # before exercising the production _model_attempt argument wiring.
    original = runner._execute_worker
    runner._execute_worker = partial(
        original, model_builder=lambda *a, **kw: object(),
        processor_builder=lambda *a, **kw: object(),
        policy_builder=lambda *a, **kw: object(), route_executor=execute,
    )
    try:
        runner._model_attempt(
            attempt, factory, config,
            tuple(runner.RouteDefinition(n, 'Town12', (), (), ()) for n in ['1', '2']),
            directory / 'out', runner.WorkerAssignment(0, 0, 1, 30000, 50000), 'same',
        )
    finally:
        runner._execute_worker = original


class NativeSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec(
            'cwmdrivevla.simulation.bench2drive.supervision'),
            'direct-parent native supervisor must exist')
        self.module = importlib.import_module('cwmdrivevla.simulation.bench2drive.supervision')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.natives = []

    def run_case(self, mode, *, directory=None, **overrides):
        directory = directory or self.directory
        def native_factory(**kwargs):
            native = SmallNative(**kwargs)
            self.natives.append(native)
            return native
        options = dict(carla_factory=native_factory,
                       recovery_path=directory / 'recovery.jsonl',
                       max_restarts=2, deadline=time.monotonic() + 12,
                       shutdown_timeout=.3,
                       completed_count=lambda: int((directory / 'prefix.json').exists()))
        options.update(overrides)
        return self.module.supervise(_attempt, (str(directory), mode), **options)

    def events(self):
        path = self.directory / 'recovery.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()]

    def assert_reaped(self):
        for native in self.natives:
            self.assertIsNone(native.process)
        self.assertFalse([p for p in multiprocessing.active_children()
                          if p.name.startswith('bench2drive-model-attempt')])

    def test_native_crash_interrupts_blocked_child_and_retries(self):
        started = time.monotonic()
        self.run_case('crash_block')
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual((self.directory / 'result').read_text(), '1')
        crashes = [e for e in self.events() if e['event'] == 'native_crash']
        self.assertEqual([e['native_exit'] for e in crashes], [139])
        self.assertTrue(crashes[0]['native_pid'])
        self.assertTrue(crashes[0]['child_pid'])
        self.assert_reaped()

    def test_python_abort_after_native_crash_is_retried(self):
        self.run_case('crash_abort')
        self.assertEqual((self.directory / 'result').read_text(), '1')
        if os.name == 'posix':
            self.assertTrue((self.directory / 'abort_after_evidence').exists())
        self.assert_reaped()

    def test_deliberate_normal_stop_is_not_a_crash(self):
        self.run_case('normal')
        self.assertEqual((self.directory / 'result').read_text(), '0')
        self.assertEqual(len(self.natives), 1)
        self.assertFalse([e for e in self.events() if e['event'] == 'native_crash'])
        self.assert_reaped()

    def test_model_failure_with_live_native_never_retries(self):
        with self.assertRaisesRegex(RuntimeError, 'model output invalid'):
            self.run_case('model_error')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_abort_without_native_evidence_never_retries(self):
        with self.assertRaisesRegex(RuntimeError, 'child.*6|model.*6'):
            self.run_case('child_abort')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_retry_exhaustion_has_exactly_two_replacements(self):
        with self.assertRaisesRegex(RuntimeError, '139'):
            self.run_case('exhaust')
        self.assertEqual(len(self.natives), 3)
        self.assertEqual(len([e for e in self.events() if e['event'] == 'native_crash']), 3)
        self.assert_reaped()

    def test_smaller_configured_retry_budgets_are_honored(self):
        for budget in (0, 1):
            self.natives.clear()
            with self.subTest(budget=budget), self.assertRaisesRegex(RuntimeError, '139'):
                self.run_case('exhaust', max_restarts=budget)
            self.assertEqual(len(self.natives), budget + 1)
            self.assert_reaped()

    def test_checkpoint_prefix_survives_replacement(self):
        self.run_case('checkpoint')
        self.assertEqual(json.loads((self.directory / 'prefix.json').read_text()),
                         [{'sample_id': 'route1'}])
        crash = next(e for e in self.events() if e['event'] == 'native_crash')
        self.assertEqual(crash['completed_routes'], 1)

    def test_real_runner_preserves_canonical_checkpoint_across_spawned_attempts(self):
        if importlib.util.find_spec('cwmdrivevla.simulation.bench2drive.results') is None:
            self.skipTest('selected-file mirror lacks results module; run on full Linux framework')
        from cwmdrivevla.simulation.bench2drive.checkpoints import load_progress
        from cwmdrivevla.simulation.bench2drive.results import load_worker_results
        expected_ids = ['RouteScenario_1_rep0', 'RouteScenario_2_rep0']
        native_options = []
        def native_factory(**kwargs):
            native_options.append(kwargs)
            (self.directory / 'crash').unlink(missing_ok=True)
            native = SmallNative(directory=str(self.directory), crash=len(native_options) == 1)
            self.natives.append(native)
            return native
        def completed_count():
            return len(load_progress(self.directory / 'out', 0, 'same', expected_ids))
        self.module.supervise(
            _canonical_attempt, (str(self.directory),), carla_factory=native_factory,
            recovery_path=self.directory / 'recovery.jsonl', max_restarts=2,
            deadline=time.monotonic() + 45, shutdown_timeout=.3,
            completed_count=completed_count,
            validate_result=lambda: load_worker_results(self.directory / 'out', 0, signature='same'),
        )
        records = load_worker_results(self.directory / 'out', 0, signature='same')
        snapshot = json.loads((self.directory / 'prefix.snapshot').read_text())
        self.assertEqual([record['sample_id'] for record in records], expected_ids)
        self.assertEqual(records[0], snapshot['records'][0])
        self.assertEqual(len(native_options), 2)
        for kwargs in native_options:
            self.assertEqual(kwargs['rpc_port'], 30000)
            self.assertEqual(kwargs['graphics_adapter'], 3)
            self.assertEqual(kwargs['quality_level'], 'Epic')
            self.assertEqual(kwargs['environment']['NATIVE_LIBRARY_TEST'], 'retained')
        self.assertEqual(native_options[0]['environment']['CUDA_VISIBLE_DEVICES'],
                         native_options[1]['environment']['CUDA_VISIBLE_DEVICES'])
        self.assert_reaped()

    def test_zero_exit_without_done_or_stop_is_rejected(self):
        for mode in ('silent_success', 'missing_stop'):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, 'protocol|acknowledg|lifecycle'):
                self.run_case(mode)
        self.assert_reaped()

    def test_done_message_does_not_override_abnormal_child_exit(self):
        with self.assertRaisesRegex(RuntimeError, '6'):
            self.run_case('done_then_abort')
        self.assert_reaped()

    def test_cached_result_can_finish_without_starting_native(self):
        self.run_case('cached')
        self.assertEqual(self.natives, [])

    def test_unknown_protocol_operation_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'protocol|operation'):
            self.run_case('unknown_operation')
        self.assert_reaped()

    def test_startup_exception_reaps_native_without_retry(self):
        with self.assertRaisesRegex(RuntimeError, 'readiness failed'):
            self.run_case('startup_error')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_observed_startup_native_crash_retries_after_cleanup(self):
        self.run_case('startup_crash')
        self.assertEqual((self.directory / 'result').read_text(), '1')
        crash = next(e for e in self.events() if e['event'] == 'native_crash')
        self.assertEqual(crash['native_exit'], 139)
        self.assertTrue(crash['native_pid'])
        self.assert_reaped()

    def test_primary_model_error_survives_native_cleanup_error(self):
        with self.assertRaisesRegex(RuntimeError, 'model output invalid'):
            self.run_case('model_error_cleanup')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_queued_model_error_wins_over_subsequent_native_cleanup_crash(self):
        with self.assertRaisesRegex(RuntimeError, 'primary model error before cleanup crash'):
            self.run_case('error_before_crash')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_done_with_native_still_running_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'acknowledgement'):
            self.run_case('active_done')
        self.assert_reaped()

    def test_unexpected_zero_native_exit_is_not_retried(self):
        with self.assertRaisesRegex(RuntimeError, 'normally'):
            self.run_case('zero_native_exit')
        self.assertEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_eof_from_live_child_fails_promptly(self):
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, 'EOF|closed|acknowledgement'):
            self.run_case('eof_alive')
        self.assertLess(time.monotonic() - started, 3)
        self.assert_reaped()

    def test_done_requires_actual_result_validation(self):
        def missing_result():
            raise ValueError('missing canonical result')
        with self.assertRaisesRegex(ValueError, 'missing canonical result'):
            self.run_case('cached', validate_result=missing_result)

    def test_global_deadline_cleans_up_without_replacement(self):
        with self.assertRaises(TimeoutError):
            self.run_case('cancel', deadline=time.monotonic() + .8)
        self.assertLessEqual(len(self.natives), 1)
        self.assert_reaped()

    def test_cancellation_during_native_stop_reaps_before_clearing_ownership(self):
        from unittest.mock import patch
        from cwmdrivevla.simulation.bench2drive.carla_process import OwnedCarlaProcess
        executable = self.directory / 'CarlaUE4.sh'
        executable.touch()
        ready = self.directory / 'native_ready'
        owned = OwnedCarlaProcess(carla_root=self.directory, rpc_port=30000,
                                  shutdown_timeout_seconds=.3)
        # A real native subprocess ignores graceful TERM so cleanup must force
        # and reap it after a cancellation interrupts the parent's first wait.
        owned.command = [sys.executable, '-c',
                         "import pathlib,signal,sys,time; "
                         "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                         "pathlib.Path(sys.argv[1]).touch(); time.sleep(30)", str(ready)]
        with patch('cwmdrivevla.simulation.bench2drive.carla_process._port_is_open',
                   side_effect=[False, False, False, True]):
            owned.start()
        native = owned.process
        original_wait = native.wait
        first_wait = True
        def interrupted_wait(timeout=None):
            nonlocal first_wait
            if first_wait:
                first_wait = False
                raise KeyboardInterrupt('scheduler cancellation during shutdown')
            return original_wait(timeout=timeout)
        try:
            limit = time.monotonic() + 3
            while not ready.exists() and time.monotonic() < limit:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            with patch.object(native, 'wait', side_effect=interrupted_wait):
                with self.assertRaisesRegex(KeyboardInterrupt, 'scheduler cancellation'):
                    owned.stop()
            # returncode stays None until the owning Popen actually reaps it.
            self.assertIsNotNone(native.returncode)
            self.assertIsNone(owned.process)
        finally:
            if native.poll() is None:
                native.kill()
            original_wait(timeout=3)

    def test_cancellation_interrupting_child_reap_still_kills_and_joins(self):
        from unittest.mock import patch
        child = multiprocessing.get_context('spawn').Process(
            target=_stubborn_child, args=(str(self.directory),))
        child.start()
        original_join = child.join
        first_join = True
        def interrupted_join(timeout=None):
            nonlocal first_join
            if first_join:
                first_join = False
                raise KeyboardInterrupt('cancellation during existing child cleanup')
            return original_join(timeout)
        try:
            limit = time.monotonic() + 3
            while not (self.directory / 'child_ready').exists() and time.monotonic() < limit:
                time.sleep(.01)
            self.assertTrue((self.directory / 'child_ready').exists())
            with patch.object(child, 'join', side_effect=interrupted_join):
                with self.assertRaisesRegex(KeyboardInterrupt, 'cancellation during existing child cleanup'):
                    self.module._reap_child(child, .3)
            self.assertIsNotNone(child.exitcode)
            self.assertFalse(child.is_alive())
        finally:
            if child.is_alive():
                child.kill()
            original_join(3)

    @unittest.skipUnless(os.name == 'posix', 'SIGTERM cleanup is a POSIX runtime contract')
    def test_parent_sigterm_reaps_model_and_native(self):
        process = multiprocessing.get_context('spawn').Process(
            target=_cancelled_supervisor, args=(str(self.directory),))
        process.start()
        try:
            limit = time.monotonic() + 8
            while not (self.directory / 'ready').exists() and time.monotonic() < limit:
                time.sleep(.01)
            self.assertTrue((self.directory / 'ready').exists())
            pids = [int(p.read_text()) for p in self.directory.glob('*.pid')]
            process.terminate()
            process.join(5)
            self.assertFalse(process.is_alive())
            for pid in pids:
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
        finally:
            if process.is_alive():
                process.kill()
            process.join(3)

    def test_crashing_supervisor_does_not_restart_healthy_sibling(self):
        healthy = self.directory / 'healthy'
        healthy.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            sibling = pool.submit(self.run_case, 'healthy_sibling', directory=healthy)
            crashed = pool.submit(self.run_case, 'crash_block')
            crashed.result(timeout=12)
            sibling.result(timeout=12)
        self.assertEqual((healthy / 'result').read_text(), '0')
        self.assertEqual(len(list(healthy.glob('child-*.pid'))), 1)
        self.assert_reaped()


if __name__ == '__main__':
    unittest.main()
