"""Direct-parent ownership of CARLA and one disposable model attempt.

Only a nonzero exit observed on the parent's own Popen object permits a retry.
The protocol is deliberately synchronous: native start/stop and observations
are serialized in this parent, and every attempt gets a fresh duplex pipe.
"""
from __future__ import annotations

from collections.abc import Callable
import json
import math
import multiprocessing
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from typing import Any

from .carla_process import OwnedCarlaProcess


def _cancel(signum, _frame):
    # A second scheduler signal must not interrupt the cleanup it initiated.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt(signal.Signals(signum).name)


class CarlaProxy:
    """Child-side CARLA context; it never starts or owns a native process."""

    def __init__(self, connection, kwargs):
        self.connection = connection
        self.kwargs = kwargs
        self.process = self
        self.pid = None
        self.active = False

    def _request(self, operation, payload=None):
        self.connection.send((operation, payload))
        try:
            reply = self.connection.recv()
        except EOFError as exc:
            raise RuntimeError('CARLA supervisor connection closed') from exc
        if not isinstance(reply, tuple) or len(reply) != 2 or reply[0] != 'ok':
            raise RuntimeError(f'CARLA supervisor rejected {operation}: {reply!r}')
        return reply[1]

    def start(self):
        self.pid = self._request('start', self.kwargs)
        self.active = True
        return self

    def poll(self):
        return self._request('poll') if self.active else None

    def report_error(self, exc):
        # Send before generator/context cleanup, which can itself block in C++.
        self.connection.send(('error', f'{type(exc).__name__}: {exc}'))

    def stop(self, *, error=None):
        if self.active:
            self._request('stop', error)
            self.active = False

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        try:
            self.stop(error=None if exc is None else f'{exc_type.__name__}: {exc}')
        except BaseException:
            if exc is None:
                raise
        return False


class _ProxyFactory:
    def __init__(self, connection):
        self.connection = connection

    def __call__(self, **kwargs):
        return CarlaProxy(self.connection, kwargs)


def _attempt_entry(connection, target, args, attempt):
    signal.signal(signal.SIGINT, _cancel)
    signal.signal(signal.SIGTERM, _cancel)
    try:
        target(attempt, _ProxyFactory(connection), *args)
        connection.send(('done', None))
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (OSError, EOFError):
            pass
        raise
    finally:
        connection.close()


class _NativeCrash(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f'owned native CARLA exited with code {code}')


def _native_status(native):
    process = getattr(native, 'process', None)
    if process is not None:
        return process.poll()
    # Startup may already have cleaned up. This field contains only an exit
    # observed BEFORE intentional termination, never a cleanup-induced signal.
    return getattr(native, 'observed_exit_code', None)


def _reap_child(child, timeout):
    if child.pid is None:
        return
    try:
        if child.is_alive():
            child.terminate()
        child.join(timeout)
        if child.is_alive():
            child.kill()
            child.join(timeout)
    except BaseException:
        # The first scheduler cancellation may arrive during an already active
        # crash/model-error cleanup. Do not lose this child merely because its
        # graceful join was interrupted; reap it before propagating cancellation.
        if child.is_alive():
            child.kill()
        child.join(timeout)
        raise
    if child.is_alive():
        raise RuntimeError(f'could not reap owned model child {child.pid}')


def supervise(
    attempt_target: Callable[..., Any],
    attempt_args: tuple = (),
    *,
    recovery_path: Path,
    max_restarts: int,
    deadline: float,
    carla_factory: Callable[..., Any] = OwnedCarlaProcess,
    completed_count: Callable[[], int] = lambda: 0,
    validate_result: Callable[[], Any] = lambda: None,
    shutdown_timeout: float = 5.0,
) -> None:
    """Run one worker to acknowledged success or failure within one deadline.

    ``attempt_target(attempt, carla_factory, *attempt_args)`` runs in a spawned
    child. The native factory and checkpoint/result readers run only here.
    Supervisors allocate no GPU objects and do not manage sibling workers.
    """
    if type(max_restarts) is not int or not 0 <= max_restarts <= 2:
        raise ValueError('CLOSED_LOOP.CARLA_CRASH_RETRIES must be an integer from 0 to 2')
    if not math.isfinite(deadline) or not 0 < shutdown_timeout < float('inf'):
        raise ValueError('supervisor deadline and shutdown timeout must be finite')
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, _cancel)
    recovery_path = Path(recovery_path)
    context = multiprocessing.get_context('spawn')
    try:
        for attempt in range(max_restarts + 1):
            if time.monotonic() >= deadline:
                raise TimeoutError('Bench2Drive worker global deadline expired')
            parent, connection = context.Pipe(duplex=True)
            child = context.Process(
                target=_attempt_entry, args=(connection, attempt_target, attempt_args, attempt),
                name=f'bench2drive-model-attempt-{attempt}',
            )
            native = None
            active = False
            started = False
            done = False
            eof = False
            native_pid = None

            def audit(event, **fields):
                recovery_path.parent.mkdir(parents=True, exist_ok=True)
                row = dict(event=event, time=time.time(), attempt=attempt + 1,
                           restart=attempt, native_pid=native_pid, child_pid=child.pid,
                           completed_routes=completed_count(), **fields)
                with recovery_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
                    handle.flush()

            def observe():
                if active:
                    code = _native_status(native)
                    if code not in (None, 0):
                        raise _NativeCrash(code)
                    if code == 0:
                        raise RuntimeError('native CARLA exited normally without a stop request')

            def pending(timeout=0):
                nonlocal eof
                if eof:
                    return False
                try:
                    return parent.poll(timeout)
                except (EOFError, BrokenPipeError):
                    eof = True
                    return False

            try:
                child.start()
                connection.close()
                audit('attempt_started')
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Bench2Drive worker global deadline expired')
                    if pending(.05):
                        try:
                            message = parent.recv()
                        except (EOFError, BrokenPipeError):
                            eof = True
                        else:
                            if not isinstance(message, tuple) or len(message) != 2:
                                raise RuntimeError('invalid CARLA supervisor protocol message')
                            operation, payload = message
                            if done:
                                raise RuntimeError('CARLA supervisor protocol message after done')
                            # A model error queued before its cleanup must retain
                            # priority even when cleanup subsequently kills CARLA.
                            if operation == 'error' or (operation == 'stop' and payload is not None):
                                raise RuntimeError(f'model attempt failed: {payload}')
                            observe()
                            if operation == 'start':
                                if started or not isinstance(payload, dict):
                                    raise RuntimeError('invalid CARLA start lifecycle')
                                started = True
                                # Clamp startup to the original global deadline.
                                kwargs = dict(payload)
                                if 'startup_timeout_seconds' in kwargs:
                                    kwargs['startup_timeout_seconds'] = min(
                                        float(kwargs['startup_timeout_seconds']),
                                        max(.001, deadline - time.monotonic()),
                                    )
                                native = carla_factory(**kwargs)
                                active = True
                                try:
                                    native.start()
                                except Exception as exc:
                                    native_pid = getattr(native, 'pid', None)
                                    observe()
                                    raise RuntimeError(f'CARLA startup failed: {exc}') from exc
                                process = getattr(native, 'process', None)
                                native_pid = getattr(process, 'pid', None)
                                observe()
                                audit('native_started')
                                parent.send(('ok', native_pid))
                            elif operation == 'poll':
                                if not active:
                                    raise RuntimeError('poll outside active CARLA lifecycle')
                                parent.send(('ok', None))
                            elif operation == 'stop':
                                if not active:
                                    raise RuntimeError('stop outside active CARLA lifecycle')
                                # Last authoritative observation precedes intentional stop.
                                observe()
                                active = False
                                native.stop()
                                audit('native_stopped')
                                parent.send(('ok', None))
                            elif operation == 'done':
                                if active:
                                    raise RuntimeError('done without CARLA stop acknowledgement')
                                done = True
                            else:
                                raise RuntimeError(f'unknown CARLA protocol operation: {operation!r}')
                    observe()
                    if child.exitcode is not None:
                        # A dead child may leave queued done/error messages. Drain the
                        # pipe before checking its protocol, without waiting on /proc.
                        observe()
                        if pending():
                            continue
                        child.join(timeout=0)
                        if child.exitcode != 0:
                            raise RuntimeError(f'model child exited with code {child.exitcode}')
                        if not done or active:
                            raise RuntimeError('model child exited without complete lifecycle/result acknowledgement')
                        validate_result()
                        audit('attempt_completed')
                        return
                    if eof:
                        # A closed pipe cannot supply a missing acknowledgement.
                        # Allow the OS exit status a brief chance to settle first.
                        child.join(timeout=.05)
                        if child.is_alive() and not done:
                            raise RuntimeError('model connection closed (EOF) without result acknowledgement')
            except _NativeCrash as exc:
                # Polling itself can span a descheduling interval. Check for a
                # primary error that arrived during that observation as well.
                primary_message = None
                while pending():
                    try:
                        message = parent.recv()
                    except (EOFError, BrokenPipeError):
                        eof = True
                        break
                    if not isinstance(message, tuple) or len(message) != 2:
                        raise RuntimeError('invalid CARLA supervisor protocol message')
                    operation, payload = message
                    if operation == 'error' or (operation == 'stop' and payload is not None):
                        primary_message = payload
                        break
                    if operation not in {'poll', 'stop'}:
                        raise RuntimeError(f'invalid CARLA protocol operation during native crash: {operation!r}')
                # Record evidence before signalling either owned process. Cleanup
                # cannot subsequently reclassify a Python error as a native crash.
                audit('native_crash', native_exit=exc.code,
                      will_retry=primary_message is None and attempt < max_restarts,
                      primary_error=primary_message)
                if primary_message is not None:
                    raise RuntimeError(f'model attempt failed: {primary_message}') from exc
                if attempt >= max_restarts:
                    raise RuntimeError(f'CARLA crash retry budget exhausted: {exc}') from exc
            finally:
                primary_error = sys.exc_info()[1]
                cleanup_errors = []
                try:
                    _reap_child(child, shutdown_timeout)
                except BaseException as exc:
                    cleanup_errors.append(exc)
                finally:
                    try:
                        if native is not None:
                            native.stop()
                    except BaseException as exc:
                        cleanup_errors.append(exc)
                    finally:
                        parent.close()
                        connection.close()
                if cleanup_errors:
                    if primary_error is None:
                        raise RuntimeError(f'owned process cleanup failed: {cleanup_errors}') from cleanup_errors[0]
                    print(f'[bench2drive] cleanup also failed: {cleanup_errors}', file=sys.stderr, flush=True)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


__all__ = ['CarlaProxy', 'supervise']
