"""Lifecycle ownership for one external CARLA server process."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
import signal
import socket
import subprocess
import time
from typing import Any

from .topology import CARLA_PORTS_PER_WORKER


def build_carla_command(
    carla_root: str | Path,
    *,
    rpc_port: int,
    offscreen: bool = True,
    quality_level: str = "Epic",
    executable_name: str = "CarlaUE4.sh",
    graphics_adapter: int | None = None,
) -> list[str]:
    """Build a CARLA command from an external installation root."""

    executable = (Path(carla_root).expanduser() / executable_name).resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"CARLA executable does not exist: {executable}")
    command = [
        str(executable),
        f"-carla-rpc-port={int(rpc_port)}",
        f"-carla-streaming-port={int(rpc_port) + 1}",
        f"-carla-secondary-port={int(rpc_port) + 2}",
        f"-quality-level={quality_level}",
        "-nosound",
    ]
    if offscreen:
        command.append("-RenderOffScreen")
    if graphics_adapter is not None:
        if type(graphics_adapter) is not int or graphics_adapter < 0:
            raise ValueError("graphics adapter must be a non-negative integer")
        command.append(f"-graphicsadapter={graphics_adapter}")
    return command


def _port_is_open(host: str, port: int, timeout_seconds: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except OSError:
        return False


class OwnedCarlaProcess:
    """Start, await, and stop exactly one CARLA process group."""

    def __init__(
        self,
        *,
        carla_root: str | Path,
        rpc_port: int,
        host: str = "127.0.0.1",
        startup_timeout_seconds: float = 120.0,
        shutdown_timeout_seconds: float = 20.0,
        offscreen: bool = True,
        quality_level: str = "Epic",
        log_path: str | Path | None = None,
        graphics_adapter: int | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self.command = build_carla_command(
            carla_root,
            rpc_port=rpc_port,
            offscreen=offscreen,
            quality_level=quality_level,
            graphics_adapter=graphics_adapter,
        )
        # Keep native renderer library overrides out of the model process.
        self.environment = os.environ.copy()
        self.environment.update(environment or {})
        self.rpc_port = int(rpc_port)
        self.host = str(host)
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self.shutdown_timeout_seconds = float(shutdown_timeout_seconds)
        self.log_path = Path(log_path).expanduser() if log_path is not None else None
        self.process: subprocess.Popen[Any] | None = None
        # Keep authoritative evidence when startup cleanup clears Popen.
        # This is never populated with an exit caused by our own stop().
        self.observed_exit_code: int | None = None
        self.pid: int | None = None
        self._process_group_id: int | None = None
        self._log_handle: Any = None

    def start(self) -> "OwnedCarlaProcess":
        if self.process is not None:
            raise RuntimeError("CARLA process has already been started")
        for port in range(self.rpc_port, self.rpc_port + CARLA_PORTS_PER_WORKER):
            if _port_is_open(self.host, port):
                raise RuntimeError(
                    f"CARLA port {port} is already in use; refusing to attach to "
                    "a process this worker does not own"
                )
        output: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_path.open("ab")
            output = self._log_handle
        self.process = subprocess.Popen(
            self.command,
            cwd=str(Path(self.command[0]).parent),
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=self.environment,
        )
        self.pid = self.process.pid
        if os.name == "posix":
            try:
                self._process_group_id = os.getpgid(self.process.pid)
            except ProcessLookupError:
                # start_new_session=True makes the launcher PID the process-group
                # ID.  Retain it even if the launcher exits before this lookup so
                # stop() can still reap an inherited CARLA child.
                self._process_group_id = self.process.pid
        deadline = time.monotonic() + self.startup_timeout_seconds
        while True:
            return_code = self.process.poll()
            if return_code is not None:
                self.stop()
                raise RuntimeError(
                    f"CARLA on port {self.rpc_port} exited with code {return_code} "
                    "before becoming ready"
                )
            if _port_is_open(self.host, self.rpc_port):
                return self
            if time.monotonic() >= deadline:
                self.stop()
                raise TimeoutError(
                    f"CARLA on port {self.rpc_port} was not ready within "
                    f"{self.startup_timeout_seconds:g} seconds"
                )
            time.sleep(0.25)

    def stop(self) -> None:
        process = self.process
        if process is None:
            self._close_log()
            return
        try:
            observed = process.poll()
            if observed is not None:
                self.observed_exit_code = observed
            if observed is None:
                if os.name == "posix":
                    assert self._process_group_id is not None
                    try:
                        os.killpg(self._process_group_id, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
                try:
                    process.wait(timeout=self.shutdown_timeout_seconds)
                except subprocess.TimeoutExpired:
                    if os.name != "posix":
                        process.kill()
            if os.name == "posix" and self._process_group_id is not None:
                # CarlaUE4.sh may exit after SIGTERM while its UE4 child ignores
                # the signal.  Always reap the owned session with SIGKILL after
                # giving it the graceful shutdown window.
                try:
                    os.killpg(self._process_group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.poll() is None:
                process.wait(timeout=self.shutdown_timeout_seconds)
        except BaseException:
            # Scheduler cancellation can arrive while the graceful wait is in
            # progress. Reap the owned session before propagating that interrupt;
            # otherwise finally would discard the only ownership references.
            if os.name == "posix" and self._process_group_id is not None:
                try:
                    os.killpg(self._process_group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                process.kill()
            process.wait(timeout=self.shutdown_timeout_seconds)
            raise
        finally:
            # Retain ownership if even forced cleanup could not reap the child,
            # allowing the supervisor's outer finally to make its final attempt.
            if process.poll() is not None:
                self.process = None
                self._process_group_id = None
                self._close_log()

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def __enter__(self) -> "OwnedCarlaProcess":
        return self.start()

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.stop()


__all__ = ["OwnedCarlaProcess", "build_carla_command"]
