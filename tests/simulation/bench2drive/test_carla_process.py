from __future__ import annotations

from pathlib import Path

import pytest

import cwmdrivevla.simulation.bench2drive.carla_process as carla_process
from cwmdrivevla.simulation.bench2drive.carla_process import (
    OwnedCarlaProcess,
    build_carla_command,
)


class _FakeProcess:
    def __init__(self, *, return_code=None):
        self.pid = 4321
        self.return_code = return_code
        self.wait_calls = []
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.return_code

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        self.return_code = 0
        return 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


def test_build_carla_command_uses_external_installation(tmp_path):
    executable = tmp_path / "CarlaUE4.sh"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")

    command = build_carla_command(
        tmp_path,
        rpc_port=30002,
        offscreen=True,
        quality_level="Low",
    )

    assert command[0] == str(executable.resolve())
    assert "-carla-rpc-port=30002" in command
    assert "-RenderOffScreen" in command
    assert "-quality-level=Low" in command
    assert all("third_party" not in item for item in command)


def test_owned_process_stops_only_its_started_process_group(
    tmp_path, monkeypatch
):
    executable = tmp_path / "CarlaUE4.sh"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    fake = _FakeProcess()
    popen_calls = []
    signals = []
    monkeypatch.setattr(
        carla_process.subprocess,
        "Popen",
        lambda *args, **kwargs: popen_calls.append((args, kwargs)) or fake,
    )
    monkeypatch.setattr(carla_process, "_port_is_open", lambda *_args: True)
    monkeypatch.setattr(carla_process.os, "getpgid", lambda pid: pid + 10)
    monkeypatch.setattr(
        carla_process.os,
        "killpg",
        lambda process_group, signal: signals.append((process_group, signal)),
    )

    process = OwnedCarlaProcess(
        carla_root=tmp_path,
        rpc_port=30000,
        startup_timeout_seconds=1,
    )
    process.start()
    process.stop()

    assert len(popen_calls) == 1
    assert popen_calls[0][1]["start_new_session"] is True
    assert signals and all(process_group == 4331 for process_group, _ in signals)
    assert fake.wait_calls


def test_owned_process_reports_early_exit_and_readiness_timeout(
    tmp_path, monkeypatch
):
    executable = tmp_path / "CarlaUE4.sh"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    fake = _FakeProcess(return_code=17)
    monkeypatch.setattr(carla_process.subprocess, "Popen", lambda *_a, **_k: fake)
    monkeypatch.setattr(carla_process, "_port_is_open", lambda *_args: False)

    process = OwnedCarlaProcess(
        carla_root=tmp_path,
        rpc_port=30000,
        startup_timeout_seconds=0,
    )

    with pytest.raises(RuntimeError, match="exited with code 17"):
        process.start()


def test_build_carla_command_requires_executable(tmp_path):
    with pytest.raises(FileNotFoundError, match="CarlaUE4.sh"):
        build_carla_command(tmp_path, rpc_port=30000)
