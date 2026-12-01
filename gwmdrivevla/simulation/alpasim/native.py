"""Run the pinned official simulator in separate, owned native processes."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml
from .model_process import _identity, started_identity, _process_snapshot, verified_group_members


def read_generated_configs(directory):
    """Validate the one-scene localhost topology emitted by official Wizard."""
    directory = Path(directory)
    user_configs = list(directory.glob("generated-user-config-*.yaml"))
    if not user_configs:
        raise FileNotFoundError(f"missing generated user config in {directory}")
    if len(user_configs) != 1:
        raise ValueError("native smoke requires exactly one generated user config")
    paths = {
        "user": user_configs[0],
        "network": directory / "generated-network-config.yaml",
        "controller": directory / "controller-config.yaml",
        "eval": directory / "eval-config.yaml",
        "metadata": directory / "run_metadata.yaml",
    }
    values = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing official generated config: {path}")
        values[name] = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(values[name], dict):
            raise ValueError(f"official generated config must be a mapping: {path}")
    scenes = values["user"].get("scenes")
    if not isinstance(scenes, list) or len(scenes) != 1:
        raise ValueError("native smoke requires exactly one generated scene")
    endpoints = {}
    for name in ("renderer", "controller"):
        service = values["network"].get(name, {})
        entries = service.get("endpoints") if isinstance(service, dict) else None
        if not isinstance(entries, list) or len(entries) != 1:
            raise ValueError(f"native smoke requires one {name} endpoint")
        entry = entries[0]
        if not isinstance(entry, dict) or entry.get("managed") is not True:
            raise ValueError(f"native {name} endpoint must be Wizard-managed")
        address = entry.get("address", "")
        try:
            host, port_text = address.rsplit(":", 1)
            port = int(port_text)
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"invalid generated {name} address: {address!r}") from exc
        if host not in {"localhost", "127.0.0.1"} or not 0 < port < 65536:
            raise ValueError(f"native {name} endpoint must have a localhost port: {address!r}")
        endpoints[name] = ("127.0.0.1", port)
    if endpoints["renderer"] == endpoints["controller"]:
        raise ValueError("native renderer and controller require distinct ports")
    return {**paths, "endpoints": endpoints}


def native_commands(plan, directory, generated):
    """Use official entry points and generated configs with host filesystem paths."""
    directory = Path(directory)
    prefix = [plan["uv"], "run", "--no-sync"]
    return {
        "renderer": prefix + [
            "alpasim-mtgs-server", f"--user-config={generated['user']}",
            "--host=127.0.0.1", f"--port={generated['endpoints']['renderer'][1]}",
            "--cache-size=2", "--device=cuda",
        ],
        "controller": prefix + [
            "python", "-m", "alpasim_controller.server", "--host=127.0.0.1",
            f"--port={generated['endpoints']['controller'][1]}",
            f"--log_dir={directory / 'controller'}", f"--config={generated['controller']}",
        ],
        "runtime": prefix + [
            "python", "-m", "alpasim_runtime.simulate", f"--user-config={generated['user']}",
            f"--network-config={generated['network']}", f"--log-dir={directory}",
            f"--eval-config={generated['eval']}",
        ],
    }


class OwnedProcesses:
    """Bound execution and stop only subprocesses/groups created by this invocation."""

    def __init__(self, output, *, cwd, env, shutdown_timeout):
        self.output = Path(output)
        self.cwd = str(cwd)
        self.env = env.copy()
        self.shutdown_timeout = shutdown_timeout
        self.processes = {}
        self.streams = {}
        self.evidence_path = self.output / "native_processes.json"
        self.evidence = {
            "cwd": self.cwd,
            "environment": {name: self.env[name] for name in (
                "CUDA_VISIBLE_DEVICES", "UV_PROJECT_ENVIRONMENT", "CC", "CXX", "CUDACXX",
                "CUDA_HOME", "TORCH_CUDA_ARCH_LIST",
            ) if name in self.env},
            "processes": {}, "cleanup_complete": False,
        }
        with self.evidence_path.open("x", encoding="utf-8") as stream:
            json.dump(self.evidence, stream, indent=2)
            stream.write("\n")

    def _save(self):
        for name, process in self.processes.items():
            self.evidence["processes"][name]["returncode"] = process.poll()
        self.evidence_path.write_text(json.dumps(self.evidence, indent=2) + "\n", encoding="utf-8")

    def start(self, name, command):
        if name in self.processes:
            raise ValueError(f"owned process already started: {name}")
        stream = (self.output / f"{name}.log").open("x", encoding="utf-8")
        self.streams[name] = stream
        kwargs = {"start_new_session": True} if os.name == "posix" else {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
        }
        self.evidence["processes"][name] = {"command": list(command), "returncode": None}
        self._save()
        process = subprocess.Popen(
            command, cwd=self.cwd, env=self.env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, **kwargs,
        )
        self.processes[name] = process
        self.evidence["processes"][name].update(pid=process.pid, process_group=process.pid)
        if os.name=='posix':
            self.evidence['processes'][name]['identity']=_identity(process.pid)
            self._save()
            self.evidence['processes'][name]['identity']=started_identity(process.pid)
        self._save()
        return process

    def _check_alive(self, names):
        for name in names:
            code = self.processes[name].poll()
            if code is not None:
                self._save()
                raise RuntimeError(f"native {name} exited with code {code}; see {name}.log")

    def wait(self, name, *, timeout, phase, watch=()):
        deadline = time.monotonic() + timeout
        process = self.processes[name]
        while True:
            self._check_alive(watch)
            code = process.poll()
            if code is not None:
                self._save()
                if code:
                    raise subprocess.CalledProcessError(code, self.evidence["processes"][name]["command"])
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"native {phase} timed out after {timeout}s; see {name}.log")
            time.sleep(min(0.1, remaining))

    def wait_ready(self, endpoints, *, timeout):
        # A listening TCP socket alone does not prove the gRPC server is ready.
        import grpc

        deadline = time.monotonic() + timeout
        for name, (host, port) in endpoints.items():
            with grpc.insecure_channel(f"{host}:{port}") as channel:
                ready = grpc.channel_ready_future(channel)
                try:
                    while True:
                        self._check_alive(endpoints)
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(f"native readiness timed out after {timeout}s waiting for {name}")
                        try:
                            ready.result(timeout=min(0.1, remaining))
                        except grpc.FutureTimeoutError:
                            continue
                        self._check_alive(endpoints)
                        self.evidence["processes"][name]["ready_address"] = f"{host}:{port}"
                        self._save()
                        break
                finally:
                    ready.cancel()

    def close(self):
        errors = []
        for name, process in reversed(list(self.processes.items())):
            try:
                if os.name == "posix":
                    # The child owns a new session/group, even if its leader has exited.
                    try:
                        identity=self.evidence['processes'][name]['identity']
                        members=verified_group_members(identity,_process_snapshot())
                        if members:os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=self.shutdown_timeout)
                except subprocess.TimeoutExpired:
                    if os.name != "posix":
                        process.kill()
                finally:
                    if os.name == "posix":
                        # Also reap descendants that ignored TERM after the leader exited.
                        try:
                            members=verified_group_members(identity,_process_snapshot())
                            if members:os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                process.wait(timeout=self.shutdown_timeout)
                if os.name=='posix':
                    deadline=time.monotonic()+self.shutdown_timeout
                    while verified_group_members(identity,_process_snapshot()):
                        if time.monotonic()>=deadline:raise RuntimeError('owned native descendants remain active')
                        time.sleep(.05)
            except Exception as exc:
                errors.append({"process": name, "type": type(exc).__name__, "message": str(exc)})
        for stream in self.streams.values():
            stream.close()
        self.evidence["cleanup_complete"] = not errors
        if errors:
            self.evidence["cleanup_errors"] = errors
        self._save()
        if errors:
            raise RuntimeError("native process cleanup failed; see native_processes.json")


def run_native(plan, output, environment, wizard_command):
    """Generate official configs, run owned services/runtime, and preserve receipts."""
    output = Path(output)
    environment = environment.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(plan["renderer_gpu"])
    timeouts = plan["native_timeouts"]
    owned = OwnedProcesses(
        output, cwd=plan["runtime_root"], env=environment,
        shutdown_timeout=timeouts["shutdown"],
    )
    try:
        owned.start("wizard", wizard_command)
        owned.wait("wizard", timeout=timeouts["config"], phase="configuration")
        simulation = output / "simulation"
        generated = read_generated_configs(simulation)
        from .effective_configs import generated_config_files
        from .batch import verify_record_files
        config_files=generated_config_files(simulation)
        commands = native_commands(plan, simulation, generated)
        # Never accidentally treat another invocation's server as our own readiness.
        for name, endpoint in generated["endpoints"].items():
            with socket.socket() as sock:
                sock.settimeout(0.2)
                if sock.connect_ex(endpoint) == 0:
                    raise RuntimeError(f"generated {name} endpoint is already occupied: {endpoint}")
        (simulation / "controller").mkdir(exist_ok=True)
        for name in ("renderer", "controller"):
            owned.start(name, commands[name])
        owned.wait_ready(generated["endpoints"], timeout=timeouts["readiness"])
        owned.start("runtime", commands["runtime"])
        owned.wait("runtime", timeout=timeouts["runtime"], phase="runtime", watch=("renderer", "controller"))
        verify_record_files({'raw_files':config_files})
    except BaseException as exc:
        owned.evidence["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            owned.close()
        except Exception:
            if not active_error:
                raise
    return {"native_processes_path": str(owned.evidence_path),'generated_config_files':config_files}
