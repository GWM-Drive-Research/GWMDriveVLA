# Modified for GWMDriveVLA: package integration and release scope.
"""Independent model interpreter with bounded IPC and owned-process cleanup."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import threading
import time
import uuid
from .contracts import ObservationRequirements, OnlinePlan
from .ipc_codec import REQUEST_LIMIT, RESPONSE_LIMIT, encode_frame, decode_frame
from .ipc_observation import pack_observation
from .model_assets import load_manifest, manifest_sha

_POSIX = os.name == 'posix'
_BOOT_ID = Path('/proc/sys/kernel/random/boot_id').read_text().strip() if _POSIX else None


def _identity(pid):
    if os.name != "posix":
        return {"pid":pid}
    p=Path("/proc")/str(pid)
    fields=(p/"stat").read_text().rsplit(")",1)[1].split()
    return {"pid":pid,"uid":p.stat().st_uid,"gid":p.stat().st_gid,"boot_id":_BOOT_ID,
            "pgid":int(fields[2]),"start_ticks":int(fields[19]),"state":fields[0],
            "command":(p/"cmdline").read_bytes().replace(bytes([0]),b" ").decode(errors="replace")}


def started_identity(pid,timeout=3):
    owner=_identity(pid)
    if 'command' not in owner:return owner
    deadline=time.monotonic()+timeout
    current=owner
    while not current['command']:
        if current['state']=='Z' or time.monotonic()>=deadline:
            raise RuntimeError('startup identity has no executable command')
        time.sleep(.01)
        current=_identity(pid)
        if any(current.get(k)!=owner.get(k) for k in ('pid','uid','gid','boot_id','pgid','start_ticks')):
            raise RuntimeError('startup process identity changed')
    return current


def _process_snapshot():
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:result.append(_identity(int(p.name)))
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    return result


def verified_group_members(owner, snapshot):
    result=[]
    for item in snapshot:
        if item['state']=='Z' or item['pgid']!=owner['pgid']:continue
        if item['uid']!=owner['uid'] or item['start_ticks']<owner['start_ticks']:
            raise RuntimeError('foreign or reused process group member')
        if item['pid']==owner['pid'] and item['start_ticks']!=owner['start_ticks']:
            raise RuntimeError('process group leader PID was reused')
        if any(k in owner and item.get(k)!=owner[k] for k in ('gid','boot_id')):
            raise RuntimeError('foreign or reused process group identity')
        result.append(item)
    return result


class ModelProcess:
    def __init__(self,manifest_path,worker_source_root,log_dir):
        self.manifest_path=Path(manifest_path).resolve()
        self.manifest=load_manifest(self.manifest_path)
        self.source_root=Path(worker_source_root).resolve()
        self.log_dir=Path(log_dir)
        self.sha=manifest_sha(self.manifest)
        self.process=None
        self.identity=None
        self.valid=False
        self.replies=queue.Queue(maxsize=2)
        self.lock=threading.Lock()
        self.threads=[]
        self.active_session=None
        self.ready=None

    def checkpoint_manifest(self):
        return self.manifest

    def requirements(self):
        r=dict(self.manifest["requirements"])
        r["camera_order"]=tuple(r["camera_order"])
        r["camera_history_offsets_us"]={k:tuple(v) for k,v in r["camera_history_offsets_us"].items()}
        r["ego_history_offsets_us"]=tuple(r["ego_history_offsets_us"])
        r["future_times_s"]=tuple(r["future_times_s"])
        return ObservationRequirements(**r)

    def _read(self):
        try:
            while True:
                prefix=self.process.stdout.read(4)
                if len(prefix)!=4:
                    raise EOFError("model worker stdout closed")
                n=struct.unpack(">I",prefix)[0]
                if n>RESPONSE_LIMIT:
                    raise ValueError("worker response limit exceeded")
                body=self.process.stdout.read(n)
                reply=decode_frame(prefix+body,RESPONSE_LIMIT)
                self.replies.put(reply,timeout=1)
        except BaseException as exc:
            try:self.replies.put(exc,timeout=1)
            except queue.Full:pass

    def _stderr(self):
        with (self.log_dir/"worker-stderr.log").open("ab") as f:
            for block in iter(lambda:self.process.stderr.read(4096),b""):
                f.write(block);f.flush()

    def start(self,timeout_s=600):
        if self.process is not None:
            raise RuntimeError("worker cannot be restarted")
        self.log_dir.mkdir(parents=True,exist_ok=False)
        environment=dict(os.environ,PYTHONPATH=str(self.source_root),PYTHONDONTWRITEBYTECODE="1",
                         PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                         ALPASIM_WORKER_EVIDENCE=str(self.log_dir.resolve()),TORCHINDUCTOR_COMPILE_THREADS='4')
        command=[self.manifest["environment_python"],"-B","-m",
                 "gwmdrivevla.simulation.alpasim.model_worker","--manifest",str(self.manifest_path)]
        self.process=subprocess.Popen(command,cwd=self.source_root,env=environment,stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=os.name=="posix")
        self.identity=_identity(self.process.pid)
        try:self.identity=started_identity(self.process.pid)
        except BaseException:
            self.close();raise
        (self.log_dir/"worker-identity.json").write_text(json.dumps(self.identity,indent=2))
        for function in (self._read,self._stderr):
            t=threading.Thread(target=function,daemon=True);t.start();self.threads.append(t)
        try:
            reply=self.replies.get(timeout=timeout_s)
            if isinstance(reply,BaseException):raise reply
            header,arrays,images=reply
            if header.get("kind")!="ready" or header.get("manifest_sha")!=self.sha or arrays or images:
                raise ValueError("worker ready identity differs")
            self.ready=header
            (self.log_dir/"worker-ready.json").write_text(json.dumps(header,indent=2))
            self.valid=True
        except BaseException:
            self.close()
            raise

    def _exchange(self,kind,session_id,time_now_us,metadata=None,arrays=None,images=None,timeout_s=30):
        if not self.valid:
            raise RuntimeError("model worker is invalid")
        request_id=uuid.uuid4().hex
        header={"schema_version":1,"kind":kind,"request_id":request_id,"session_id":session_id,
                "time_now_us":time_now_us,"manifest_sha":self.sha,**(metadata or {})}
        frame=encode_frame(header,arrays or {},images or {},REQUEST_LIMIT)
        try:
            # Sender thread keeps a stopped reader from defeating the RPC deadline.
            error=[]
            def send():
                try:self.process.stdin.write(frame);self.process.stdin.flush()
                except BaseException as exc:error.append(exc)
            t=threading.Thread(target=send,daemon=True)
            t.start()
            result=self.replies.get(timeout=timeout_s)
            t.join(timeout=0)
            if error:raise error[0]
            if isinstance(result,BaseException):raise result
            reply,a,i=result
            for field in ("schema_version","request_id","session_id","time_now_us","manifest_sha"):
                if reply.get(field)!=header[field]:
                    raise ValueError("worker reply identity differs: "+field)
            if reply.get("kind")=="error":
                raise ValueError("model worker error: "+str(reply.get("error")))
            if reply.get("kind")!="result":
                raise ValueError("unexpected worker reply")
            return reply,a,i
        except queue.Empty as exc:
            self.valid=False;self.close()
            raise TimeoutError("model worker deadline exceeded") from exc
        except BaseException:
            self.valid=False;self.close()
            raise

    def reset(self,session_id):
        with self.lock:
            if self.active_session not in (None,session_id):
                raise ValueError("only one active model session supported")
            self._exchange("reset",session_id,0)
            self.active_session=session_id

    def release_session(self,session_id):
        if self.active_session!=session_id:
            raise ValueError("session mismatch")
        self.active_session=None

    def predict(self,observation,timeout_s=30):
        with self.lock:
            if self.active_session not in (None,observation.session_id):
                raise ValueError("second active model session")
            h,a,i=pack_observation(observation)
            reply,arrays,images=self._exchange("predict",observation.session_id,observation.time_now_us,h,a,i,timeout_s)
            try:
                if images or set(arrays) not in ({"positions","times"},{"positions","times","yaw"}):
                    raise ValueError("invalid plan response")
                return OnlinePlan(arrays["positions"],arrays["times"],arrays.get("yaw"),self.sha)
            except BaseException:
                self.valid=False;self.close()
                raise

    def _owned_members(self):
        if not _POSIX:
            return [] if self.process.poll() is not None else [self.identity]
        deadline=time.monotonic()+3
        while self.process.poll() is None:
            try:current=_identity(self.process.pid)
            except (FileNotFoundError,ProcessLookupError):break
            if any(current.get(k)!=self.identity[k] for k in ('pid','uid','gid','boot_id','pgid','start_ticks') if k in self.identity):
                raise RuntimeError("worker process identity changed")
            # poll/stat/cmdline are separate observations. The leader may exit
            # between them; still audit every descendant before reporting exit.
            if current['state']=='Z':break
            if not current['command']:
                if time.monotonic()>=deadline:
                    raise RuntimeError('worker command remained empty during exit check')
                time.sleep(.01)
                continue
            if not self.identity['command']:
                if current['command'].strip()!=' '.join(self.process.args):
                    raise RuntimeError('startup worker command differs from owned Popen arguments')
                self.identity['command']=current['command']
            if current['command']!=self.identity['command']:
                raise RuntimeError('worker process command changed')
            break
        return verified_group_members(self.identity,_process_snapshot())

    def _wait_group_exit(self,timeout):
        deadline=time.monotonic()+timeout
        while self._owned_members():
            remaining=deadline-time.monotonic()
            if remaining<=0:return False
            time.sleep(min(.05,remaining))
        return True

    def close(self):
        if self.process is None:
            return
        healthy=self.valid
        self.valid=False
        if healthy and self.process.poll() is None:
            try:
                header={"schema_version":1,"kind":"close","request_id":uuid.uuid4().hex,
                        "session_id":self.active_session or "","time_now_us":0,"manifest_sha":self.sha}
                self.process.stdin.write(encode_frame(header,{}, {},REQUEST_LIMIT));self.process.stdin.flush()
                self.process.wait(timeout=3)
            except (OSError,subprocess.TimeoutExpired):
                pass
        for sig in (signal.SIGTERM,signal.SIGKILL if os.name=="posix" else signal.SIGTERM):
            members=self._owned_members()
            if not members:break
            if os.name=="posix":os.killpg(self.identity["pgid"],sig)
            elif self.process.poll() is None:self.process.terminate()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:pass
            if self._wait_group_exit(3):break
        for t in self.threads:t.join(timeout=1)
        for stream in (self.process.stdin,self.process.stdout,self.process.stderr):
            if stream and not any(t.is_alive() for t in self.threads):
                try:stream.close()
                except OSError:pass
        report=self.audit_exit()
        (self.log_dir/"worker-exit-audit.json").write_text(json.dumps(report,indent=2))
        if not report["exited"]:
            raise RuntimeError("worker group remains alive")

    def audit_exit(self):
        members=[] if self.process is None else self._owned_members()
        return {"exited":not members,"identity":self.identity,"remaining_members":members}
