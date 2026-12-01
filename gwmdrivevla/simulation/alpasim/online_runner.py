# Modified for GWMDriveVLA: package integration and release scope.
"""Common AlpaSim orchestration for frozen-model worker policies."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from gwmdrivevla.utils.config import normalized_config


def run_online(config, plan, output_dir, *, dry_run=False):
    output=Path(output_dir).resolve()
    if not dry_run and output.exists() and any(output.iterdir()):
        raise FileExistsError('choose a fresh model evaluation output directory')
    output.mkdir(parents=True,exist_ok=True)
    (output/'launch_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if dry_run:
        print(json.dumps(plan,indent=2));return 0
    from .runner import _check_runtime,wizard_command
    from .model_process import ModelProcess
    from .online_driver import GenericOnlineDriver
    from .online_probe import probe_online
    from .acceptance import validate_counters,validate_summary
    from alpasim_grpc.v0 import egodriver_pb2_grpc
    import grpc
    options=normalized_config(config).get('ALPASIM',{})
    result={'schema_version':2,'status':'running','plan':plan,'closed_loop_evaluation':False}
    path=output/('probe_result.json' if plan['mode']=='probe' else 'closed_loop_result.json')
    policy=None;service=None;server=None;executor=None
    try:
        if plan['mode']=='closed_loop':_check_runtime(plan)
        manifest_path=Path(plan['manifest'])
        manifest=json.loads(manifest_path.read_text())
        if manifest['model_name']!=plan['model']:raise ValueError('manifest model differs from launch plan')
        policy=ModelProcess(manifest_path,manifest['source_root'],output/'model-worker')
        policy.start(timeout_s=float(options.get('MODEL_READY_TIMEOUT_SECONDS',900)))
        result['worker_ready']=policy.ready
        service=GenericOnlineDriver(policy,inference_timeout_s=plan['native_timeouts']['inference'],output_dir=output)
        executor=ThreadPoolExecutor(max_workers=4)
        server=grpc.server(executor,options=[('grpc.max_receive_message_length',64*1024*1024)])
        egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(service,server)
        host=str(options.get('HOST','127.0.0.1'))
        port=server.add_insecure_port(f"{host}:{int(options.get('PORT',0))}")
        if not port:raise RuntimeError('unable to bind online driver')
        server.start()
        if plan['mode']=='probe':
            result.update(probe_online(f'{host}:{port}',policy.requirements(),timeout=plan['native_timeouts']['inference']))
        else:
            if plan['execution']!='native':raise ValueError('library model evaluation currently requires native execution')
            from .native import run_native
            env=dict(os.environ,ALPASIM_DRIVER_HOST=host,ALPASIM_DRIVER_PORT=str(port),ALPASIM_NUPLAN_ROOT=plan['data_root'])
            result.update(run_native(plan,output,env,wizard_command(plan,output)))
            summary_path=output/'simulation/aggregate/results-summary.json'
            summary=json.loads(summary_path.read_text());validate_summary(summary)
            result.update(closed_loop_evaluation=True,official_summary=summary,official_summary_path=str(summary_path))
        validate_counters(service.snapshot_counters(),schema_version=2)
        result['status']='passed'
        return 0
    except BaseException as exc:
        result.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
        raise
    finally:
        active_error=sys.exc_info()[0] is not None
        errors=[]
        for cleanup in (lambda:server.stop(0).wait(timeout=10) if server else None,
                        lambda:service.stop() if service else policy.close() if policy else None,
                        lambda:executor.shutdown(wait=True) if executor else None):
            try:cleanup()
            except Exception as exc:errors.append({'type':type(exc).__name__,'message':str(exc)})
        result['counters']=service.snapshot_counters() if service else {}
        try:result['worker_exit_audit']=policy.audit_exit() if policy else None
        except Exception as exc:
            error={'type':type(exc).__name__,'message':str(exc)}
            result['worker_exit_audit']={'exited':False,'error':error}
            errors.append(error)
        if result['status']=='passed' and not errors:
            try:validate_counters(result['counters'],schema_version=2)
            except Exception as exc:errors.append({'type':type(exc).__name__,'message':str(exc)})
        if errors:result.update(status='failed',cleanup_errors=errors)
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'status':result['status'],'mode':plan['mode'],'counters':result['counters']}))
        if errors and not active_error:raise RuntimeError('online model cleanup failed; see result')
