"""Immutable attempts and explicit infrastructure/reboot gates for scene batches."""
from __future__ import annotations
import time
import hashlib
import math
from pathlib import Path


class InfrastructureStop(RuntimeError):
    pass


def terminal_records(state):
    records={}
    for record in state['records']:
        previous=records.get(record['scene_id'])
        if previous and previous['status']=='evaluated':continue
        records[record['scene_id']]=record
    return records


def add_attempt(state, record):
    previous=terminal_records(state).get(record['scene_id'])
    if previous and previous['status']=='evaluated':raise ValueError('accepted driving result cannot be rescored')
    if record['status'] not in {'evaluated','failed'}:raise ValueError('unknown attempt status')
    state['records'].append(record)
    state['consecutive_infrastructure_failures']=(state.get('consecutive_infrastructure_failures',0)+1
        if record['status']=='failed' else 0)
    if state['consecutive_infrastructure_failures']>=3:
        state['state']='stopped_infrastructure'
        raise InfrastructureStop('three consecutive infrastructure failures; diagnose before resuming')


def may_start_scene(utc_epoch):
    clock=time.gmtime(utc_epoch+8*3600)
    return not (clock.tm_hour==2 and clock.tm_min>=30 or clock.tm_hour==3 and clock.tm_min<15)


def reboot_shutdown_due(utc_epoch):
    clock=time.gmtime(utc_epoch+8*3600)
    # Leave four minutes for six owned-group shutdowns and receipt persistence.
    return clock.tm_hour==2 and clock.tm_min>=56 or clock.tm_hour==3 and clock.tm_min<15


def accept_scene_result(result, scene_id, model, profile, manifest_sha):
    from .acceptance import validate_counters, validate_summary
    if (result.get('schema_version')!=2 or result.get('status')!='passed' or
        result.get('closed_loop_evaluation') is not True):
        raise ValueError('scene infrastructure did not pass')
    plan=result['plan']
    if plan['model']!=model or plan['profile']!=profile:
        raise ValueError('scene model/profile identity differs')
    validate_counters(result['counters'],schema_version=2)
    if any(c['checkpoint_manifest_sha']!=manifest_sha for c in result['counters'].values()):
        raise ValueError('scene manifest identity differs')
    if result.get('worker_exit_audit',{}).get('exited') is not True:
        raise ValueError('worker exit not verified')
    validate_summary(result['official_summary'])
    r=result['official_summary']['rollouts'][0]
    if r['clipgt_id']!=scene_id:raise ValueError('scene ID differs from frozen selection')
    return dict(scene_id=scene_id,status='evaluated',score=r['score'],driving_status=r['status'],
                driving_passed=r['passed'],failure_reason=r.get('failure_reason'),
                genuine_policy_inference=sum(c['genuine_policy_inference'] for c in result['counters'].values()),
                inference_error=0,straight_fallback=0,deadline_miss=0)


def gate_ready(state, count):
    if count not in (1,5,100):raise ValueError('unknown scene gate')
    records=terminal_records(state)
    return all(records.get(scene,{}).get('status')=='evaluated' for scene in state['scene_ids'][:count])


def verify_record_files(record):
    if not record.get('raw_files'):raise ValueError('missing raw attempt evidence')
    for item in record['raw_files']:
        p=Path(item['path'])
        if not p.is_file() or p.stat().st_size!=item['bytes']:
            raise ValueError('raw attempt file missing or size differs')
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        if h.hexdigest()!=item['sha256']:raise ValueError('raw attempt file SHA differs')


def validate_batch_summary(state, summary):
    scenes=state['scene_ids'];records=terminal_records(state);rows=summary.get('rollouts',[])
    valid=(summary.get('schema_version')==1 and summary.get('scene_score_enabled') is True and
           len(scenes)==len(set(scenes)) and set(records)==set(scenes) and
           all(r['status']=='evaluated' for r in records.values()) and
           len(rows)==len(scenes) and {r['clipgt_id'] for r in rows}==set(scenes))
    valid=valid and all(type(r.get('score')) in (int,float) and math.isfinite(r['score']) and
                       0<=r['score']<=1 and type(r.get('passed')) is bool for r in rows)
    if not valid:raise ValueError('batch requires unique complete scenes and finite official scores')
    return {'mean_scene_score':sum(r['score'] for r in rows)/len(scenes),
            'driving_passes':sum(r['passed'] for r in rows)}


def validate_start_receipt(owner, declared, task_root, live_members):
    owner=dict(owner)
    if owner['uid']!=1008 or owner['gid']!=1008:raise ValueError('unexpected owned process UID/GID')
    if owner['command']:
        if str(task_root) not in owner['command']:raise ValueError('process command outside task')
        return owner
    # A kernel exec race in an old receipt may be audited after proven exit,
    # but never authorizes a signal. Keep observed and declared fields distinct.
    if live_members or not declared or not isinstance(declared,list):
        raise ValueError('empty startup command cannot authorize live group control')
    try:Path(declared[0]).resolve().relative_to(Path(task_root).resolve())
    except ValueError as exc:raise ValueError('declared launch executable outside task') from exc
    owner.update(startup_command_observed=False,declared_launch_command=list(declared))
    return owner
