# Modified for GWMDriveVLA: package integration and release scope.
"""Binary stdio worker; model dependencies stay in their frozen interpreters."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import traceback
from .ipc_codec import REQUEST_LIMIT, RESPONSE_LIMIT, encode_frame, decode_frame
from .ipc_observation import unpack_observation
from .model_assets import load_manifest, validate_assets, validate_model_config


class SessionGate:
    def __init__(self, reset):
        self.reset_model = reset; self.session = None; self.last_time = None

    def reset(self, session):
        if not session: raise ValueError('empty session')
        self.reset_model(); self.session = session; self.last_time = None

    def predict(self, session, now):
        if session != self.session: raise ValueError('worker session differs')
        if self.last_time is not None and now <= self.last_time:
            raise ValueError('worker time rewind or repeated inference')
        self.last_time = now


def validate_request(header, arrays, images, sha):
    keys = {'schema_version','kind','request_id','session_id','time_now_us','manifest_sha'}
    kind = header.get('kind')
    expected = keys | ({'observation'} if kind == 'predict' else set())
    if set(header) != expected or kind not in {'reset','predict','close'}:
        raise ValueError('unsupported worker request fields')
    if header['schema_version'] != 1 or header['manifest_sha'] != sha:
        raise ValueError('worker request identity differs')
    if not isinstance(header['request_id'],str) or not header['request_id']:
        raise ValueError('missing request identity')
    if not isinstance(header['session_id'],str) or type(header['time_now_us']) is not int:
        raise ValueError('invalid session/time identity')
    if kind != 'predict' and (arrays or images): raise ValueError('unexpected request payload')


def _jsonable(value):
    from collections.abc import Mapping
    if isinstance(value,Mapping): return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_jsonable(v) for v in value]
    if hasattr(value,'item'): return value.item()
    return value


def compact_load_report(report, directory):
    payload=json.dumps(_jsonable(report),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    path=Path(directory)/'checkpoint-load-report.json'
    with path.open('xb') as f:f.write(payload)
    compact={k:v for k,v in report.items() if isinstance(v,(str,int,float,bool))}
    compact.update(full_report_path=str(path),full_report_bytes=len(payload),
                   full_report_sha256=hashlib.sha256(payload).hexdigest())
    return compact


def load_policy(manifest, sha):
    import yaml
    config = manifest['model_config']
    if not isinstance(config,dict): config = yaml.safe_load(Path(config).read_text())
    validate_model_config(manifest['model_name'],config,checkpoint_role=manifest['checkpoint_role'])
    import torch
    from gwmdrivevla.models import build_model, build_processor
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if not torch.cuda.is_available(): raise RuntimeError('model worker requires approved GPU')
    torch.cuda.set_device(0)
    reports = []
    original = torch.nn.Module.load_state_dict
    def observed_load(model, state, *args, **kwargs):
        result = original(model,state,*args,**kwargs)
        reports.append({'module':type(model).__name__,'keys':len(state),
                        'strict':kwargs.get('strict',args[0] if args else True),
                        'missing':list(result.missing_keys),'unexpected':list(result.unexpected_keys)})
        return result
    torch.nn.Module.load_state_dict = observed_load
    try: model = build_model(config,device='cuda:0')
    finally: torch.nn.Module.load_state_dict = original
    model.eval()
    processor = build_processor(config,model=model)
    if manifest['model_name'] == 'alpamayo2edge':
        from .policies.alpamayo2edge import Alpamayo2EdgePolicy
        counts={k:len(model.loading_info.get(k,[])) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')}
        if any(counts.values()):
            raise ValueError('Native Edge checkpoint did not load strictly')
        report={'loader':'official_alpamayo2_edge','strict_complete_load':True,**counts,
                'input_contract':'alpamayo2edge-mtgs-transfer-v1',
                'official_NuRec_reproduction':False}
        policy=Alpamayo2EdgePolicy(model,processor,manifest,sha)
    elif manifest['model_name'] == 'unidrivevla':
        from .policies.unidrivevla import UniDriveVLAPolicy
        report = _jsonable(model.native_model._gwmdrivevla_checkpoint_load_report)
        if not report.get('matched') or any(report.get(k) for k in ('missing','unexpected','mismatched_shape')):
            raise ValueError('UniDriveVLA checkpoint tensor audit failed')
        policy = UniDriveVLAPolicy(model,processor,manifest,sha)
    else:
        raise ValueError('unsupported online model in this distribution')
    return policy,report,{'python':sys.version.split()[0],'torch':torch.__version__,
                         'numpy':__import__('numpy').__version__,'cuda':torch.version.cuda}


def main(argv=None):
    args = argparse.ArgumentParser()
    args.add_argument('--manifest',required=True)
    options = args.parse_args(argv)
    # Keep an unbuffered duplicate for protocol output before redirecting model logs.
    output = os.fdopen(os.dup(sys.stdout.fileno()),'wb',buffering=0)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    input_stream = sys.stdin.buffer
    manifest = load_manifest(Path(options.manifest)); sha = validate_assets(manifest)
    policy, report, environment = load_policy(manifest,sha)
    report=compact_load_report(report,os.environ['ALPASIM_WORKER_EVIDENCE'])
    gate = SessionGate(policy.reset)
    output.write(encode_frame({'schema_version':1,'kind':'ready','manifest_sha':sha,
                              'requirements':manifest['requirements'],'load_report':report,
                              'environment':environment}, {}, {}, RESPONSE_LIMIT))
    while True:
        prefix = input_stream.read(4)
        if not prefix: return 0
        if len(prefix)!=4: raise ValueError('truncated worker frame')
        size = struct.unpack('>I',prefix)[0]
        if size>REQUEST_LIMIT: raise ValueError('worker input exceeds limit')
        header, arrays, images = decode_frame(prefix+input_stream.read(size),REQUEST_LIMIT)
        validate_request(header,arrays,images,sha)
        reply = {k:header[k] for k in ('schema_version','request_id','session_id','time_now_us','manifest_sha')}
        result = {}
        try:
            if header['kind']=='close': return 0
            if header['kind']=='reset': gate.reset(header['session_id'])
            else:
                observation = unpack_observation(header,arrays,images)
                if observation.session_id!=header['session_id'] or observation.time_now_us!=header['time_now_us']:
                    raise ValueError('observation identity differs')
                gate.predict(observation.session_id,observation.time_now_us)
                import torch
                with torch.inference_mode(): plan = policy.predict(observation)
                result = {'positions':plan.positions_xy,'times':plan.sample_times_s}
                if plan.relative_yaw is not None: result['yaw']=plan.relative_yaw
            reply['kind']='result'
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply.update(kind='error',error=type(exc).__name__+': '+str(exc))
            output.write(encode_frame(reply,{}, {},RESPONSE_LIMIT))
            return 1
        output.write(encode_frame(reply,result,{},RESPONSE_LIMIT))


if __name__ == '__main__':
    raise SystemExit(main())
