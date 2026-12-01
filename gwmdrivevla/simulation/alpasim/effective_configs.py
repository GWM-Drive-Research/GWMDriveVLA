# Modified for GWMDriveVLA: package integration and release scope.
"""Seal actual official generated configurations and validate declared profiles."""
from __future__ import annotations
import hashlib
from pathlib import Path
import yaml
from .native import read_generated_configs


def generated_config_files(directory):
    paths=read_generated_configs(directory)
    return [{'path':str(p),'bytes':p.stat().st_size,
             'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            for key,p in paths.items() if key!='endpoints']


def audit_effective_configs(directory,scene_id,profile,expected_eval=None,expected_controller=None):
    paths=read_generated_configs(directory)
    values={k:yaml.safe_load(p.read_text(encoding='utf-8')) for k,p in paths.items() if k!='endpoints'}
    if values['user']['scenes']!=[{'scene_id':scene_id}]:raise ValueError('generated scene identity differs')
    if profile not in {'unidrivevla-history-warmup-v1'}:
        raise ValueError('unverified effective profile')
    dense=False
    simulation=values['user']['simulation_config']
    expected={'force_gt_duration_us':500000 if dense else 2000000,'control_timestep_us':500000,
              'pose_reporting_interval_us':50000 if dense else 0,'skip_driver_during_force_gt':True,
              'n_rollouts':1,'n_sim_steps':200,'send_recording_ground_truth':False}
    if any(simulation.get(k)!=v for k,v in expected.items()):raise ValueError('effective runtime profile differs')
    cameras=simulation['cameras']
    if len(cameras)!=8 or len({c['logical_id'] for c in cameras})!=8 or any(
        c['frame_interval_us']!=(100000 if dense else 500000) for c in cameras):
        raise ValueError('effective camera sampling differs')
    if expected_eval is not None and values['eval']!=expected_eval:raise ValueError('official scoring config differs')
    if expected_controller is not None and values['controller']!=expected_controller:raise ValueError('official controller config differs')
    if values['metadata'].get('run_name')!='e2e_challenge_nuplan_full':raise ValueError('official full preset differs')
    return {'scene_id':scene_id,'profile':profile,'runtime':expected,'camera_interval_us':100000 if dense else 500000,
            'raw_files':generated_config_files(directory)}
