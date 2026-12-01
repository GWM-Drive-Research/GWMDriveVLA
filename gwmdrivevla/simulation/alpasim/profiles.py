# Modified for GWMDriveVLA: package integration and release scope.
"""Declared sampling differences and validation against actual RPC observations."""
from __future__ import annotations
import hashlib
import json
import numpy as np


def sampling_overrides(profile):
    if profile=='official-compatible':return []
    if profile=='unidrivevla-history-warmup-v1':
        # Trajdata MTGS begins with only 0/17ms poses. The frozen Stage2
        # requires two seconds of real history; this explicit experiment
        # changes the GT warmup and is not the default benchmark setting.
        return ['++runtime.simulation_config.force_gt_duration_us=2000000',
                '++runtime.simulation_config.skip_driver_during_force_gt=true']
    raise ValueError('unknown sampling profile')


def validate_profile(requirements, observation):
    now=observation.time_now_us
    interval=observation.time_query_us-now
    if interval>round(requirements.future_times_s[-1]*1e6):raise ValueError('query exceeds native forecast')
    actual=observation.ego_times_us
    expected=np.array(sorted(set(requirements.ego_history_offsets_us)|{0}))+now
    if actual.shape!=expected.shape or np.max(np.abs(actual-expected))>requirements.sync_tolerance_us:
        raise ValueError('actual ego history incompatible')
    camera_errors={}
    geometry={}
    for name in requirements.camera_order:
        times=np.array([f.timestamp_us for f in observation.cameras[name]])
        expected=np.array(requirements.camera_history_offsets_us[name])+now
        if times.shape!=expected.shape or np.max(np.abs(times-expected))>requirements.sync_tolerance_us:
            raise ValueError('actual camera history incompatible: '+name)
        camera_errors[name]=np.abs(times-expected).tolist()
        c=observation.calibration[name]
        geometry[name]={'K':c.intrinsics.tolist(),'camera_to_rig':c.camera_to_rig.tolist(),
                        'lens':c.lens_model,'parameters':{k:v.tolist() for k,v in c.lens_parameters.items()},
                        'image_size':list(c.image_size)}
    digest=hashlib.sha256(json.dumps(geometry,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'status':'passed','query_interval_us':interval,'camera_timestamp_errors_us':camera_errors,
            'ego_history_timestamps_us':actual.tolist(),'calibration_sha256':digest,
            'native_prediction_end_seconds':requirements.future_times_s[-1]}
