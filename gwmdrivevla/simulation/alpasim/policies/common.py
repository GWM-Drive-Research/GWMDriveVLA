# Modified for GWMDriveVLA: package integration and release scope.
"""Pure geometry shared by the frozen-model online adapters."""
from __future__ import annotations
import dataclasses
import numpy as np
from ..calibration import rectify_rgb, projection_for_image
from ..contracts import OnlinePlan

NATIVE_TO_RIG = np.array([[0.,1,0,0],[-1,0,0,0],[0,0,1,0],[0,0,0,1]])


def native_history_offsets(poses):
    poses = np.asarray(poses, np.float64)
    if poses.shape != (5,4,4):
        raise ValueError('UniDriveVLA needs five real history poses')
    native = poses @ NATIVE_TO_RIG
    positions = np.c_[native[:,:3,3], np.ones(5)] @ np.linalg.inv(native[-1]).T
    return np.diff(positions[:,:2], axis=0).astype(np.float32)


def prepare_unidrive_image(frame, calibration, image_size):
    import cv2
    rgb, rectified = rectify_rgb(frame, calibration)
    h,w = rgb.shape[:2]; nh,nw = image_size
    transform = np.diag([nw/w,nh/h,1.])
    if (h,w) != (nh,nw):
        rgb = cv2.resize(rgb, (nw,nh), interpolation=cv2.INTER_LINEAR)
    projection = projection_for_image(rectified, transform) @ NATIVE_TO_RIG
    rectified = dataclasses.replace(rectified,intrinsics=transform @ rectified.intrinsics,image_size=(nh,nw))
    return np.ascontiguousarray(rgb[:,:,::-1]), projection.astype(np.float32), rectified


def route_in_pose(observation, pose):
    xyz = observation.route_xyz_local
    if xyz is None:
        # Legacy XY is sufficient only for a planar inverse pose. Tilt couples
        # world Z into rig X/Y, so fabricating ego height silently changes routes.
        if not np.allclose(np.asarray(pose)[:2,2],0.,rtol=0.,atol=1e-10):
            raise ValueError("tilted route transform requires actual world XYZ")
        xyz = np.c_[observation.route_xy_local, np.full(len(observation.route_xy_local),pose[2,3])]
    points = np.c_[xyz, np.ones(len(xyz))]
    return (points @ np.linalg.inv(pose).T)[:,:2].astype(np.float32)


def decoded_plan(prediction, manifest_sha, points, dt):
    planning = prediction['planning']
    if planning.get('representation') != 'absolute' or planning.get('coordinate_system') != 'x_forward_y_left_z_up':
        raise ValueError('frozen decoder must return canonical absolute positions')
    xy = np.asarray(planning['trajectory'],np.float64)
    if xy.shape != (points,2) or abs(float(planning['interval_seconds'])-dt)>1e-9:
        raise ValueError('decoded trajectory grid differs from frozen model')
    return OnlinePlan(xy, np.arange(1,points+1,dtype=np.float64)*dt, None, manifest_sha)


def collated(sample):
    from gwmdrivevla.datasets.collate import canonical_collate
    return canonical_collate([sample])


def base_sample(observation):
    return {'meta':{'sample_id':observation.session_id+':'+str(observation.time_now_us),
                    'scene_id':observation.session_id,'timestamp':observation.time_now_us/1e6},
            'sensors':{},'ego':{},'navigation':{},'features':{},'targets':{}}
