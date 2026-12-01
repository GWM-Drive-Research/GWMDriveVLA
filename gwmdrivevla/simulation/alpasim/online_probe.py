"""Sequential real-RPC model smoke test; synthetic inputs carry no driving score."""
from __future__ import annotations
from io import BytesIO
import math
import time
import uuid
import numpy as np
import grpc
from PIL import Image
from alpasim_grpc.v0 import common_pb2 as common, egodriver_pb2 as ego, sensorsim_pb2
from alpasim_grpc.v0 import egodriver_pb2_grpc


def validate_trajectory(trajectory, now, horizon):
    times = [p.timestamp_us for p in trajectory.poses]
    expected = list(range(now,now+round(horizon*1e6)+1,100000))
    if times != expected: raise ValueError('probe forecast grid differs from native horizon')
    values = [[p.pose.vec.x,p.pose.vec.y,p.pose.vec.z,p.pose.quat.w,p.pose.quat.z] for p in trajectory.poses]
    if not np.isfinite(values).all(): raise ValueError('nonfinite probe trajectory')


def _quaternion(matrix):
    # Stable eigenvector conversion for the synthetic proper rotation only.
    m = matrix
    k = np.array([[m[0,0]-m[1,1]-m[2,2],m[1,0]+m[0,1],m[2,0]+m[0,2],m[2,1]-m[1,2]],
                  [m[1,0]+m[0,1],m[1,1]-m[0,0]-m[2,2],m[2,1]+m[1,2],m[0,2]-m[2,0]],
                  [m[2,0]+m[0,2],m[2,1]+m[1,2],m[2,2]-m[0,0]-m[1,1],m[1,0]-m[0,1]],
                  [m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1],np.trace(m)]])/3
    q = np.linalg.eigh(k)[1][:,-1]
    return common.Quat(x=q[0],y=q[1],z=q[2],w=q[3])


def probe_online(address, requirements, *, timeout=180):
    now = 3000000; session = 'library-probe-'+uuid.uuid4().hex
    angles = {'CAM_FRONT':0,'CAM_FRONT_LEFT':55,'CAM_FRONT_RIGHT':-55,
              'CAM_BACK':180,'CAM_BACK_LEFT':135,'CAM_BACK_RIGHT':-135}
    with grpc.insecure_channel(address) as channel:
        grpc.channel_ready_future(channel).result(timeout=timeout)
        stub = egodriver_pb2_grpc.EgodriverServiceStub(channel)
        version = stub.get_version(common.Empty(),timeout=timeout)
        request = ego.DriveSessionRequest(session_uuid=session,random_seed=42)
        for name in requirements.camera_order:
            camera = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(logical_id=name)
            intr = camera.intrinsics
            intr.logical_id=name;intr.resolution_h=1080;intr.resolution_w=1920
            p=intr.opencv_pinhole_param;p.focal_length_x=1000;p.focal_length_y=1000
            p.principal_point_x=960;p.principal_point_y=540
            theta=math.radians(angles[name]);c,s=math.cos(theta),math.sin(theta)
            rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]]) @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])
            camera.rig_to_camera.quat.CopyFrom(_quaternion(rotation))
            camera.rig_to_camera.vec.z=1.5
            request.rollout_spec.vehicle.available_cameras.append(camera)
        stub.start_session(request,timeout=timeout)
        try:
            offsets=sorted(set(requirements.ego_history_offsets_us)|{0})
            poses=[common.PoseAtTime(timestamp_us=now+t,pose=common.Pose(
                vec=common.Vec3(x=5*t/1e6),quat=common.Quat(w=1))) for t in offsets]
            states=[common.DynamicState(linear_velocity=common.Vec3(x=5)) for _ in offsets]
            stub.submit_egomotion_observation(ego.RolloutEgoTrajectory(session_uuid=session,
                trajectory=common.Trajectory(poses=poses),dynamic_states=states),timeout=timeout)
            stub.submit_route(ego.RouteRequest(session_uuid=session,route=ego.Route(timestamp_us=now,
                waypoints=[common.Vec3(x=20),common.Vec3(x=40)])),timeout=timeout)
            for i,name in enumerate(requirements.camera_order):
                for offset in requirements.camera_history_offsets_us[name]:
                    b=BytesIO();Image.new('RGB',(1920,1080),(32+20*i,80,120)).save(b,'JPEG')
                    stub.submit_image_observation(ego.RolloutCameraImage(session_uuid=session,
                        camera_image=ego.RolloutCameraImage.CameraImage(logical_id=name,
                            frame_start_us=now+offset-30000,frame_end_us=now+offset,image_bytes=b.getvalue())),timeout=timeout)
            start=time.perf_counter()
            result=stub.drive(ego.DriveRequest(session_uuid=session,time_now_us=now,time_query_us=now+500000),timeout=timeout)
            elapsed=time.perf_counter()-start
            validate_trajectory(result.trajectory,now,requirements.future_times_s[-1])
            return {'driver_version':version.version_id,'input':'synthetic_rgb_real_model_rpc',
                    'closed_loop_evaluation':False,'driving_metrics':None,'session':session,
                    'latency_seconds':elapsed,'points':len(result.trajectory.poses),
                    'trajectory':[[p.timestamp_us,p.pose.vec.x,p.pose.vec.y] for p in result.trajectory.poses]}
        finally:
            stub.close_session(ego.DriveSessionCloseRequest(session_uuid=session),timeout=10)
