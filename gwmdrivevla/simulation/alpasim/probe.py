# Modified for GWMDriveVLA: package integration and release scope.
"""Real gRPC probe with synthetic images; this produces no driving score."""

import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import grpc
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import egodriver_pb2 as ego
from alpasim_grpc.v0 import egodriver_pb2_grpc, sensorsim_pb2
from PIL import Image

CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")
NOW_US = 1_000_000


def probe(address: str, *, timeout: float = 180) -> dict:
    sessions = [
        (f"probe-{uuid.uuid4().hex}", 0.0, 32, 5.0),
        (f"probe-{uuid.uuid4().hex}", 100.0, 224, -5.0),
    ]
    started = []
    with grpc.insecure_channel(address) as channel:
        grpc.channel_ready_future(channel).result(timeout=timeout)
        stub = egodriver_pb2_grpc.EgodriverServiceStub(channel)
        version = stub.get_version(common.Empty(), timeout=timeout)
        if version.version_id != "gwmdrivevla-transfuser-alpasim":
            raise ValueError("probe contacted an unexpected driver")
        if version.grpc_api_version != API_VERSION_MESSAGE:
            raise ValueError("driver and client gRPC API versions differ")
        try:
            for name, x, pixel, route_y in sessions:
                cameras = []
                for camera_id in CAMERAS:
                    camera = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
                        logical_id=camera_id
                    )
                    camera.intrinsics.logical_id = camera_id
                    camera.intrinsics.resolution_h = 1080
                    camera.intrinsics.resolution_w = 1920
                    cameras.append(camera)
                request = ego.DriveSessionRequest(session_uuid=name, random_seed=pixel)
                request.rollout_spec.vehicle.available_cameras.extend(cameras)
                stub.start_session(request, timeout=timeout)
                started.append(name)
                pose = common.PoseAtTime(
                    timestamp_us=NOW_US,
                    pose=common.Pose(vec=common.Vec3(x=x), quat=common.Quat(w=1)),
                )
                stub.submit_egomotion_observation(
                    ego.RolloutEgoTrajectory(
                        session_uuid=name,
                        trajectory=common.Trajectory(poses=[pose]),
                        dynamic_states=[common.DynamicState(linear_velocity=common.Vec3(x=5))],
                    ),
                    timeout=timeout,
                )
                stub.submit_route(
                    ego.RouteRequest(
                        session_uuid=name,
                        route=ego.Route(
                            timestamp_us=NOW_US, waypoints=[common.Vec3(x=20, y=route_y)]
                        ),
                    ),
                    timeout=timeout,
                )
                buffer = BytesIO()
                Image.new("RGB", (1920, 1080), (pixel, pixel, pixel)).save(buffer, "JPEG")
                for camera_id in CAMERAS:
                    stub.submit_image_observation(
                        ego.RolloutCameraImage(
                            session_uuid=name,
                            camera_image=ego.RolloutCameraImage.CameraImage(
                                frame_start_us=NOW_US - 30_000,
                                frame_end_us=NOW_US,
                                image_bytes=buffer.getvalue(),
                                logical_id=camera_id,
                            ),
                        ),
                        timeout=timeout,
                    )

            def drive(session):
                name, x, _, _ = session
                start = time.perf_counter()
                response = stub.drive(
                    ego.DriveRequest(
                        session_uuid=name, time_now_us=NOW_US, time_query_us=1_500_000
                    ),
                    timeout=timeout,
                )
                elapsed = time.perf_counter() - start
                poses = response.trajectory.poses
                stamps = [p.timestamp_us for p in poses]
                if len(poses) != 41 or stamps != list(range(NOW_US, 5_000_001, 100_000)):
                    raise ValueError("invalid trajectory time axis")
                if abs(poses[0].pose.vec.x - x) > 1e-4:
                    raise ValueError("session-local trajectory anchor was lost")
                values = [[p.pose.vec.x, p.pose.vec.y, p.pose.quat.w, p.pose.quat.z] for p in poses]
                if not all(math.isfinite(v) for row in values for v in row):
                    raise ValueError("nonfinite RPC trajectory")
                return {
                    "session": name,
                    "points": len(poses),
                    "latency_seconds": elapsed,
                    "positions_xy": [[p.pose.vec.x, p.pose.vec.y] for p in poses],
                }

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(drive, sessions))
            return {
                "driver_version": version.version_id,
                "grpc_api_version": ".".join(
                    str(getattr(version.grpc_api_version, name))
                    for name in ("major", "minor", "patch")
                ),
                "input": "synthetic_constant_rgb",
                "sessions": results,
                "closed_loop_evaluation": False,
                "driving_metrics": None,
            }
        finally:
            for name in started:
                stub.close_session(ego.DriveSessionCloseRequest(session_uuid=name), timeout=10)
