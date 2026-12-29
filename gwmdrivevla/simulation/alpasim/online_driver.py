# Modified for GWMDriveVLA: package integration and release scope.
"""Generic Egodriver RPC service for separately loaded online model policies."""
from __future__ import annotations
import dataclasses
import hashlib
import itertools
import json
import math
from pathlib import Path
import threading
import time
import grpc
import numpy as np
from google.protobuf.json_format import MessageToDict
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common, egodriver_pb2 as ego, egodriver_pb2_grpc
from .calibration import camera_from_proto, pose_matrix
from .contracts import CameraFrame
from .observations import ObservationStore
from .trajectory import cache_online_plan, sample_online_plan
from .profiles import validate_profile


def route_points(values):
    values=np.asarray(values,np.float64)
    if values.ndim!=2 or values.shape[1]!=3:raise ValueError('invalid route shape')
    finite=np.isfinite(values).all(axis=1)
    count=int(finite.sum())
    # Official RouteGenerator.prepare_for_policy deliberately pads its tail
    # with all-NaN rows. They are absent waypoints, never numeric model inputs.
    if not len(values) or not finite[:count].all() or not np.isnan(values[count:]).all():
        raise ValueError('empty or malformed route beyond official trailing NaN padding')
    return values[:count].copy()


def select_camera_mapping(calibration, camera_order):
    target={"CAM_FRONT":0.,"CAM_FRONT_LEFT":math.radians(55),"CAM_FRONT_RIGHT":math.radians(-55),
            "CAM_BACK":math.pi,"CAM_BACK_LEFT":math.radians(135),"CAM_BACK_RIGHT":math.radians(-135)}
    ids=sorted(calibration)
    if len(ids)<len(camera_order) or any(k not in target for k in camera_order):
        raise ValueError("missing required camera views")
    angles={k:math.atan2(calibration[k].camera_to_rig[1,2],calibration[k].camera_to_rig[0,2]) for k in ids}
    def error(name,k):
        return abs(math.atan2(math.sin(angles[k]-target[name]),math.cos(angles[k]-target[name])))
    chosen=tuple(camera_order) if set(camera_order)<=set(calibration) else min(
        itertools.permutations(ids,len(camera_order)),
        key=lambda selected:sum(error(name,k) for name,k in zip(camera_order,selected)))
    if any(error(name,k)>math.radians(45) for name,k in zip(camera_order,chosen)):
        raise ValueError("camera orientations do not cover training views")
    return dict(zip(camera_order,chosen))


class GenericOnlineDriver(egodriver_pb2_grpc.EgodriverServiceServicer):
    def __init__(self,policy,*,inference_timeout_s=30.,output_dir=None):
        self.policy=policy
        self.inference_timeout_s=float(inference_timeout_s)
        self.output_dir=Path(output_dir) if output_dir is not None else None
        self.store=ObservationStore()
        self.sessions={}
        self.last_timestamp={}
        self.mapping={}
        self.pending_routes={}
        self.plans={}
        self.lock=threading.RLock()

    def _require(self,session_id,context):
        if session_id not in self.store.sessions:
            context.abort(grpc.StatusCode.NOT_FOUND,"unknown or closed session")

    def _save(self,session_id,name,data):
        if self.output_dir is None:return
        directory=self.output_dir/"driver-sessions"/hashlib.sha256(session_id.encode()).hexdigest()[:16]
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/name).open("a" if name.endswith(".jsonl") else "w",encoding="utf-8") as f:
            f.write(json.dumps(data,allow_nan=False)+"\n")

    def start_session(self,request,context):
        with self.lock:
            try:
                if self.store.sessions:
                    raise ValueError("only one active model session supported")
                available={c.logical_id:camera_from_proto(c) for c in request.rollout_spec.vehicle.available_cameras}
                mapping=select_camera_mapping(available,self.policy.requirements().camera_order)
                calib={name:dataclasses.replace(available[actual],camera_id=name) for name,actual in mapping.items()}
                self.policy.reset(request.session_uuid)
                self.store.start(request.session_uuid,calib)
                self.mapping[request.session_uuid]=mapping
                self.pending_routes[request.session_uuid]={}
                self.last_timestamp[request.session_uuid]=None
                self.sessions[request.session_uuid]={"genuine_policy_inference":0,"inference_error":0,
                    "straight_fallback":0,"deadline_miss":0,"warmup_requests":0,"cached_plan":0,
                    "checkpoint_manifest_sha":self.policy.sha}
                self._save(request.session_uuid,"available-cameras.json",
                           {"session_id":request.session_uuid,"mapping":mapping,"request":MessageToDict(request,preserving_proto_field_name=True)})
                return common.SessionRequestStatus()
            except Exception as exc:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT,str(exc))

    def close_session(self,request,context):
        with self.lock:
            self._require(request.session_uuid,context)
            self.store.close(request.session_uuid)
            if hasattr(self.policy,"release_session"):self.policy.release_session(request.session_uuid)
            self.plans.pop(request.session_uuid,None)
            self.pending_routes.pop(request.session_uuid,None)
            return common.Empty()

    def submit_image_observation(self,request,context):
        with self.lock:
            self._require(request.session_uuid,context)
            image=request.camera_image
            reverse={v:k for k,v in self.mapping[request.session_uuid].items()}
            if image.logical_id in reverse:
                try:
                    self.store.add_image(request.session_uuid,CameraFrame(reverse[image.logical_id],
                                         int(image.frame_end_us),bytes(image.image_bytes)))
                except Exception as exc:context.abort(grpc.StatusCode.INVALID_ARGUMENT,str(exc))
            return common.Empty()

    def submit_egomotion_observation(self,request,context):
        with self.lock:
            self._require(request.session_uuid,context)
            try:
                poses=list(request.trajectory.poses)
                states=list(request.dynamic_states)
                if len(states)!=len(poses):
                    raise ValueError("online policy requires actual dynamics1:1 with poses")
                prepared=[]
                for p,d in zip(poses,states):
                    fields={"velocity":d.linear_velocity,"acceleration":d.linear_acceleration,"angular_velocity":d.angular_velocity}
                    vectors={k:np.array([v.x,v.y,v.z],np.float64) for k,v in fields.items()}
                    if any(not np.isfinite(v).all() for v in vectors.values()):
                        raise ValueError("nonfinite dynamics")
                    prepared.append((int(p.timestamp_us),pose_matrix(p.pose),vectors))
                for t,p,d in prepared:self.store.add_egomotion(request.session_uuid,t,p,d)
                return common.Empty()
            except Exception as exc:context.abort(grpc.StatusCode.INVALID_ARGUMENT,str(exc))

    def submit_route(self,request,context):
        with self.lock:
            self._require(request.session_uuid,context)
            raw=np.array([[v.x,v.y,v.z] for v in request.route.waypoints],np.float64)
            try:waypoints=route_points(raw)
            except ValueError as exc:context.abort(grpc.StatusCode.INVALID_ARGUMENT,str(exc))
            if not len(waypoints):
                # A route shorter than the official start offset may be entirely
                # padded. No new waypoint was observed: keep the previous world
                # route at its real timestamp, without reanchoring or inventing
                # navigation. With no previous route, snapshot still fails closed.
                self._save(request.session_uuid,'route-inputs.jsonl',{
                    'timestamp_us':int(request.route.timestamp_us),'valid_points':0,
                    'padding_points':len(raw),'disposition':'retain_previous_observed_route'})
                return common.Empty()
            self._save(request.session_uuid,'route-inputs.jsonl',
                {'timestamp_us':int(request.route.timestamp_us),'valid_points':len(waypoints),'padding_points':len(raw)-len(waypoints)})
            self.pending_routes[request.session_uuid][int(request.route.timestamp_us)]=waypoints
            return common.Empty()

    def _flush_routes(self,session_id,now):
        pending=self.pending_routes.get(session_id,{})
        ego_cache=self.store.sessions[session_id]["ego"]
        for t in sorted(list(pending)):
            if t>now:continue
            stamp=self.store._nearest(ego_cache,t,now,1000)
            anchor=ego_cache[stamp][0]
            local=pending[t]@anchor[:3,:3].T+anchor[:3,3]
            self.store.add_route(session_id,t,local)
            self._save(session_id,"route-transforms.jsonl",{
                "route_geometry_revision":"xyz-v2","timestamp_us":t,"ego_timestamp_us":stamp,
                "anchor_to_local":anchor.tolist(),"route_xyz_rig":pending[t].tolist(),
                "route_xyz_local":local.tolist()})
            del pending[t]

    def submit_recording_ground_truth(self,request,context):
        self._require(request.session_uuid,context)
        # Recording targets never enter the online observation store or model.
        return common.Empty()

    def drive(self,request,context):
        with self.lock:
            session_id=request.session_uuid
            self._require(session_id,context)
            counters=self.sessions[session_id]
            try:
                now=int(request.time_now_us);query=int(request.time_query_us)
                previous=self.last_timestamp[session_id]
                if previous is not None and now<previous:
                    raise ValueError("driver time moved backwards")
                if previous==now and session_id in self.plans:
                    counters["cached_plan"]+=1
                    return ego.DriveResponse(trajectory=sample_online_plan(self.plans[session_id],now,query,10.))
                self._flush_routes(session_id,now)
                obs=self.store.snapshot(session_id,now,query,self.policy.requirements())
                profile=validate_profile(self.policy.requirements(),obs)
                self._save(session_id,'profile-validation.json',profile)
                remaining=context.time_remaining()
                timeout=self.inference_timeout_s
                if remaining is not None and math.isfinite(remaining):timeout=min(timeout,max(0.,remaining))
                started=time.monotonic()
                prediction=self.policy.predict(obs,timeout_s=timeout)
                if prediction.checkpoint_manifest_sha!=self.policy.sha:
                    raise ValueError("prediction checkpoint identity differs")
                plan=cache_online_plan(obs,prediction)
                trajectory=sample_online_plan(plan,now,query,10.)
                self.plans[session_id]=plan
                self.last_timestamp[session_id]=now
                counters["genuine_policy_inference"]+=1
                self._save(session_id,"observations.jsonl",{"time_now_us":now,"time_query_us":query,
                    "camera_times":{k:[f.timestamp_us for f in v] for k,v in obs.cameras.items()},
                    "ego_times_us":obs.ego_times_us.tolist(),"route_timestamp_us":obs.route_times_us.tolist(),
                    "route_geometry_revision":"xyz-v2" if obs.route_xyz_local is not None else "legacy-xy",
                    "anchor_to_local":obs.anchor_to_local.tolist(),
                    "route_xyz_local":obs.route_xyz_local.tolist() if obs.route_xyz_local is not None else None,
                    "inference_seconds":time.monotonic()-started,"prediction_end_seconds":float(prediction.sample_times_s[-1])})
                response = ego.DriveResponse(trajectory=trajectory)
                if getattr(self.policy, "manifest", {}).get("model_name") == "alpamayo2edge":
                    # Edge returns one sample. Expose that same forecast to MinADE.
                    response.debug_info.sampled_trajectories.add().CopyFrom(trajectory)
                return response
            except Exception as exc:
                counters["inference_error"]+=1
                if isinstance(exc,TimeoutError):counters["deadline_miss"]+=1
                self._save(session_id,"errors.jsonl",{"time_now_us":int(request.time_now_us),"error":repr(exc)})
                cached=self.store.sessions[session_id]
                self._save(session_id,'observed-history-on-error.json',
                    {'camera_times':{k:sorted(v) for k,v in cached['images'].items()},
                     'ego_times':sorted(cached['ego']),'route_times':sorted(cached['route'])})
                context.abort(grpc.StatusCode.INTERNAL,str(exc))

    def get_version(self,request,context):
        if not self.policy.ready:
            context.abort(grpc.StatusCode.UNAVAILABLE,"model worker not ready")
        return common.VersionId(version_id="gwmdrivevla-"+self.policy.manifest["model_name"]+"-alpasim",
                                git_hash=self.policy.sha,grpc_api_version=API_VERSION_MESSAGE)

    def snapshot_counters(self):
        with self.lock:return {k:dict(v) for k,v in self.sessions.items()}

    def stop(self):
        self.policy.close()
