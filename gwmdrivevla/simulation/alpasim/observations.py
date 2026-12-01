"""Per-session causal observation buffers with explicit history matching."""
from __future__ import annotations
import numpy as np
from .contracts import OnlineObservation, numeric


class ObservationStore:
    def __init__(self):
        self.sessions = {}

    def start(self, session_id, calibration):
        if session_id in self.sessions:
            raise ValueError("session already exists")
        self.sessions[session_id]={"calibration":dict(calibration),"images":{k:{} for k in calibration},
                                   "ego":{},"route":{}}

    def add_image(self, session_id, frame):
        session=self.sessions[session_id]
        if frame.camera_id not in session["images"]:
            raise ValueError("uncalibrated camera")
        cache=session["images"][frame.camera_id]
        cache[frame.timestamp_us]=frame
        for t in sorted(cache)[:-128]:
            del cache[t]

    def add_egomotion(self, session_id, timestamp_us, pose_to_local, dynamics):
        pose=numeric(pose_to_local,(4,4))
        values={k:numeric(v) for k,v in dynamics.items()}
        cache=self.sessions[session_id]["ego"]
        cache[int(timestamp_us)]=(pose,values)
        for t in sorted(cache)[:-2048]:
            del cache[t]

    def add_route(self, session_id, timestamp_us, points_local):
        points=numeric(points_local)
        if points.ndim != 2 or points.shape[1] not in (2,3) or len(points)<1:
            raise ValueError("invalid route")
        cache=self.sessions[session_id]["route"]
        cache[int(timestamp_us)]=points
        for t in sorted(cache)[:-128]:
            del cache[t]

    @staticmethod
    def _nearest(cache, target, now, tolerance):
        eligible=[t for t in cache if t<=now]
        if not eligible:
            raise LookupError("missing observed history")
        t=min(eligible,key=lambda t:abs(t-target))
        if abs(t-target)>tolerance:
            raise LookupError(f"history timestamp unavailable: target={target}, nearest={t}")
        return t

    def snapshot(self, session_id, time_now_us, time_query_us, requirements):
        session=self.sessions[session_id]
        images={}
        for name in requirements.camera_order:
            if name not in session["calibration"]:
                raise LookupError(f"missing camera {name}")
            cache=session["images"][name]
            selected=[self._nearest(cache,time_now_us+offset,time_now_us,requirements.sync_tolerance_us)
                      for offset in requirements.camera_history_offsets_us[name]]
            if len(set(selected))!=len(selected):
                raise LookupError("distinct camera history reused")
            images[name]=tuple(cache[t] for t in selected)
        ego=session["ego"]
        offsets=tuple(sorted(set((*requirements.ego_history_offsets_us,0))))
        times=[self._nearest(ego,time_now_us+offset,time_now_us,requirements.sync_tolerance_us) for offset in offsets]
        if len(set(times))!=len(times):
            raise LookupError("distinct ego history reused")
        poses=np.stack([ego[t][0] for t in times])
        keys=set(ego[times[0]][1])
        if any(set(ego[t][1])!=keys for t in times):
            raise LookupError("history dynamics fields differ")
        dynamics={k:np.stack([ego[t][1][k] for t in times]) for k in keys}
        routes=session["route"]
        past=[t for t in routes if t<=time_now_us]
        if not past:
            raise LookupError("missing route history")
        route_time=max(past)
        route=routes[route_time]
        return OnlineObservation(session_id,int(time_now_us),int(time_query_us),poses[-1],
            images,{k:session["calibration"][k] for k in images},np.asarray(times),poses,dynamics,
            np.full(len(route),route_time,np.int64),route[:,:2],
            route if route.shape[1]==3 else None)

    def close(self, session_id):
        del self.sessions[session_id]
