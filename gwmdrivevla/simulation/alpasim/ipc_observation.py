"""Pure numeric observation serialization, independent of protobuf and Torch."""
from .contracts import CameraCalibration, CameraFrame, OnlineObservation


def pack_observation(obs):
    arrays={"anchor":obs.anchor_to_local,"ego_times":obs.ego_times_us,"ego_poses":obs.ego_poses_to_local,
            "route_times":obs.route_times_us,"route_xy":obs.route_xy_local}
    header={"observation":{"session_id":obs.session_id,"time_now_us":obs.time_now_us,"time_query_us":obs.time_query_us,
                           "dynamics":list(obs.dynamics),"cameras":[],
                           "route_geometry":"xyz" if obs.route_xyz_local is not None else "xy"}}
    if obs.route_xyz_local is not None:
        arrays["route_xyz"]=obs.route_xyz_local
    images={}
    for key,value in obs.dynamics.items():
        arrays["dyn_"+key]=value
    for n,(name,frames) in enumerate(obs.cameras.items()):
        c=obs.calibration[name]
        prefix="c"+str(n)
        arrays[prefix+"_K"]=c.intrinsics
        arrays[prefix+"_T"]=c.camera_to_rig
        for key,value in c.lens_parameters.items():
            arrays[prefix+"_lens_"+key]=value
        item={"name":name,"prefix":prefix,"lens_model":c.lens_model,
              "lens_keys":list(c.lens_parameters),"image_size":list(c.image_size),"frames":[]}
        for j,f in enumerate(frames):
            key=prefix+"_f"+str(j)
            images[key]=f.encoded_bytes
            item["frames"].append({"key":key,"timestamp_us":f.timestamp_us,"encoding":f.encoding})
        header["observation"]["cameras"].append(item)
    return header,arrays,images


def unpack_observation(header,arrays,images):
    h=header["observation"]
    calibration={};cameras={}
    used_arrays={"anchor","ego_times","ego_poses","route_times","route_xy"}
    geometry=h.get("route_geometry","xy")
    if geometry not in ("xy","xyz"):
        raise ValueError("unknown route geometry")
    if geometry=="xyz":used_arrays.add("route_xyz")
    used_images=set()
    for c in h["cameras"]:
        prefix=c["prefix"];name=c["name"]
        if name in calibration:
            raise ValueError("duplicate camera")
        keys={prefix+"_K",prefix+"_T",*(prefix+"_lens_"+k for k in c["lens_keys"])}
        used_arrays.update(keys)
        calibration[name]=CameraCalibration(name,c["lens_model"],arrays[prefix+"_K"],
            {k:arrays[prefix+"_lens_"+k] for k in c["lens_keys"]},
            arrays[prefix+"_T"],tuple(c["image_size"]))
        cameras[name]=tuple(CameraFrame(name,f["timestamp_us"],images[f["key"]],f["encoding"]) for f in c["frames"])
        used_images.update(f["key"] for f in c["frames"])
    used_arrays.update("dyn_"+k for k in h["dynamics"])
    if used_arrays!=set(arrays) or used_images!=set(images):
        raise ValueError("unexpected or missing observation members")
    return OnlineObservation(h["session_id"],h["time_now_us"],h["time_query_us"],arrays["anchor"],
        cameras,calibration,arrays["ego_times"],arrays["ego_poses"],
        {k:arrays["dyn_"+k] for k in h["dynamics"]},arrays["route_times"],arrays["route_xy"],
        arrays["route_xyz"] if geometry=="xyz" else None)
