"""Pack lossless native annotations; never reconstruct actions from canonical XY."""
from __future__ import annotations

import torch


def calibration_batch(samples, native):
    if not (native.scene.use_prope or native.scene.mv_flex_attn_backend == "prope"):
        return {}
    rows = {name:[] for name in ("K","R","t","src_wh")}
    for sample in samples:
        context = sample["meta"]["native_input"]
        calibration = sample["sensors"].get("calibration")
        if not isinstance(calibration,dict):
            raise ValueError("PRoPE requires explicit sensors.calibration for every camera")
        cameras = context["camera_order"]
        per_sample = {name:[] for name in rows}
        for index in range(len(context["image_paths"])):
            camera = calibration.get(cameras[index % len(cameras)])
            if not isinstance(camera,dict):
                raise ValueError("PRoPE calibration missing a required camera")
            for key,shape in (("K",(3,3)),("R",(3,3)),("t",(3,)),("src_wh",(2,))):
                if key not in camera:
                    raise ValueError(f"PRoPE calibration requires {key}")
                value = torch.as_tensor(camera[key],dtype=torch.float32)
                if tuple(value.shape) != shape or not torch.isfinite(value).all() or (key == "src_wh" and not (value > 0).all()):
                    raise ValueError(f"Invalid PRoPE calibration {key}")
                per_sample[key].append(value)
        for key in rows:
            rows[key].append(torch.stack(per_sample[key]))
    return {**{f"prope_{key}":torch.stack(value) for key,value in rows.items()},
            "prope_valid":torch.ones(len(samples),dtype=torch.bool)}


def optional_targets(samples, native):
    sources = [sample["targets"]["planning"]["source"] for sample in samples]
    qh = native.query_head
    result = {}
    if qh.use_integrated_xy_loss or qh.use_centerline_attraction_loss:
        if any(source.get("speed_mps") is None for source in sources):
            raise ValueError("Native integrated XY supervision requires source.speed_mps")
        speeds = torch.tensor([float(source["speed_mps"]) for source in sources],dtype=torch.float32)
        if not torch.isfinite(speeds).all():
            raise ValueError("Native speed_mps must be finite")
        result["speed_mps"] = speeds
    if qh.if_parra_tl:
        for key,dtype in (("trafficlight_valid_int",torch.float32),("trafficlight_colors_list",torch.long),
                          ("trafficlight_direction_weight_list",torch.float32)):
            if any(key not in source for source in sources):
                raise ValueError(f"Enabled trafficlight head requires source.{key}")
            value = torch.tensor([source[key] for source in sources],dtype=dtype)
            shape = (len(sources),) if key == "trafficlight_valid_int" else (len(sources),qh.tl_num_queries)
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid trafficlight supervision {key}")
            result[key] = value
    if native.ld_head.use_ld_head or qh.use_centerline_attraction_loss:
        contexts = [source.get("reward_context") for source in sources]
        if any(not isinstance(ctx,dict) or not isinstance(ctx.get("lanes_ego"),list) for ctx in contexts):
            raise ValueError("Enabled lane/centerline supervision requires source.reward_context.lanes_ego")
        if native.ld_head.use_ld_head:
            from .native.perception.ld.targets import build_ld_targets
            result.update(build_ld_targets(contexts))
        if qh.use_centerline_attraction_loss:
            result.update(collate_centerlines(contexts))
    return result


def collate_centerlines(contexts):
    # Source CLI _collate_centerlines: only typed centerlines attract actions.
    rows = []
    for context in contexts:
        lanes = []
        for lane in context["lanes_ego"]:
            if not isinstance(lane,dict) or str(lane.get("type","")).lower() != "centerline":
                continue
            points = lane.get("points")
            if not isinstance(points,list):
                continue
            clean = [[float(p[0]),float(p[1])] for p in points if isinstance(p,(list,tuple)) and len(p)>=2]
            if len(clean)>=2:
                lanes.append(clean)
        rows.append(lanes)
    max_lanes = max((len(row) for row in rows),default=0)
    max_points = max((len(points) for row in rows for points in row),default=0)
    points = torch.zeros((len(rows),max_lanes,max_points,2),dtype=torch.float32)
    mask = torch.zeros(points.shape[:-1],dtype=torch.bool)
    for i,lanes in enumerate(rows):
        for j,lane in enumerate(lanes):
            points[i,j,:len(lane)] = torch.tensor(lane,dtype=torch.float32)
            mask[i,j,:len(lane)] = True
    if not torch.isfinite(points).all():
        raise ValueError("Centerline points must be finite")
    return {"centerline_points":points,"centerline_point_mask":mask,
            "centerline_available":torch.tensor([bool(row) for row in rows],dtype=torch.bool)}
