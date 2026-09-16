from __future__ import annotations

from typing import Any

import torch

from ..geometric_adapter import GeometryAdapter, GeometryAdapterOutputs
from ..geometric_adapter.geo_inject import resolve_pointmap_ego_tokens


def process_geometry_adapter(
    embeds_list: list[torch.Tensor],
    geometry_adapter: GeometryAdapter,
    image_grid_thw: torch.Tensor,
    mv_camera_ids: torch.Tensor | None,
    mv_timesteps: torch.Tensor | None,
    geo_meta: Any | None,
    input_ids: torch.Tensor | None,
    merge_size: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    geo_out = []
    pts_ego_list = []
    pts_ego_labels_list = []
    
    # 为每个图像提供索引信息，以便适配器可以选择匹配的内参/外参列表
    B = int(input_ids.shape[0]) if input_ids is not None else None
    n_images = len(embeds_list)
    per = (n_images // B) if (B is not None and B > 0 and n_images % B == 0) else None

    # --- Fast path: batch all images into one forward ---
    # This significantly reduces Python overhead and small-kernel launches.
    # try:
    # Ensure all tokens have same (N,D) so we can stack.
    if n_images > 0:
        ref_shape = tuple(embeds_list[0].shape)
        can_stack = all(torch.is_tensor(t) and tuple(t.shape) == ref_shape for t in embeds_list)
    else:
        can_stack = False

    if can_stack and image_grid_thw is not None and torch.is_tensor(image_grid_thw) and image_grid_thw.shape[0] == n_images:
        x = torch.stack(embeds_list, dim=0)  # (M, N, D)
        camera_ids = mv_camera_ids.view(-1) if mv_camera_ids is not None else None  # (M,)
        timesteps = mv_timesteps.view(-1) if mv_timesteps is not None else None  # (M,)

        # Prepare geo_meta for batched adapter:
        # Prefer pre-materialized camera tensors (geo_K/geo_R/geo_t) from collator to avoid per-image parsing.
        geo_meta_for_adapter: Any | None = geo_meta
        if isinstance(geo_meta, dict) and per is not None:
            K = geo_meta.get("geo_K", None)
            R = geo_meta.get("geo_R", None)
            t = geo_meta.get("geo_t", None)
            if torch.is_tensor(K) and torch.is_tensor(R) and torch.is_tensor(t):
                # Expected shapes: (B, per, ...)
                if K.dim() == 4 and R.dim() == 4 and t.dim() == 3 and K.shape[0] == int(B) and K.shape[1] == int(per):
                    Kf = K.reshape(int(n_images), 3, 3).to(device=device)
                    Rf = R.reshape(int(n_images), 3, 3).to(device=device)
                    tf = t.reshape(int(n_images), 3).to(device=device)
                    geo_meta_for_adapter = {
                        # keep optional runtime knobs if present
                        "patch_size": geo_meta.get("patch_size", 16),
                        "depth_output_resolution": geo_meta.get("depth_output_resolution", geo_meta.get("depth_output_resolution", None)),
                        "depth_min": geo_meta.get("depth_min", None),
                        "depth_max": geo_meta.get("depth_max", None),
                        "geo_inject_mode": geo_meta.get("geo_inject_mode", None),
                        # batched camera tensors aligned with x batch dimension
                        "geo_K": Kf,
                        "geo_R": Rf,
                        "geo_t": tf,
                    }
            else:
                # Fallback: per-image meta list (kept for compatibility)
                geo_meta_for_adapter = [_prepare_geo_meta(geo_meta, i, B, per) for i in range(n_images)]
        else:
            # If not a dict, keep as-is (may be None)
            geo_meta_for_adapter = geo_meta

        go: GeometryAdapterOutputs = geometry_adapter(
            x,
            camera_ids=camera_ids,
            timesteps=timesteps,
            geo_meta=geo_meta_for_adapter,
            image_grid_thw=image_grid_thw.view(n_images, 3),
        )

        # Split back to per-image lists (keep original downstream contract).
        geo_tokens = go.image_tokens_geo
        geo_out = [geo_tokens[i] for i in range(int(geo_tokens.shape[0]))]

        if go.pts_ego is not None:
            pts = go.pts_ego
            pts_ego_list = [pts[i] for i in range(int(pts.shape[0]))]

        # Collect GT pts_ego_labels (optional).
        # Fast path: batch resolve from pointmap_labels if we can materialize it into a tensor.
        if isinstance(geo_meta, dict) and geo_meta.get("pointmap_labels", None) is not None:
            pointmap_labels = geo_meta.get("pointmap_labels", None)
            pm = _materialize_pointmap_labels(pointmap_labels, n_images=n_images, batch_size=B, images_per_sample=per)

            # Infer token count
            n_tokens = int(go.pts_ego.shape[1]) if go.pts_ego is not None else None
            if n_tokens is None:
                merge_len = int(merge_size) ** 2
                n_tokens = int((image_grid_thw[0, 0] * image_grid_thw[0, 1] * image_grid_thw[0, 2] // merge_len).item())

            gt_pts_batch = None
            if pm is not None:
                # If pm is per-camera (C,H,W,3), we need camera_ids to gather -> (M,H,W,3).
                if torch.is_tensor(pm) and pm.dim() == 4 and pm.shape[0] != n_images and camera_ids is None:
                    gt_pts_batch = None
                else:
                    gt_meta = {"pointmap_labels": pm}
                    gt_pts_batch = resolve_pointmap_ego_tokens(
                        geo_meta=gt_meta,
                        camera_ids=camera_ids,
                        image_grid_thw=image_grid_thw.view(n_images, 3),
                        n_tokens=int(n_tokens),
                        device=device,
                        dtype=embeds_list[0].dtype,
                    )

            if torch.is_tensor(gt_pts_batch) and gt_pts_batch.dim() == 3 and int(gt_pts_batch.shape[0]) == n_images:
                pts_ego_labels_list = [gt_pts_batch[i] for i in range(int(gt_pts_batch.shape[0]))]
            else:
                # Fallback: per-image resolve (supports nested/meta-heavy formats)
                for i in range(n_images):
                    local_geo_meta = _prepare_geo_meta(geo_meta, i, B, per)
                    gt_pts = _extract_gt_points(
                        geo_meta, local_geo_meta, go, image_grid_thw[i],
                        mv_camera_ids, i, merge_size, device, embeds_list[i].dtype
                    )
                    if gt_pts is not None:
                        pts_ego_labels_list.append(gt_pts.squeeze(0))  # (N, 3)

        return geo_out, pts_ego_list, pts_ego_labels_list


def _prepare_geo_meta(
    geo_meta: Any | None,
    image_index: int,
    batch_size: int | None,
    images_per_sample: int | None,
) -> Any | None:
    if not isinstance(geo_meta, dict):
        return geo_meta
    
    local_geo_meta = dict(geo_meta)
    local_geo_meta["_image_index"] = int(image_index)
    
    if images_per_sample is not None:
        local_geo_meta["_batch_size"] = int(batch_size)
        local_geo_meta["_images_per_sample"] = int(images_per_sample)
        local_geo_meta["_batch_index"] = int(image_index // images_per_sample)
        local_geo_meta["_local_image_index"] = int(image_index % images_per_sample)
    
    return local_geo_meta


def _extract_gt_points(
    geo_meta: Any | None,
    local_geo_meta: Any | None,
    geometry_output: GeometryAdapterOutputs,
    image_grid: torch.Tensor,
    mv_camera_ids: torch.Tensor | None,
    image_index: int,
    merge_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if not isinstance(geo_meta, dict):
        return None
    
    pointmap_labels = geo_meta.get("pointmap_labels", None)
    if pointmap_labels is None:
        return None
    
    gt_geo_meta = dict(local_geo_meta)
    gt_geo_meta.pop("_predicted_pointmap", None)
    
    n_tokens = int(geometry_output.pts_ego.shape[1]) if geometry_output.pts_ego is not None else None
    if n_tokens is None:
        merge_len = int(merge_size) ** 2
        n_tokens = int((image_grid[0] * image_grid[1] * image_grid[2] // merge_len).item())
    
    gt_pts = resolve_pointmap_ego_tokens(
        geo_meta=gt_geo_meta,
        camera_ids=(mv_camera_ids[image_index].view(1) if mv_camera_ids is not None else None),
        image_grid_thw=image_grid.view(1, 3),
        n_tokens=n_tokens,
        device=device,
        dtype=dtype,
    )
    
    return gt_pts


def _materialize_pointmap_labels(
    pointmap_labels: Any,
    *,
    n_images: int,
    batch_size: int | None,
    images_per_sample: int | None,
) -> torch.Tensor | None:
    if torch.is_tensor(pointmap_labels):
        return pointmap_labels
    if not isinstance(pointmap_labels, (list, tuple)):
        return None
    if len(pointmap_labels) == 0:
        return None

    if len(pointmap_labels) == int(n_images) and all(torch.is_tensor(x) for x in pointmap_labels):
        return torch.stack(list(pointmap_labels), dim=0)
