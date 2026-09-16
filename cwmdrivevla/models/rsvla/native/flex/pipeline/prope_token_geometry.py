"""Build per-token PRoPE inputs (projection matrix + patch pixel coords).

Given the per-sample collator output:

    prope_K     : (B, M, 3, 3)  -- intrinsics in ORIGINAL image resolution
    prope_R     : (B, M, 3, 3)  -- camera rotation (extrinsics)
    prope_t     : (B, M, 3)     -- camera position
    prope_src_wh: (B, M, 2)     -- ORIGINAL image (W, H) the K was calibrated for

and the per-image runtime tensors:

    image_grid_thw : (M_total, 3) per Qwen3-VL processor output, where
                     M_total = B * M  (frame-major, view-minor flatten)
    merge_size     : Qwen3-VL spatial-merge size

this helper produces, for a single sample (i.e. one batch row):

    P_image  : (N_img, 4, 4) per-image full projection matrix in pixel coords
                (after rescaling K from src_wh to the processor's W_pixels =
                 grid_w * patch_size, H_pixels = grid_h * patch_size).
                P = K_pix @ [R | t; 0 0 0 1]
    px_per_token, py_per_token: 1-D tensors of length sum_i N_tok_i with the
        pixel coordinates of every patch token in row-major order.
    P_per_token: (sum_i N_tok_i, 4, 4) replicating each image's P across its
        tokens (so per-token PRoPE just gathers).

Scene tokens (the K learnable summary tokens at the head of the SceneEncoder
input) get identity P and (0, 0) coords appended elsewhere; this module only
builds the image-token portion.

Rescaling K through the camera_scale025 -> processor pipeline
-------------------------------------------------------------
For each camera the pipeline is::

    yaml-calibrated  ──┐                              ┌── processor input
    K_yaml @ (W_orig, │   on-disk camera_scale025    │  (some new resize/pad
    H_orig)           ▼   (W_orig/4, H_orig/4) jpg    ▼  to processor area cap)
    point_camera ──> pixel_orig ────────────────────────────> pixel_proc
                                                                   │
                                                                   ▼
                                                                grid_thw
                                                                  │
                                                                  ▼
                                                       (W_pix, H_pix) =
                                                       (grid_w * patch_size,
                                                        grid_h * patch_size)

We need ``K_proc`` such that ``pixel_proc = K_proc @ point_camera``.  Since
the chained linear scaling has overall ratio ``W_pix / W_orig`` (the
intermediate ``×0.25`` is automatically absorbed)::

    K_proc = diag(W_pix / W_orig, H_pix / H_orig, 1) @ K_yaml

i.e. the rescale factor is computed *directly* from yaml ImageSize to the
processor output pixel grid -- we never multiply by 4 explicitly.  This
keeps the code robust to any downstream change in ``image_load_scale`` /
``image_load_max_long_edge`` / ``image_resolution`` because we read W_pix
from ``image_grid_thw`` at runtime, and W_orig from the yaml calibration.
"""

from __future__ import annotations

import torch


def _make_image_P(
    K: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
) -> torch.Tensor:
    """Build per-image 4x4 projection matrix P = K_pix @ [R | t; 0 0 0 1]."""
    N = K.shape[0]
    device = K.device
    dtype = K.dtype
    # K_h: (N, 4, 4) with K on the upper-left 3x3 and identity elsewhere.
    K_h = torch.zeros(N, 4, 4, device=device, dtype=dtype)
    K_h[:, :3, :3] = K
    K_h[:, 3, 3] = 1.0

    # E_h: (N, 4, 4) with R on the upper-left 3x3 and t in the right column.
    E_h = torch.zeros(N, 4, 4, device=device, dtype=dtype)
    E_h[:, :3, :3] = R
    E_h[:, :3, 3] = t
    E_h[:, 3, 3] = 1.0

    return torch.matmul(K_h, E_h)


def build_prope_token_geometry_for_sample(
    K_sample: torch.Tensor,
    R_sample: torch.Tensor,
    t_sample: torch.Tensor,
    src_wh_sample: torch.Tensor,
    image_grid_thw_sample: torch.Tensor,
    *,
    patch_size: int,
    merge_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-token (P, px, py) tensors for one sample.

    Args:
        K_sample:    (M, 3, 3) intrinsics in original resolution.
        R_sample:    (M, 3, 3) world-to-camera rotation.
        t_sample:    (M, 3)    camera position in world.
        src_wh_sample: (M, 2)  original image (W, H) the K refers to.
        image_grid_thw_sample: (M, 3) with rows (T, H_patches, W_patches)
            from Qwen3-VL.  Each image contributes ``H_patches/merge_size *
            W_patches/merge_size`` tokens after spatial merging.
        patch_size, merge_size: Qwen3-VL vision params.

    Returns:
        P_per_token: (sum_tokens, 4, 4)
        px_per_token: (sum_tokens,)
        py_per_token: (sum_tokens,)
    """
    M = int(K_sample.shape[0])
    if M == 0:
        empty = torch.empty(0, 4, 4, device=device, dtype=dtype)
        empty1 = torch.empty(0, device=device, dtype=dtype)
        return empty, empty1, empty1

    K_sample = K_sample.to(device=device, dtype=dtype)
    R_sample = R_sample.to(device=device, dtype=dtype)
    t_sample = t_sample.to(device=device, dtype=dtype)
    src_wh_sample = src_wh_sample.to(device=device, dtype=dtype)
    grid = image_grid_thw_sample.to(device=device)

    # processor-output pixel dims per image: (M,)
    H_pix = (grid[:, 1].to(dtype) * float(patch_size))
    W_pix = (grid[:, 2].to(dtype) * float(patch_size))

    # Rescale K from its yaml-calibrated resolution (src_wh = ORIGINAL image
    # size) directly to the processor output grid (W_pix, H_pix).  This single
    # ratio absorbs any intermediate resize on the data path -- including the
    # ``camera_scale025`` 0.25x downscale of on-disk frames -- because the
    # mapping  point_camera --K_yaml--> pixel_orig --(linear)--> pixel_proc
    # is linear in pixel scale and the only ratio that matters is
    # ``processor_output / yaml_original``.
    sx = W_pix / src_wh_sample[:, 0].clamp(min=1.0)
    sy = H_pix / src_wh_sample[:, 1].clamp(min=1.0)
    K_scaled = K_sample.clone()
    K_scaled[:, 0, :] = K_scaled[:, 0, :] * sx.unsqueeze(-1)
    K_scaled[:, 1, :] = K_scaled[:, 1, :] * sy.unsqueeze(-1)

    P_image = _make_image_P(K_scaled, R_sample, t_sample)  # (M, 4, 4)

    # Per-image token coordinates.
    # After spatial merge, the effective grid is (H_patches/merge_size,
    # W_patches/merge_size); each merged token covers a (merge_size *
    # patch_size) x (merge_size * patch_size) pixel block.
    px_chunks: list[torch.Tensor] = []
    py_chunks: list[torch.Tensor] = []
    P_chunks: list[torch.Tensor] = []
    grid_cpu = grid.to(torch.int64).cpu()
    pix_per_merged = int(patch_size) * int(merge_size)
    for i in range(M):
        _, h_p, w_p = grid_cpu[i].tolist()
        h_m = max(1, h_p // int(merge_size))
        w_m = max(1, w_p // int(merge_size))

        ys = (torch.arange(h_m, device=device, dtype=dtype) + 0.5) * float(pix_per_merged)
        xs = (torch.arange(w_m, device=device, dtype=dtype) + 0.5) * float(pix_per_merged)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        py_flat = gy.reshape(-1)
        px_flat = gx.reshape(-1)
        px_chunks.append(px_flat)
        py_chunks.append(py_flat)

        n_tok = h_m * w_m
        P_chunks.append(P_image[i].unsqueeze(0).expand(n_tok, 4, 4))

    px_per_token = torch.cat(px_chunks, dim=0)
    py_per_token = torch.cat(py_chunks, dim=0)
    P_per_token = torch.cat(P_chunks, dim=0)
    return P_per_token, px_per_token, py_per_token


def prepend_scene_token_geometry(
    P_image_tokens: torch.Tensor,
    px_image_tokens: torch.Tensor,
    py_image_tokens: torch.Tensor,
    *,
    num_scene_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepend identity P and zero (px, py) for the K scene tokens.

    The SceneEncoder concatenates [scene_tokens | image_tokens] before its
    self-attention, so PRoPE geometry tensors must be lengthened to match.
    """
    if num_scene_tokens <= 0:
        return P_image_tokens, px_image_tokens, py_image_tokens
    device = P_image_tokens.device
    dtype = P_image_tokens.dtype
    eye = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).expand(num_scene_tokens, 4, 4)
    zeros = torch.zeros(num_scene_tokens, device=device, dtype=dtype)
    P_full = torch.cat([eye, P_image_tokens], dim=0)
    px_full = torch.cat([zeros, px_image_tokens], dim=0)
    py_full = torch.cat([zeros, py_image_tokens], dim=0)
    return P_full, px_full, py_full


__all__ = [
    "build_prope_token_geometry_for_sample",
    "prepend_scene_token_geometry",
]
