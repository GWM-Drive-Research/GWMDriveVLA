from __future__ import annotations

import logging
import os
from typing import Any

import torch

from ..scene_encoder import FlexSceneEncoder
from ..connector import IdentityConnector
from .prope_token_geometry import (
    build_prope_token_geometry_for_sample,
    prepend_scene_token_geometry,
)


def _get_vision_shape_logger() -> logging.Logger:
    lg = logging.getLogger("vision_shape")
    if not lg.handlers and os.environ.get("VISION_SHAPE_LOG"):
        path = os.environ["VISION_SHAPE_LOG"]
        fh = logging.FileHandler(path, mode="a")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
        lg.addHandler(fh)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    return lg


logger = _get_vision_shape_logger()
_LOGGED_SCENE_ENCODER = False


def process_scene_encoder(
    tokens_geo_list: list[torch.Tensor],
    scene_encoder: FlexSceneEncoder,
    connector: Any,
    input_ids: torch.Tensor,
    scene_tokens_per_sample: int,
    return_prefix: bool,
    *,
    prope_inputs: dict[str, torch.Tensor] | None = None,
    image_grid_thw: torch.Tensor | None = None,
    patch_size: int | None = None,
    merge_size: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor]]:
    """Run the FlexSceneEncoder for each sample.

    When ``prope_inputs`` is provided (and the encoder was built with
    ``use_prope=True``), per-image (K, R, t, src_wh) tensors are turned
    into per-token (P, px, py) and passed into the encoder so its
    self-attention can apply PRoPE.  ``prope_inputs`` must contain
    ``prope_K`` (B, M, 3, 3), ``prope_R`` (B, M, 3, 3), ``prope_t``
    (B, M, 3), ``prope_src_wh`` (B, M, 2).
    """
    if scene_tokens_per_sample <= 0:
        return None, None, tokens_geo_list
    
    if input_ids is None:
        raise ValueError("scene encoder injection requires input_ids to map images to samples.")
    
    B = int(input_ids.shape[0])
    n_images = len(tokens_geo_list)
    
    _validate_scene_encoder_inputs(B, n_images)
    
    per = n_images // B
    base_dtype = tokens_geo_list[0].dtype if n_images > 0 else torch.float32

    use_prope = bool(getattr(scene_encoder, "use_prope", False))
    if use_prope:
        if prope_inputs is None:
            raise ValueError(
                "Scene encoder has use_prope=True but no prope_inputs were "
                "supplied. Ensure PRoPECollator is enabled in the collator chain."
            )
        for key in ("prope_K", "prope_R", "prope_t", "prope_src_wh"):
            if key not in prope_inputs:
                raise ValueError(f"prope_inputs missing required key '{key}'")
        if image_grid_thw is None or patch_size is None or merge_size is None:
            raise ValueError(
                "use_prope requires image_grid_thw + patch_size + merge_size to "
                "compute per-token patch pixel coords."
            )

    scene_batch = []
    out_list: list[torch.Tensor] = []
    
    global _LOGGED_SCENE_ENCODER
    do_log = not _LOGGED_SCENE_ENCODER
    if do_log:
        _LOGGED_SCENE_ENCODER = True

    K_all = prope_inputs["prope_K"] if use_prope else None
    R_all = prope_inputs["prope_R"] if use_prope else None
    t_all = prope_inputs["prope_t"] if use_prope else None
    wh_all = prope_inputs["prope_src_wh"] if use_prope else None
    grid_all = image_grid_thw.view(n_images, 3) if use_prope else None

    for b in range(B):
        s0, s1 = b * per, (b + 1) * per
        toks = [tokens_geo_list[i] for i in range(s0, s1)]
        cat = torch.cat(toks, dim=0).unsqueeze(0)  # (1, sum_tokens, D)

        if do_log and b == 0:
            parts = [
                "[VisionShape] === Scene Encoder detail (batch=0) ===",
                f"  B={B}, images_per_sample={per}",
            ]
            for j, tok in enumerate(toks):
                parts.append(f"  input_view[{j}]: {tuple(tok.shape)}")
            parts.append(f"  concatenated input: {tuple(cat.shape)}")
            logger.info("\n".join(parts))

        if use_prope:
            device = cat.device
            dtype = cat.dtype
            K_b = K_all[b]
            R_b = R_all[b]
            t_b = t_all[b]
            wh_b = wh_all[b]
            grid_b = grid_all[s0:s1]
            P_img, px_img, py_img = build_prope_token_geometry_for_sample(
                K_b, R_b, t_b, wh_b, grid_b,
                patch_size=int(patch_size), merge_size=int(merge_size),
                device=device, dtype=dtype,
            )
            P_full, px_full, py_full = prepend_scene_token_geometry(
                P_img, px_img, py_img,
                num_scene_tokens=int(scene_encoder.num_scene_tokens),
            )
            P_full = P_full.unsqueeze(0)
            px_full = px_full.unsqueeze(0)
            py_full = py_full.unsqueeze(0)
            if do_log and b == 0:
                logger.info(
                    f"[VisionShape] PRoPE per-token geometry (batch=0): "
                    f"P={tuple(P_full.shape)}, px={tuple(px_full.shape)}, "
                    f"py={tuple(py_full.shape)}"
                )
            s_tok, _v_tok = scene_encoder(
                cat,
                prope_P=P_full,
                prope_px=px_full,
                prope_py=py_full,
            )
        else:
            s_tok, _v_tok = scene_encoder(cat)  # (1, K, D)

        if do_log and b == 0:
            logger.info(
                f"[VisionShape] Scene Encoder output (batch=0): "
                f"scene_tokens={tuple(s_tok.shape)}, "
                f"image_tokens={tuple(_v_tok.shape)}"
            )

        scene_batch.append(s_tok)
        out_list.append(s_tok.squeeze(0).to(dtype=base_dtype))  # (K, D)
    
    scene_tokens = torch.cat(scene_batch, dim=0) if scene_batch else None  # (B, K, D)
    
    llm_prefix = None
    if return_prefix and scene_tokens is not None:
        llm_prefix = connector(scene_tokens)
    
    return scene_tokens, llm_prefix, out_list


def _validate_scene_encoder_inputs(batch_size: int, n_images: int) -> None:
    if batch_size <= 0:
        raise ValueError("scene_only requires non-empty batch.")
    
    if n_images % batch_size != 0:
        raise ValueError(
            f"scene_only requires n_images divisible by batch_size; "
            f"got n_images={n_images}, B={batch_size}. "
            "If your batch has variable #images per sample, please provide a placeholder-based mapping "
            "or implement explicit boundaries."
        )
    
    per = n_images // batch_size
    if per <= 0:
        raise ValueError("scene_only requires at least one image per sample.")
