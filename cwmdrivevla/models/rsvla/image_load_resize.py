"""Optional proportional resize for training images right after load (before processor).

Controlled via training YAML on ``model_args``:

- ``image_load_scale`` (float or list of floats, optional): multiply width and height
  by this factor (e.g. ``0.5``). A list is **per-view**: entry ``i`` applies to
  view ``i`` in ``history.view_order``, cycling with ``index % len(scales)`` so
  frame-major / view-minor image layouts (e.g. 7v3t) stay consistent across
  timesteps. Example for front 2v @ 0.25 and side/rear 5v @ 0.125::

      image_load_scale: [0.25, 0.25, 0.125, 0.125, 0.125, 0.125, 0.125]

- ``image_load_max_long_edge`` (int, optional): if the longer side exceeds this, scale down
  so the long edge equals this value.
- ``image_load_resample`` (str, optional): PIL resampling filter for the load-side
  resize. One of ``bilinear`` (default), ``bicubic``, ``lanczos``, ``nearest``.

If both are set, **scale is applied first**, then **max long edge** caps the result.

``image_load_smart_align`` (bool, optional)
--------------------------------------------
When True, the PIL-side resize folds the Qwen processor's ``smart_resize`` step
into this single resize: instead of (1) scaling by ``image_load_scale`` and then
(2) letting the processor re-resize to the nearest factor-of-32 grid, we compute
the *final* processor target size up front and scale the original image straight
to it in ONE resize pass (default: bilinear). The processor's later ``smart_resize`` then sees an
already-aligned image and becomes a no-op (same-size resize), so the pixels only
go through a single geometric interpolation. The alignment params (``factor`` =
``patch_size * merge_size``, ``min_pixels`` = ``size.shortest_edge``,
``max_pixels`` = ``min(size.longest_edge, image_resolution)``) are derived from
the live image processor so the result stays bit-compatible with the processor.

``image_min_pixels`` (int, optional)
------------------------------------
Override the Qwen processor's area floor (``size.shortest_edge``, default
``65536`` = 256x256). ``None`` keeps the processor default. ``0`` disables the
floor so ``smart_resize`` only snaps to the factor-of-32 grid (internally raised
to ``factor**2`` because the Qwen processor treats ``0`` as missing). The live
processor is patched to the same value so its later ``smart_resize`` stays a
same-size no-op and pixels are interpolated only once. Example: thoru side
cameras at ``image_load_scale=0.125`` land at **256x128** instead of being
upsampled to 352x192.
"""

from __future__ import annotations

import math
import sys
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    from PIL import Image
    from PIL.Image import Image as ImageObject
except ImportError:
    Image = None  # type: ignore[misc, assignment]
    ImageObject = Any  # type: ignore[misc, assignment]


ImageInput = Union[str, bytes, Dict[str, Any], "ImageObject"]
# Scalar applies to every image; a sequence is per-view and cycles with
# ``index % len(scales)`` (matches frame-major / view-minor image order).
ImageLoadScale = Union[float, Sequence[float]]

_RESAMPLE_ALIASES = {
    "bicubic": "BICUBIC",
    "bilinear": "BILINEAR",
    "lanczos": "LANCZOS",
    "nearest": "NEAREST",
}


def normalize_image_min_pixels(value: Any) -> Optional[int]:
    """Parse YAML ``image_min_pixels``.

    ``None`` keeps the processor default. ``0`` means "no area floor" (snap to
    the factor grid only). Negative values are rejected.
    """
    if value is None:
        return None
    n = int(value)
    if n < 0:
        raise ValueError(f"image_min_pixels must be >= 0, got {n}")
    return n


def _processor_factor(processor: Any) -> int:
    ip = getattr(processor, "image_processor", None) if processor is not None else None
    src = ip if ip is not None else processor
    patch = int(getattr(src, "patch_size", 16) or 16)
    merge = int(getattr(src, "merge_size", 2) or 2)
    return max(1, patch * merge)


def _set_size_shortest_edge(size: Any, min_pixels: int) -> None:
    if size is None:
        return
    if isinstance(size, dict):
        size["shortest_edge"] = int(min_pixels)
        return
    try:
        size["shortest_edge"] = int(min_pixels)
    except Exception:
        try:
            object.__setattr__(size, "shortest_edge", int(min_pixels))
        except Exception:
            pass


def apply_image_min_pixels_override(processor: Any, min_pixels: int) -> None:
    """Write ``min_pixels`` onto the live processor so its ``smart_resize`` matches PIL smart_align."""
    min_pixels = int(min_pixels)
    seen: List[Any] = []
    if processor is not None:
        seen.append(processor)
    ip = getattr(processor, "image_processor", None) if processor is not None else None
    if ip is not None and ip is not processor:
        seen.append(ip)
    for obj in seen:
        _set_size_shortest_edge(getattr(obj, "size", None), min_pixels)
        if hasattr(obj, "min_pixels"):
            try:
                setattr(obj, "min_pixels", min_pixels)
            except Exception:
                pass


def apply_image_min_pixels_from_model_args(processor: Any, model_args: Any) -> Optional[int]:
    """Apply YAML ``image_min_pixels`` to ``processor``. Returns the effective floor, or None."""
    override = normalize_image_min_pixels(getattr(model_args, "image_min_pixels", None))
    if override is None or processor is None:
        return None
    factor = _processor_factor(processor)
    # Qwen ``_standardize_kwargs`` treats shortest_edge=0 as missing (falsy).
    min_pixels = max(int(override), factor * factor)
    apply_image_min_pixels_override(processor, min_pixels)
    return min_pixels


def normalize_image_load_scale(value: Any) -> Optional[ImageLoadScale]:
    """Parse YAML ``image_load_scale``: scalar float or non-empty per-view list."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("image_load_scale list must be non-empty")
        scales = [float(v) for v in value]
        for s in scales:
            if s <= 0:
                raise ValueError(f"image_load_scale entries must be > 0, got {scales}")
        return scales
    scale = float(value)
    if scale <= 0:
        raise ValueError(f"image_load_scale must be > 0, got {scale}")
    return scale


def scale_for_image_index(
    scale: Optional[ImageLoadScale],
    index: int,
) -> Optional[float]:
    """Resolve the scale used for ``images[index]`` (view-cycled when list)."""
    if scale is None:
        return None
    if isinstance(scale, (list, tuple)):
        return float(scale[index % len(scale)])
    return float(scale)


def resolve_image_load_resample(value: Any = None) -> int:
    """Map YAML ``image_load_resample`` string to ``PIL.Image.Resampling``."""
    if Image is None:
        raise RuntimeError("PIL is required for image load resize.")
    name = str(value or "bilinear").strip().lower()
    attr = _RESAMPLE_ALIASES.get(name)
    if attr is None:
        allowed = ", ".join(sorted(_RESAMPLE_ALIASES))
        raise ValueError(f"image_load_resample must be one of {{{allowed}}}, got {value!r}")
    return getattr(Image.Resampling, attr)


def _open_pil(image: ImageInput) -> ImageObject:
    if Image is None:
        raise RuntimeError("PIL is required for image load resize.")
    if isinstance(image, str):
        return Image.open(image)
    if isinstance(image, bytes):
        return Image.open(BytesIO(image))
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return Image.open(BytesIO(image["bytes"]))
        return Image.open(image["path"])
    if isinstance(image, ImageObject):
        return image
    raise ValueError(f"Unsupported image input type: {type(image)}")


def resize_pil_isotropic(
    image: ImageObject,
    *,
    scale: Optional[float] = None,
    max_long_edge: Optional[int] = None,
    resample: int = Image.Resampling.BILINEAR if Image is not None else 0,
) -> ImageObject:
    """Return a resized RGB PIL image; aspect ratio preserved for max_long_edge."""
    im = image.convert("RGB") if image.mode != "RGB" else image
    w, h = im.size

    if scale is not None:
        if scale <= 0:
            raise ValueError(f"image_load_scale must be > 0, got {scale}")
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))
        if (w, h) != im.size:
            im = im.resize((w, h), resample)

    if max_long_edge is not None:
        if max_long_edge < 1:
            raise ValueError(f"image_load_max_long_edge must be >= 1, got {max_long_edge}")
        m = max(im.size)
        if m > max_long_edge:
            r = max_long_edge / m
            nw = max(1, int(round(im.size[0] * r)))
            nh = max(1, int(round(im.size[1] * r)))
            im = im.resize((nw, nh), resample)

    return im


def resize_image_inputs(
    images: Sequence[ImageInput],
    *,
    scale: Optional[ImageLoadScale] = None,
    max_long_edge: Optional[int] = None,
    resample: int = Image.Resampling.BILINEAR if Image is not None else 0,
) -> List[ImageObject]:
    """Load each element to PIL, apply isotropic resize, return PIL list (paths are not preserved)."""
    if scale is None and max_long_edge is None:
        return list(images)  # type: ignore[return-value]

    out: List[ImageObject] = []
    for i, image in enumerate(images):
        pil = _open_pil(image)
        out.append(
            resize_pil_isotropic(
                pil,
                scale=scale_for_image_index(scale, i),
                max_long_edge=max_long_edge,
                resample=resample,
            )
        )
    return out


def smart_resize_dims(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> Tuple[int, int]:
    """Return ``(h_bar, w_bar)`` exactly like the Qwen ``smart_resize`` helper.

    Both dims become multiples of ``factor`` (nearest via ``round``); the total
    area is then clamped into ``[min_pixels, max_pixels]`` while preserving the
    aspect ratio as closely as possible. Mirrors
    ``transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize``.
    """
    if min(height, width) <= 0:
        raise ValueError(f"smart_resize_dims got non-positive size: {height}x{width}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def resize_pil_smart_aligned(
    image: ImageObject,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
    scale: Optional[float] = None,
    max_long_edge: Optional[int] = None,
    resample: int = Image.Resampling.BILINEAR if Image is not None else 0,
) -> ImageObject:
    """Single-pass resize straight to the processor's ``smart_resize`` target.

    Applies the (optional) ``scale`` and ``max_long_edge`` to derive an
    intermediate size, then snaps to the factor-of-``factor`` grid via
    :func:`smart_resize_dims` and performs ONE resize to that final
    size. The downstream Qwen processor will recompute the same target and
    therefore resize to the identical size (a no-op), so the image is only
    interpolated once.
    """
    im = image.convert("RGB") if image.mode != "RGB" else image
    w, h = im.size

    if scale is not None:
        if scale <= 0:
            raise ValueError(f"image_load_scale must be > 0, got {scale}")
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))

    if max_long_edge is not None:
        if max_long_edge < 1:
            raise ValueError(f"image_load_max_long_edge must be >= 1, got {max_long_edge}")
        m = max(w, h)
        if m > max_long_edge:
            r = max_long_edge / m
            w = max(1, int(round(w * r)))
            h = max(1, int(round(h * r)))

    target_h, target_w = smart_resize_dims(
        h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    if (target_w, target_h) != im.size:
        im = im.resize((target_w, target_h), resample)
    return im


def resize_image_inputs_smart_aligned(
    images: Sequence[ImageInput],
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
    scale: Optional[ImageLoadScale] = None,
    max_long_edge: Optional[int] = None,
    resample: int = Image.Resampling.BILINEAR if Image is not None else 0,
) -> List[ImageObject]:
    """:func:`resize_pil_smart_aligned` applied over a list of image inputs."""
    out: List[ImageObject] = []
    for i, image in enumerate(images):
        pil = _open_pil(image)
        out.append(
            resize_pil_smart_aligned(
                pil,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                scale=scale_for_image_index(scale, i),
                max_long_edge=max_long_edge,
                resample=resample,
            )
        )
    return out


def derive_smart_align_params(processor: Any, model_args: Any) -> Optional[Tuple[int, int, int]]:
    """Extract ``(factor, min_pixels, max_pixels)`` from the live image processor.

    ``factor = patch_size * merge_size``; ``min_pixels`` / ``max_pixels`` come
    from the processor ``size`` dict (``shortest_edge`` / ``longest_edge``).
    ``max_pixels`` is additionally capped by ``image_resolution`` so the LF-side
    area cap (``BasePlugin._preprocess_image``) never re-shrinks the aligned
    image. YAML ``image_min_pixels`` overrides ``shortest_edge`` and is written
    back onto the live processor so its later ``smart_resize`` stays a same-size
    no-op. Returns ``None`` (with a stderr warning) if the processor is missing
    so the caller can fall back to the legacy two-step path.
    """
    ip = getattr(processor, "image_processor", None) if processor is not None else None
    if ip is None:
        print(
            "[image_load_resize] image_load_smart_align=true but no image_processor "
            "available; falling back to legacy scale-then-processor resize.",
            file=sys.stderr,
        )
        return None

    factor = _processor_factor(processor)

    size = getattr(ip, "size", None) or {}
    try:
        min_pixels = int(size["shortest_edge"])
        max_pixels = int(size["longest_edge"])
    except (KeyError, TypeError, ValueError):
        min_pixels = int(getattr(ip, "min_pixels", 56 * 56) or 56 * 56)
        max_pixels = int(getattr(ip, "max_pixels", 28 * 28 * 1280) or 28 * 28 * 1280)

    override = apply_image_min_pixels_from_model_args(processor, model_args)
    if override is not None:
        min_pixels = int(override)

    img_res = getattr(model_args, "image_resolution", None)
    if img_res:
        max_pixels = min(max_pixels, int(img_res))

    if min_pixels > max_pixels:
        min_pixels = max_pixels
        if override is not None:
            apply_image_min_pixels_override(processor, min_pixels)
    return factor, min_pixels, max_pixels
