"""Expose the single package-owned MMDetection3D source deterministically."""

from __future__ import annotations

from importlib import invalidate_caches
from pathlib import Path
import sys
from threading import RLock
from typing import Any


class VendorActivationError(RuntimeError):
    """Raised when a conflicting MMDetection3D package is already loaded."""


_LOCK = RLock()


def vendor_root() -> Path:
    root = Path(__file__).resolve().parent
    if not (root / "mmdet3d" / "__init__.py").is_file():
        raise VendorActivationError(f"Bundled MMDetection3D source is incomplete: {root}")
    return root


def _is_within(value: str | Path, root: Path) -> bool:
    try:
        Path(value).resolve().relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def _module_is_within(module: Any, root: Path) -> bool:
    origin = getattr(module, "__file__", None)
    if origin:
        return _is_within(origin, root)
    return any(_is_within(path, root) for path in getattr(module, "__path__", ()))


def activate_mmdetection3d() -> Path:
    """Put the one bundled source first on ``sys.path`` and reject conflicts."""

    root = vendor_root()
    with _LOCK:
        existing = sys.modules.get("mmdet3d")
        if existing is not None and not _module_is_within(existing, root):
            origin = getattr(existing, "__file__", None) or "an unknown location"
            raise VendorActivationError(
                "Cannot activate bundled MMDetection3D because mmdet3d is already "
                f"loaded from outside {root}: {origin}"
            )
        value = str(root)
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
        invalidate_caches()
    return root


__all__ = ["VendorActivationError", "activate_mmdetection3d", "vendor_root"]
