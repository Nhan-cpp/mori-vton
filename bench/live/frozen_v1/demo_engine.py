"""Shim for the frozen V1 package: the two pure helpers V1 imports from `demo_engine`.

Both bodies are copied verbatim from `src/mori_vton/demo_engine.py` at commit 479b5cf. The
real module imports torch; V1 only needs these helpers, so the shim keeps benchmark workers light.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .image_io import MODEL_HEIGHT, MODEL_WIDTH


def is_frozen_app() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return directory next to .exe when frozen, or repo root when running from source."""
    if is_frozen_app():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def compute_portrait_crop_box(
    width: int,
    height: int,
    target_ratio: float = MODEL_WIDTH / MODEL_HEIGHT,
) -> tuple[int, int, int, int]:
    """Compute centered 2:3 portrait crop rectangle (x0, y0, x1, y1) inside a camera frame."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước khung hình không hợp lệ: {width}x{height}")
    current_ratio = width / float(height)
    if current_ratio > target_ratio + 1e-4:
        crop_w = max(2, int(round(height * target_ratio)))
        crop_w = min(crop_w, width)
        x0 = (width - crop_w) // 2
        return (x0, 0, x0 + crop_w, height)
    return (0, 0, width, height)
