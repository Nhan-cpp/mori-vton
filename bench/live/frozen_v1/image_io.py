"""Shared image I/O, EXIF/alpha normalization, geometry transforms, and atomic writes.

Guarantees identical image decoding and spatial preprocessing across
check_person.py, run_tryon.py, eval_metrics.py, offline pose caching,
and LoRA training.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MODEL_WIDTH = 576
MODEL_HEIGHT = 864
PRE_RESIZE_MAX_DIM = max(MODEL_WIDTH, MODEL_HEIGHT)


def has_alpha_channel(image: Image.Image) -> bool:
    """Return True if the PIL image carries transparency/alpha information."""
    if "A" in image.getbands():
        return True
    if image.mode == "P" and "transparency" in image.info:
        return True
    return False


def normalize_pil_to_rgb(
    image: Image.Image,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Apply EXIF transpose and composite transparency onto a solid RGB background."""
    transposed = ImageOps.exif_transpose(image)
    if has_alpha_channel(transposed):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*bg_color, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    rgb = transposed.convert("RGB")
    # Ensure decoupled copy so callers can safely close the source Image context.
    return rgb.copy() if rgb is image else rgb


def load_rgb_image(
    path: str | Path,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Open an image file, apply EXIF orientation, composite alpha onto white, and return RGB."""
    with Image.open(path) as image:
        image.load()
        return normalize_pil_to_rgb(image, bg_color=bg_color)


def pre_resize_pil(
    image: Image.Image,
    max_dim: int = PRE_RESIZE_MAX_DIM,
) -> Image.Image:
    """Match upstream FASHN AspectPreserveResize((max_dim, max_dim), 'fit', allow_upsampling=False)."""
    width, height = image.size
    scale = min(max_dim / width, max_dim / height)
    if scale >= 1.0:
        return image
    new_width = max(1, int(scale * width))
    new_height = max(1, int(scale * height))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def calculate_padding(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int, int, int]:
    """Symmetric padding matching upstream PadToShape._calculate_needed_padding."""
    total_w = max(target_width - width, 0)
    total_h = max(target_height - height, 0)
    pad_left = total_w // 2
    pad_top = total_h // 2
    pad_right = total_w - pad_left
    pad_bottom = total_h - pad_top
    return pad_left, pad_top, pad_right, pad_bottom


def resize_pad_pil(
    image: Image.Image,
    target_size: tuple[int, int] = (MODEL_WIDTH, MODEL_HEIGHT),
    fill: int | tuple[int, int, int] = 0,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Aspect-preserving resize to fit target_size (width, height), then symmetric pad."""
    target_w, target_h = target_size
    width, height = image.size
    scale = min(target_w / width, target_h / height)
    if scale != 1.0:
        new_w = max(1, int(scale * width))
        new_h = max(1, int(scale * height))
        resized = image.resize((new_w, new_h), resample)
    else:
        new_w, new_h = width, height
        resized = image
    padding = calculate_padding(new_w, new_h, target_w, target_h)
    pad_fill: int | tuple[int, int, int]
    if image.mode == "RGB" and isinstance(fill, int):
        pad_fill = (fill, fill, fill)
    else:
        pad_fill = fill
    padded = ImageOps.expand(resized, border=padding, fill=pad_fill)
    return padded, padding


def resize_pad_np(
    img: np.ndarray,
    target_size: tuple[int, int] = (MODEL_WIDTH, MODEL_HEIGHT),
    fill_value: int | tuple[int, int, int] = 0,
    interpolation: int | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """OpenCV ResizePad matching upstream FASHN ResizePad((w, h), backend='opencv')."""
    import cv2

    target_w, target_h = target_size
    height, width = img.shape[:2]
    scale = min(target_w / width, target_h / height)
    if scale != 1.0:
        new_w = max(1, int(scale * width))
        new_h = max(1, int(scale * height))
        interp = interpolation if interpolation is not None else (
            cv2.INTER_LANCZOS4 if scale > 1.0 else cv2.INTER_AREA
        )
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    else:
        new_w, new_h = width, height
        resized = img

    pad_left, pad_top, pad_right, pad_bottom = calculate_padding(new_w, new_h, target_w, target_h)
    border_val = (fill_value,) * 3 if isinstance(fill_value, int) else fill_value
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=border_val,
    )
    return padded, (pad_left, pad_top, pad_right, pad_bottom)


def unpad_pil(image: Image.Image, padding: tuple[int, int, int, int]) -> Image.Image:
    """Remove symmetric padding using (pad_left, pad_top, pad_right, pad_bottom)."""
    pad_left, pad_top, pad_right, pad_bottom = padding
    return image.crop((pad_left, pad_top, image.width - pad_right, image.height - pad_bottom))


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text via a sibling temporary file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, payload: Any, *, allow_nan: bool = True) -> Path:
    """Atomically serialize JSON with UTF-8 encoding and trailing newline."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=allow_nan) + "\n"
    return atomic_write_text(path, text, encoding="utf-8")
