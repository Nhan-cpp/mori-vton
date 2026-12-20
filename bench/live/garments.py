"""Deterministic garment pool for LiveBench (synthetic flat-lays + the two repo samples).

Áo tổng hợp được vẽ bằng PIL theo tham số (loại, tay áo, màu, họa tiết, nền) nên tái tạo được
y hệt trên mọi máy; hai ảnh mẫu trong `data/mau` (Apache-2.0) được dùng nguyên bản.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]

_COLORS = {
    "charcoal": (28, 32, 42),
    "black": (12, 12, 14),
    "white": (246, 246, 244),
    "navy": (30, 45, 95),
    "red": (190, 35, 40),
    "mustard": (215, 165, 40),
    "green": (40, 120, 70),
    "pink": (235, 160, 185),
    "gray": (140, 142, 148),
    "sky": (120, 175, 225),
}


@dataclass(frozen=True)
class GarmentSpec:
    garment_id: str
    category: str  # tops | one-pieces | bottoms
    sleeve: str  # none | short | long (tops/one-pieces); none for bottoms
    color: str
    pattern: str  # plain | stripes | logo | print
    background: str  # white | gray | alpha | cream


def _pool() -> list[GarmentSpec]:
    specs: list[GarmentSpec] = []
    combos = [
        ("tops", "short", "charcoal", "logo", "white"),
        ("tops", "short", "white", "plain", "gray"),
        ("tops", "short", "red", "stripes", "white"),
        ("tops", "short", "navy", "print", "cream"),
        ("tops", "short", "mustard", "plain", "alpha"),
        ("tops", "short", "black", "logo", "white"),
        ("tops", "long", "green", "plain", "white"),
        ("tops", "long", "gray", "stripes", "white"),
        ("tops", "long", "navy", "logo", "gray"),
        ("tops", "long", "white", "print", "cream"),
        ("tops", "none", "pink", "plain", "white"),
        ("tops", "none", "sky", "stripes", "alpha"),
        ("tops", "none", "black", "plain", "gray"),
        ("one-pieces", "short", "red", "plain", "white"),
        ("one-pieces", "none", "navy", "print", "white"),
        ("one-pieces", "long", "green", "stripes", "cream"),
        ("bottoms", "none", "navy", "plain", "white"),
        ("bottoms", "none", "charcoal", "stripes", "white"),
        ("bottoms", "none", "mustard", "plain", "alpha"),
    ]
    for i, (cat, sl, col, pat, bg) in enumerate(combos):
        specs.append(GarmentSpec(f"syn{i:02d}_{cat}_{sl}_{col}_{pat}", cat, sl, col, pat, bg))
    # `data/mau/garment.webp` là ảnh người mặc áo (garment_photo_type="model"), không phải flat-lay,
    # nên không đưa vào pool của Live Try-On.
    specs.append(GarmentSpec("mau_flatlay_tee", "tops", "short", "real", "real", "real"))
    return specs


GARMENT_POOL: tuple[GarmentSpec, ...] = tuple(_pool())
GARMENTS_BY_ID = {g.garment_id: g for g in GARMENT_POOL}


def garments_for(category: str, sleeve: str | None = None) -> list[GarmentSpec]:
    return [g for g in GARMENT_POOL if g.category == category and (sleeve is None or g.sleeve == sleeve)]


def _bg_rgba(kind: str) -> tuple[int, int, int, int]:
    return {"white": (250, 250, 250, 255), "gray": (214, 216, 220, 255), "cream": (240, 232, 214, 255), "alpha": (0, 0, 0, 0)}[kind]


def _pattern(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], spec: GarmentSpec, base: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    if spec.pattern == "stripes":
        alt = tuple(min(255, int(c * 0.55 + 110)) for c in base)
        for y in range(y0, y1, 22):
            draw.rectangle([x0, y, x1, min(y1, y + 9)], fill=alt)
    elif spec.pattern == "logo":
        cx = (x0 + x1) // 2
        logo = (252, 252, 252) if sum(base) < 450 else (20, 20, 24)
        draw.rectangle([cx - 45, y0 + 100, cx + 45, y0 + 135], fill=logo)
    elif spec.pattern == "print":
        dots = (250, 210, 60) if sum(base) < 450 else (40, 60, 150)
        for i, y in enumerate(range(y0 + 30, y1 - 10, 40)):
            for x in range(x0 + 20 + (i % 2) * 20, x1 - 10, 40):
                draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=dots)


def _draw_top(spec: GarmentSpec) -> Image.Image:
    dress = spec.category == "one-pieces"
    h = 640 if dress else 480
    img = Image.new("RGBA", (400, h), _bg_rgba(spec.background))
    d = ImageDraw.Draw(img)
    base = _COLORS[spec.color]
    fill = (*base, 255)
    body_bottom = 600 if dress else 420
    if dress:
        d.polygon([(110, 60), (290, 60), (300, 300), (345, body_bottom), (55, body_bottom), (100, 300)], fill=fill)
    else:
        d.rectangle([100, 60, 300, body_bottom], fill=fill)
    if spec.sleeve == "short":
        d.polygon([(100, 65), (30, 140), (65, 210), (105, 170)], fill=fill)
        d.polygon([(300, 65), (370, 140), (335, 210), (295, 170)], fill=fill)
    elif spec.sleeve == "long":
        d.polygon([(100, 65), (20, 150), (8, 410), (48, 415), (78, 230), (105, 175)], fill=fill)
        d.polygon([(300, 65), (380, 150), (392, 410), (352, 415), (322, 230), (295, 175)], fill=fill)
    _pattern(d, (104, 100, 296, body_bottom - 4), spec, base)
    if spec.sleeve == "none":
        # khoét nách SAU khi vẽ họa tiết để họa tiết không lấp lại lỗ nách
        d.polygon([(100, 60), (128, 60), (112, 150), (100, 160)], fill=_bg_rgba(spec.background))
        d.polygon([(300, 60), (272, 60), (288, 150), (300, 160)], fill=_bg_rgba(spec.background))
    d.ellipse([160, 42, 240, 96], fill=_bg_rgba(spec.background))
    return img if spec.background == "alpha" else img.convert("RGB")


def _draw_bottoms(spec: GarmentSpec) -> Image.Image:
    img = Image.new("RGBA", (340, 520), _bg_rgba(spec.background))
    d = ImageDraw.Draw(img)
    base = _COLORS[spec.color]
    fill = (*base, 255)
    d.polygon([(70, 30), (270, 30), (290, 500), (185, 500), (170, 190), (155, 500), (50, 500)], fill=fill)
    _pattern(d, (72, 34, 268, 496), spec, base)
    return img if spec.background == "alpha" else img.convert("RGB")


GARMENT_MANIFEST = Path(__file__).resolve().parent / "cases" / "garments.manifest.json"


def garment_digest(garment_id: str) -> str:
    """SHA-256 of the garment's mode, size and raw pixels (deterministic input check)."""
    im = load_garment(garment_id)
    h = hashlib.sha256(f"{im.mode}:{im.size[0]}x{im.size[1]}:".encode())
    h.update(im.tobytes())
    return h.hexdigest()


def write_garment_manifest() -> dict[str, str]:
    data = {g.garment_id: garment_digest(g.garment_id) for g in GARMENT_POOL}
    GARMENT_MANIFEST.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return data


def verify_garments() -> list[str]:
    if not GARMENT_MANIFEST.is_file():
        return [f"missing {GARMENT_MANIFEST}"]
    stored = json.loads(GARMENT_MANIFEST.read_text(encoding="utf-8"))
    problems = [f"{gid}: pixel hash differs" for gid in GARMENTS_BY_ID if stored.get(gid) != garment_digest(gid)]
    if set(stored) != set(GARMENTS_BY_ID):
        problems.append("garment manifest ids differ from GARMENT_POOL")
    return problems


@lru_cache(maxsize=64)
def load_garment(garment_id: str) -> Image.Image:
    spec = GARMENTS_BY_ID[garment_id]
    if garment_id == "mau_flatlay_tee":
        with Image.open(REPO_ROOT / "data" / "mau" / "01_mori_flatlay_tee.png") as im:
            im.load()
            return im.copy()
    if spec.category == "bottoms":
        return _draw_bottoms(spec)
    return _draw_top(spec)
