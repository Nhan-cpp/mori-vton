"""LiveBench-4100 case families, deterministic generation, hash-based splits and plans.

Giống NestBench-4100: mỗi ca sinh từ (họ, chỉ số, seed kế hoạch 42) nên tái tạo được y hệt; mỗi ca
có mã băm SHA-256 của tham số; tách dev/val/holdout theo băm; kế hoạch `mini` chọn đều mỗi họ.

    python -m bench.live.cases --write      # ghi manifest băm bench/live/cases/livebench4100.manifest.jsonl
    python -m bench.live.cases --verify     # sinh lại toàn bộ ca và đối chiếu manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .garments import garments_for

PLAN_SEED = 42
CASES_DIR = Path(__file__).resolve().parent / "cases"
MANIFEST_FILE = CASES_DIR / "livebench4100.manifest.jsonl"

D2R = math.pi / 180.0

FAMILIES: dict[str, tuple[int, int, str]] = {
    # name: (số ca, số khung, mô tả)
    "dung_yen": (300, 36, "Đứng yên chính diện, nhiễu nhẹ (tập bảo vệ)"),
    "tho_nhe": (150, 45, "Đung đưa/thở nhẹ, tay chuyển động nhỏ"),
    "xoay_than": (350, 60, "Xoay thân trái-phải (yaw 20-70 độ)"),
    "nghieng_than": (250, 48, "Nghiêng vai/ngả người (roll 8-30 độ, pitch)"),
    "can_canh": (350, 60, "Ngồi sát webcam, hông ngoài khung; một nửa tiến lại gần giữa ca"),
    "xa_cam": (250, 45, "Đứng xa, người nhỏ, thấy toàn thân, đi ngang"),
    "tay_truoc_nguc": (350, 60, "Tay đặt/khoanh trước ngực, cầm điện thoại (che khuất)"),
    "gio_tay": (300, 60, "Giơ tay cao, dang tay chữ T, vẫy tay"),
    "di_nhanh": (300, 60, "Di chuyển nhanh, nhảy vị trí, bước tới/lui"),
    "nhieu_manh": (400, 48, "Detector nhiễu mạnh: rung, điểm văng, tráo trái/phải, rớt khung"),
    "mat_khung": (300, 75, "Mất phát hiện theo cụm, người ra khỏi khung rồi quay lại"),
    "anh_sang": (200, 36, "Ánh sáng tối/chói/màu, nhấp nháy"),
    "ao_da_dang": (300, 40, "Đủ loại áo: ba kiểu tay, đầm, quần, họa tiết, áo đen/trắng"),
    "phan_giai": (150, 30, "Độ phân giải 320x240 đến 1920x1080, khung dọc"),
    "anh_that": (150, 30, "Ảnh người thật (data/mau/model.webp) + rung/zoom camera, MediaPipe thật"),
}

SKIN_TONES = [(150, 175, 215), (120, 150, 195), (95, 125, 170), (70, 95, 135), (55, 75, 110), (175, 195, 230)]
HAIR = [(30, 30, 35), (40, 55, 80), (20, 20, 22), (60, 90, 140), (150, 160, 170)]


def _seed_for(family: str, index: int, plan_seed: int = PLAN_SEED) -> int:
    h = hashlib.sha256(f"livebench:{plan_seed}:{family}:{index}".encode()).hexdigest()
    return int(h[:8], 16)


def case_hash(case: dict[str, Any]) -> str:
    payload = json.dumps({"seed": case["seed"], "params": case["params"]}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def split_of(h: str) -> str:
    v = int(h[:8], 16) % 100
    if v < 15:
        return "dev"
    if v < 30:
        return "val"
    return "holdout"


# ----------------------------------------------------------------------------- samplers


def _u(rng: np.random.Generator, a: float, b: float) -> float:
    return float(rng.uniform(a, b))


def _choice(rng: np.random.Generator, items: list[Any], p: list[float] | None = None) -> Any:
    idx = int(rng.choice(len(items), p=p))
    return items[idx]


def _body(rng: np.random.Generator) -> dict[str, Any]:
    shirt = tuple(int(c) for c in rng.integers(20, 236, size=3))
    return {
        "shoulder_m": _u(rng, 0.30, 0.40),
        "torso_ratio": _u(rng, 1.18, 1.58),
        "hip_ratio": _u(rng, 0.62, 0.90),
        "waist_ratio": _u(rng, 0.82, 1.18),
        "chest_depth": _u(rng, 0.19, 0.30),
        "upper_arm": _u(rng, 0.80, 0.94),
        "forearm": _u(rng, 0.70, 0.84),
        "hand": _u(rng, 0.22, 0.30),
        "arm_radius": _u(rng, 0.10, 0.15),
        "neck_len": _u(rng, 0.30, 0.44),
        "head_w": _u(rng, 0.16, 0.21),
        "head_h": _u(rng, 0.22, 0.28),
        "thigh": _u(rng, 1.10, 1.34),
        "shin": _u(rng, 1.05, 1.30),
        "leg_radius": _u(rng, 0.14, 0.20),
        "skin_bgr": list(_choice(rng, SKIN_TONES)),
        "hair_bgr": list(_choice(rng, HAIR)),
        "shirt_bgr": list(shirt),
        "shirt_pattern": _choice(rng, ["plain", "stripes", "logo"], [0.6, 0.2, 0.2]),
        "own_sleeve": _choice(rng, ["short", "long", "none"], [0.55, 0.30, 0.15]),
        "pants_bgr": [int(c) for c in rng.integers(20, 160, size=3)],
    }


def _background(rng: np.random.Generator) -> dict[str, Any]:
    dark = rng.uniform() < 0.25
    lo, hi = (25, 110) if dark else (120, 245)
    return {
        "c0": [int(c) for c in rng.integers(lo, hi, size=3)],
        "c1": [int(c) for c in rng.integers(lo, hi, size=3)],
        "rects": int(rng.integers(1, 7)),
    }


def _light(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "gain": _u(rng, 0.85, 1.15),
        "tint": [_u(rng, 0.95, 1.05), _u(rng, 0.97, 1.03), _u(rng, 0.95, 1.05)],
    }


def _detector(rng: np.random.Generator, **over: Any) -> dict[str, Any]:
    d = {
        "sigma": _u(rng, 0.006, 0.016),
        "rho": _u(rng, 0.60, 0.90),
        "slow_frac": _u(rng, 0.40, 0.75),
        "z_mult": _u(rng, 3.0, 6.0),
        "world_sigma_m": _u(rng, 0.010, 0.025),
        "drop_p": _u(rng, 0.0, 0.01),
        "vis_base": _u(rng, 0.88, 0.97),
        "hip_compress_p": 0.5,
    }
    d.update(over)
    return d


def _sin(rng: np.random.Generator, amp: float, f_lo: float, f_hi: float) -> list[float]:
    return [amp, _u(rng, f_lo, f_hi), _u(rng, 0.0, 2.0 * math.pi)]


def _relaxed_arms(rng: np.random.Generator, sway: float = 0.0) -> dict[str, Any]:
    m: dict[str, Any] = {}
    for pre in ("l", "r"):
        m[f"{pre}_abd"] = {"base": _u(rng, 0.08, 0.32), "sin": [_sin(rng, sway * 0.10, 0.2, 0.8)] if sway else []}
        m[f"{pre}_flex"] = {"base": _u(rng, -0.10, 0.25), "sin": [_sin(rng, sway * 0.10, 0.2, 0.8)] if sway else []}
        m[f"{pre}_elbow"] = {"base": _u(rng, 0.05, 0.55), "sin": [_sin(rng, sway * 0.15, 0.2, 0.8)] if sway else []}
        m[f"{pre}_twist"] = {"base": _u(rng, 0.2, 1.2)}
        m[f"{pre}_leg"] = 0.0
    return m


def _placement(rng: np.random.Generator, width: int, height: int, *, s_frac: tuple[float, float], sh_y: tuple[float, float], torso_ratio: float) -> tuple[float, float, float]:
    """Return (cx, cy, scale_px) from a shoulder-width fraction of the frame width and shoulder-line height."""
    base = min(width, height * 4.0 / 3.0)
    s = _u(rng, *s_frac) * base
    shy = _u(rng, *sh_y) * height
    cy = (shy + 0.5 * torso_ratio * s) / height
    cx = _u(rng, 0.42, 0.58)
    return cx, cy, s


def _pick_garment(rng: np.random.Generator, category: str | None = None, sleeve: str | None = None) -> tuple[str, str, str]:
    if category is None:
        category = _choice(rng, ["tops", "one-pieces"], [0.88, 0.12])
    if category == "tops" and sleeve is None:
        sleeve = _choice(rng, ["short", "long", "none"], [0.55, 0.25, 0.20])
    if category == "tops" and sleeve == "short" and rng.uniform() < 0.30:
        return "mau_flatlay_tee", "tops", "short"
    pool = garments_for(category, sleeve if category != "bottoms" else None)
    if not pool:
        pool = garments_for(category)
    g = pool[int(rng.integers(0, len(pool)))]
    return g.garment_id, g.category, g.sleeve


def _base_case(rng: np.random.Generator, family: str, *, frames: int, width: int = 640, height: int = 480,
               category: str | None = None, sleeve: str | None = None,
               s_frac: tuple[float, float] = (0.24, 0.33), sh_y: tuple[float, float] = (0.26, 0.38),
               arm_sway: float = 0.0) -> dict[str, Any]:
    body = _body(rng)
    garment_id, cat, sl = _pick_garment(rng, category, sleeve)
    cx, cy, s = _placement(rng, width, height, s_frac=s_frac, sh_y=sh_y, torso_ratio=body["torso_ratio"])
    motion: dict[str, Any] = {
        "cx": {"base": cx}, "cy": {"base": cy}, "scale": {"base": s},
        "yaw": {"base": _u(rng, -6, 6) * D2R}, "roll": {"base": _u(rng, -4, 4) * D2R}, "pitch": {"base": _u(rng, -4, 4) * D2R},
    }
    motion.update(_relaxed_arms(rng, arm_sway))
    return {
        "width": width,
        "height": height,
        "fps": 30.0,
        "frames": frames,
        "body": body,
        "motion": motion,
        "light": _light(rng),
        "background": _background(rng),
        "camera_noise": _u(rng, 1.0, 4.0),
        "persp": _u(rng, 8.0, 18.0),
        "detector": _detector(rng),
        "garment_id": garment_id,
        "category": cat,
        "garment_sleeve": sl,
    }


# ----------------------------------------------------------------------------- families


def _fam_dung_yen(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "dung_yen", frames=frames, category="tops")
    p["motion"]["cx"]["sin"] = [_sin(rng, _u(rng, 0.0, 0.002), 0.1, 0.4)]
    return p


def _fam_tho_nhe(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "tho_nhe", frames=frames, arm_sway=1.0)
    m = p["motion"]
    m["cx"]["sin"] = [_sin(rng, _u(rng, 0.002, 0.012), 0.15, 0.6)]
    m["cy"]["sin"] = [_sin(rng, _u(rng, 0.002, 0.010), 0.2, 0.5)]
    m["scale"]["sin"] = [_sin(rng, m["scale"]["base"] * _u(rng, 0.0, 0.015), 0.2, 0.5)]
    m["roll"]["sin"] = [_sin(rng, _u(rng, 0, 3) * D2R, 0.2, 0.6)]
    return p


def _fam_xoay_than(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "xoay_than", frames=frames)
    amp = _u(rng, 20, 70) * D2R
    p["motion"]["yaw"] = {"base": _u(rng, -5, 5) * D2R, "sin": [_sin(rng, amp, 0.25, 0.7)]}
    p["motion"]["cx"]["sin"] = [_sin(rng, _u(rng, 0.0, 0.01), 0.2, 0.5)]
    return p


def _fam_nghieng_than(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "nghieng_than", frames=frames)
    p["motion"]["roll"] = {"base": _u(rng, -5, 5) * D2R, "sin": [_sin(rng, _u(rng, 8, 30) * D2R, 0.2, 0.6)]}
    p["motion"]["pitch"] = {"base": _u(rng, -5, 5) * D2R, "sin": [_sin(rng, _u(rng, 0, 12) * D2R, 0.2, 0.6)]}
    p["motion"]["yaw"]["sin"] = [_sin(rng, _u(rng, 0, 12) * D2R, 0.2, 0.6)]
    return p


def _fam_can_canh(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    width, height = _choice(rng, [(640, 480), (1280, 720)], [0.7, 0.3])
    p = _base_case(rng, "can_canh", frames=frames, width=width, height=height, category="tops",
                   s_frac=(0.36, 0.55), sh_y=(0.55, 0.78), arm_sway=0.6)
    m = p["motion"]
    if rng.uniform() < 0.5:
        # bắt đầu ở cỡ trung (thấy hông) rồi tiến sát webcam
        tr = p["body"]["torso_ratio"]
        s_end = m["scale"]["base"]
        s_start = s_end * _u(rng, 0.45, 0.62)
        shy_end = (m["cy"]["base"] * height) - 0.5 * tr * s_end
        shy_start = _u(rng, 0.22, 0.32) * height
        cy_start = (shy_start + 0.5 * tr * s_start) / height
        t0 = _u(rng, 0.5, 0.9)
        t1 = t0 + _u(rng, 0.4, 0.8)
        m["scale"] = {"keys": [[0.0, s_start], [t0, s_start], [t1, s_end]]}
        m["cy"] = {"keys": [[0.0, cy_start], [t0, cy_start], [t1, (shy_end + 0.5 * tr * s_end) / height]]}
    m["cx"]["sin"] = [_sin(rng, _u(rng, 0.0, 0.02), 0.2, 0.6)]
    m["yaw"]["sin"] = [_sin(rng, _u(rng, 0, 20) * D2R, 0.2, 0.5)]
    return p


def _fam_xa_cam(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    cat = _choice(rng, ["tops", "one-pieces", "bottoms"], [0.5, 0.2, 0.3])
    p = _base_case(rng, "xa_cam", frames=frames, category=cat, s_frac=(0.08, 0.15), sh_y=(0.16, 0.30), arm_sway=0.8)
    m = p["motion"]
    start = _u(rng, 0.30, 0.70)
    m["cx"] = {"keys": [[0.0, start], [frames / 30.0, start + _u(rng, -0.2, 0.2)]]}
    step = _u(rng, 0.8, 1.6)
    m["l_leg"] = {"sin": [[_u(rng, 0.1, 0.35), step, 0.0]]}
    m["r_leg"] = {"sin": [[m["l_leg"]["sin"][0][0], step, math.pi]]}
    return p


def _arm_program(rng: np.random.Generator, pre: str, kind: str, t0: float, t1: float, t2: float, t3: float) -> dict[str, Any]:
    targets = {
        "hand_chest": (-0.15, 0.55, 1.95, 0.35),
        "cross": (-0.30, 0.80, 2.10, 0.25),
        "belly": (-0.20, 0.45, 1.70, 0.45),
        "phone": (0.05, 0.95, 1.65, 1.35),
        "shoulder_touch": (-0.25, 0.90, 2.45, 0.40),
    }
    abd, flex, elbow, twist = targets[kind]
    jit = lambda v: v + _u(rng, -0.12, 0.12)  # noqa: E731
    out = {}
    for key, tgt in (("abd", jit(abd)), ("flex", jit(flex)), ("elbow", jit(elbow)), ("twist", jit(twist))):
        rest = {"abd": _u(rng, 0.1, 0.3), "flex": _u(rng, -0.05, 0.2), "elbow": _u(rng, 0.1, 0.5), "twist": _u(rng, 0.3, 1.0)}[key]
        out[f"{pre}_{key}"] = {"keys": [[0.0, rest], [t0, rest], [t1, tgt], [t2, tgt], [t3, rest]]}
    return out


def _fam_tay_truoc_nguc(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "tay_truoc_nguc", frames=frames, arm_sway=0.0)
    dur = frames / 30.0
    kinds = ["hand_chest", "cross", "belly", "phone", "shoulder_touch"]
    mode = _choice(rng, ["one", "both"], [0.55, 0.45])
    t0 = _u(rng, 0.1, 0.4)
    t1 = t0 + _u(rng, 0.3, 0.6)
    t2 = t1 + _u(rng, 0.4, 0.8)
    t3 = min(dur, t2 + _u(rng, 0.3, 0.6))
    sides = ["l", "r"] if mode == "both" else [_choice(rng, ["l", "r"])]
    for pre in sides:
        p["motion"].update(_arm_program(rng, pre, _choice(rng, kinds), t0, t1, t2, t3))
    p["motion"]["yaw"]["sin"] = [_sin(rng, _u(rng, 0, 12) * D2R, 0.2, 0.5)]
    return p


def _fam_gio_tay(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "gio_tay", frames=frames, s_frac=(0.20, 0.30), sh_y=(0.34, 0.46))
    m = p["motion"]
    dur = frames / 30.0
    mode = _choice(rng, ["raise", "tpose", "wave", "head"])
    for pre in (["l", "r"] if rng.uniform() < 0.6 else [_choice(rng, ["l", "r"])]):
        if mode == "raise":
            m[f"{pre}_abd"] = {"keys": [[0, 0.2], [0.4, 0.2], [1.1, _u(rng, 2.3, 2.9)], [dur, _u(rng, 2.3, 2.9)]]}
            m[f"{pre}_elbow"] = {"base": _u(rng, 0.0, 0.4)}
        elif mode == "tpose":
            m[f"{pre}_abd"] = {"keys": [[0, 0.2], [0.3, 0.2], [0.9, _u(rng, 1.4, 1.7)], [dur, _u(rng, 1.4, 1.7)]]}
            m[f"{pre}_elbow"] = {"base": _u(rng, 0.0, 0.3)}
        elif mode == "wave":
            m[f"{pre}_abd"] = {"base": _u(rng, 1.9, 2.5)}
            m[f"{pre}_elbow"] = {"base": 0.9, "sin": [_sin(rng, _u(rng, 0.3, 0.7), 1.2, 2.5)]}
            m[f"{pre}_twist"] = {"base": 0.8}
        else:
            m[f"{pre}_abd"] = {"base": _u(rng, 2.2, 2.6)}
            m[f"{pre}_elbow"] = {"base": _u(rng, 2.2, 2.6)}
            m[f"{pre}_twist"] = {"base": 0.2}
    return p


def _fam_di_nhanh(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "di_nhanh", frames=frames, arm_sway=1.0)
    m = p["motion"]
    dur = frames / 30.0
    mode = _choice(rng, ["sweep", "jump", "approach", "bounce"])
    if mode == "sweep":
        a, b = _u(rng, 0.30, 0.45), _u(rng, 0.55, 0.70)
        if rng.uniform() < 0.5:
            a, b = b, a
        t0 = _u(rng, 0.2, 0.6)
        m["cx"] = {"keys": [[0, a], [t0, a], [t0 + _u(rng, 0.25, 0.6), b], [dur, b]]}
    elif mode == "jump":
        base = m["cx"]["base"]
        ts = sorted(_u(rng, 0.2, dur - 0.2) for _ in range(2))
        m["cx"] = {"step": True, "keys": [[0, base], [ts[0], base + _u(rng, -0.12, 0.12)], [ts[1], base + _u(rng, -0.12, 0.12)]]}
    elif mode == "approach":
        s0 = m["scale"]["base"]
        t0 = _u(rng, 0.2, 0.6)
        k = _u(rng, 1.2, 1.45) if rng.uniform() < 0.6 else _u(rng, 0.65, 0.85)
        m["scale"] = {"keys": [[0, s0], [t0, s0], [t0 + _u(rng, 0.3, 0.7), s0 * k], [dur, s0 * k]]}
    else:
        m["cy"]["sin"] = [_sin(rng, _u(rng, 0.03, 0.07), 1.5, 2.5)]
        m["cx"]["sin"] = [_sin(rng, _u(rng, 0.02, 0.06), 0.8, 1.5)]
    return p


def _fam_nhieu_manh(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "nhieu_manh", frames=frames, arm_sway=1.0)
    p["motion"]["cx"]["sin"] = [_sin(rng, _u(rng, 0.0, 0.04), 0.2, 0.8)]
    p["motion"]["yaw"]["sin"] = [_sin(rng, _u(rng, 0, 25) * D2R, 0.2, 0.6)]
    p["detector"].update(
        sigma=_u(rng, 0.018, 0.050),
        outlier_p=_u(rng, 0.004, 0.030),
        outlier_mag=_u(rng, 0.2, 0.6),
        swap_p=_choice(rng, [0.0, _u(rng, 0.005, 0.03)], [0.4, 0.6]),
        drop_p=_u(rng, 0.0, 0.05),
        world_sigma_m=_u(rng, 0.02, 0.05),
    )
    return p


def _fam_mat_khung(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "mat_khung", frames=frames, arm_sway=0.8)
    dur = frames / 30.0
    p["detector"].update(burst_p=_u(rng, 0.02, 0.08), drop_p=_u(rng, 0.02, 0.12), burst_len=[2, 12])
    if rng.uniform() < 0.4:
        base = p["motion"]["cx"]["base"]
        out = _choice(rng, [-0.45, 1.45])
        t0 = _u(rng, 0.3, 0.8)
        t1 = t0 + _u(rng, 0.25, 0.5)
        t2 = t1 + _u(rng, 0.2, 0.6)
        t3 = min(dur - 0.1, t2 + _u(rng, 0.25, 0.5))
        p["motion"]["cx"] = {"keys": [[0, base], [t0, base], [t1, out], [t2, out], [t3, base + _u(rng, -0.08, 0.08)]]}
    return p


def _fam_anh_sang(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    p = _base_case(rng, "anh_sang", frames=frames, arm_sway=0.5)
    mode = _choice(rng, ["dark", "bright", "warm", "cold", "flicker"])
    if mode == "dark":
        p["light"] = {"gain": _u(rng, 0.35, 0.62), "tint": [1.0, 1.0, 1.0]}
    elif mode == "bright":
        p["light"] = {"gain": _u(rng, 1.30, 1.70), "tint": [1.0, 1.0, 1.0]}
    elif mode == "warm":
        p["light"] = {"gain": _u(rng, 0.8, 1.1), "tint": [_u(rng, 0.70, 0.85), 1.0, _u(rng, 1.10, 1.25)]}
    elif mode == "cold":
        p["light"] = {"gain": _u(rng, 0.8, 1.1), "tint": [_u(rng, 1.10, 1.25), 1.0, _u(rng, 0.75, 0.90)]}
    else:
        p["light"] = {"gain": {"base": _u(rng, 0.8, 1.1), "sin": [_sin(rng, _u(rng, 0.08, 0.25), 1.0, 3.0)]}, "tint": [1.0, 1.0, 1.0]}
    p["body"]["shirt_bgr"] = list(_choice(rng, [(245, 245, 245), (15, 15, 18), (30, 30, 200), (200, 40, 40), (40, 200, 60)]))
    return p


def _fam_ao_da_dang(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    cat = _choice(rng, ["tops", "one-pieces", "bottoms"], [0.6, 0.2, 0.2])
    if cat == "tops":
        p = _base_case(rng, "ao_da_dang", frames=frames, category="tops", sleeve=_choice(rng, ["short", "long", "none"]), arm_sway=0.8)
    else:
        p = _base_case(rng, "ao_da_dang", frames=frames, category=cat, s_frac=(0.12, 0.18), sh_y=(0.14, 0.24), arm_sway=0.8)
    p["motion"]["yaw"]["sin"] = [_sin(rng, _u(rng, 0, 20) * D2R, 0.2, 0.5)]
    return p


def _fam_phan_giai(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    width, height = _choice(rng, [(320, 240), (640, 360), (1280, 720), (1920, 1080), (720, 1280)], [0.15, 0.2, 0.3, 0.2, 0.15])
    p = _base_case(rng, "phan_giai", frames=frames, width=width, height=height, arm_sway=0.8)
    p["motion"]["cx"]["sin"] = [_sin(rng, _u(rng, 0.0, 0.02), 0.2, 0.6)]
    return p


def _fam_anh_that(rng: np.random.Generator, frames: int) -> dict[str, Any]:
    width, height = _choice(rng, [(640, 480), (1280, 720)], [0.7, 0.3])
    return {
        "kind": "real_photo",
        "photo": "data/mau/model.webp",
        "width": width,
        "height": height,
        "fps": 30.0,
        "frames": frames,
        "photo_height_frac": _u(rng, 0.9, 1.6),
        "photo_cx": _u(rng, 0.40, 0.60),
        "photo_top": _u(rng, -0.25, 0.08),
        "shake_px": _u(rng, 0.0, 6.0),
        "shake_hz": _u(rng, 0.5, 3.0),
        "zoom_amp": _u(rng, 0.0, 0.06),
        "rot_deg": _u(rng, 0.0, 6.0),
        "brightness": _u(rng, 0.7, 1.2),
        "blur": _choice(rng, [0, 0, 3, 5]),
        "camera_noise": _u(rng, 0.0, 4.0),
        "garment_id": "mau_flatlay_tee" if rng.uniform() < 0.5 else _pick_garment(rng, "tops")[0],
        "category": "tops",
        "garment_sleeve": "short",
    }


GENERATORS: dict[str, Callable[[np.random.Generator, int], dict[str, Any]]] = {
    "dung_yen": _fam_dung_yen,
    "tho_nhe": _fam_tho_nhe,
    "xoay_than": _fam_xoay_than,
    "nghieng_than": _fam_nghieng_than,
    "can_canh": _fam_can_canh,
    "xa_cam": _fam_xa_cam,
    "tay_truoc_nguc": _fam_tay_truoc_nguc,
    "gio_tay": _fam_gio_tay,
    "di_nhanh": _fam_di_nhanh,
    "nhieu_manh": _fam_nhieu_manh,
    "mat_khung": _fam_mat_khung,
    "anh_sang": _fam_anh_sang,
    "ao_da_dang": _fam_ao_da_dang,
    "phan_giai": _fam_phan_giai,
    "anh_that": _fam_anh_that,
}


def make_case(family: str, index: int, plan_seed: int = PLAN_SEED) -> dict[str, Any]:
    n, frames, _ = FAMILIES[family]
    seed = _seed_for(family, index, plan_seed)
    rng = np.random.default_rng(seed)
    params = GENERATORS[family](rng, frames)
    if family == "anh_that" and params.get("garment_id") != "mau_flatlay_tee":
        gid = params["garment_id"]
        from .garments import GARMENTS_BY_ID

        params["garment_sleeve"] = GARMENTS_BY_ID[gid].sleeve
    case = {"id": f"{family}_{index:04d}", "family": family, "seed": seed, "params": params}
    h = case_hash(case)
    case["hash"] = h
    case["split"] = split_of(h)
    return json.loads(json.dumps(case))  # chuẩn hóa kiểu (tuple -> list, numpy -> python)


def generate_all(plan_seed: int = PLAN_SEED) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for fam, (n, _frames, _desc) in FAMILIES.items():
        for i in range(n):
            cases.append(make_case(fam, i, plan_seed))
    return cases


def _manifest_row(c: dict[str, Any]) -> dict[str, Any]:
    return {"id": c["id"], "family": c["family"], "split": c["split"], "hash": c["hash"], "frames": c["params"]["frames"]}


def load_manifest(path: Path = MANIFEST_FILE) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_cases(path: Path = MANIFEST_FILE, *, verify: bool = True) -> list[dict[str, Any]]:
    """Regenerate every case deterministically and check it against the committed hash manifest."""
    cases = generate_all()
    if verify:
        manifest = load_manifest(path)
        if [_manifest_row(c) for c in cases] != manifest:
            raise RuntimeError(f"generated cases do not match {path}; run `python -m bench.live.cases --verify`")
    return cases


def make_plan(cases: list[dict[str, Any]], plan: str, per_family: int = 8) -> list[dict[str, Any]]:
    if plan == "full":
        return list(cases)
    if plan in ("dev", "val", "holdout"):
        return [c for c in cases if c["split"] == plan]
    if plan in ("mini", "smoke"):
        k = per_family if plan == "mini" else 2
        out: list[dict[str, Any]] = []
        for fam in FAMILIES:
            fam_dev = sorted((c for c in cases if c["family"] == fam and c["split"] == "dev"), key=lambda c: c["hash"])
            out.extend(fam_dev[:k])
        return out
    if plan.startswith(("family:", "families:")):
        fams = set(plan.split(":", 1)[1].split(","))
        unknown = fams - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}")
        return [c for c in cases if c["family"] in fams]
    if plan.startswith("ids:"):
        ids = set(plan.split(":", 1)[1].split(","))
        return [c for c in cases if c["id"] in ids]
    raise ValueError(f"unknown plan {plan!r}")


def write_cases(path: Path = MANIFEST_FILE, full_dump: Path | None = None) -> list[dict[str, Any]]:
    cases = generate_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for c in cases:
            fh.write(json.dumps(_manifest_row(c), sort_keys=True, separators=(",", ":")) + "\n")
    if full_dump is not None:
        full_dump.parent.mkdir(parents=True, exist_ok=True)
        with full_dump.open("w", encoding="utf-8", newline="\n") as fh:
            for c in cases:
                fh.write(json.dumps(c, sort_keys=True, separators=(",", ":")) + "\n")
    return cases


def verify_cases(path: Path = MANIFEST_FILE) -> list[str]:
    problems: list[str] = []
    cases = generate_all()
    seen: set[str] = set()
    for c in cases:
        if c["id"] in seen:
            problems.append(f"duplicate id {c['id']}")
        seen.add(c["id"])
        if case_hash(c) != c["hash"] or split_of(c["hash"]) != c["split"]:
            problems.append(f"{c['id']}: hash/split mismatch")
    expected = sum(n for n, _f, _d in FAMILIES.values())
    if len(cases) != expected:
        problems.append(f"expected {expected} cases, found {len(cases)}")
    from .garments import verify_garments

    problems.extend(verify_garments())
    if not path.is_file():
        problems.append(f"missing manifest {path}")
        return problems
    manifest = load_manifest(path)
    if len(manifest) != len(cases):
        problems.append(f"manifest has {len(manifest)} rows, generator {len(cases)}")
    for c, m in zip(cases, manifest):
        if _manifest_row(c) != m:
            problems.append(f"{c['id']}: differs from manifest (generator changed?)")
            break
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--full-dump", type=Path, default=None, help="cũng ghi toàn bộ tham số ra tệp JSONL (không commit)")
    args = ap.parse_args(argv)
    if args.write:
        from .garments import write_garment_manifest

        write_garment_manifest()
        cases = write_cases(full_dump=args.full_dump)
        counts: dict[str, dict[str, int]] = {}
        for c in cases:
            counts.setdefault(c["family"], {"dev": 0, "val": 0, "holdout": 0})[c["split"]] += 1
        total_frames = sum(c["params"]["frames"] for c in cases)
        for fam, cnt in counts.items():
            print(f"{fam:16s} {sum(cnt.values()):5d}  dev {cnt['dev']:4d}  val {cnt['val']:4d}  holdout {cnt['holdout']:4d}")
        print(f"total {len(cases)} cases, {total_frames} frames -> {MANIFEST_FILE}")
    if args.verify or not args.write:
        problems = verify_cases()
        for p in problems:
            print("ERROR", p, file=sys.stderr)
        print("cases verified" if not problems else f"{len(problems)} problems")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
