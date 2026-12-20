"""Synthetic 2.5D person scenes with exact ground truth for LiveBench.

Mỗi khung hình vẽ một người tổng hợp (thân elip, tay/chân dạng ống, cổ, đầu) bằng thuật toán
painter theo độ sâu camera, kèm ground truth chính xác:

- khớp 2D/3D theo quy ước BlazePose (`left_*` là bên trái giải phẫu, nằm bên PHẢI ảnh khi người
  quay mặt vào camera), độ sâu `z_cam` (+ hướng về camera, đơn vị pixel);
- world landmarks (mét, gốc giữa hông, z theo quy ước MediaPipe: âm = gần camera);
- mặt nạ: toàn thân, thân lộ ra (áo cũ phải được che), mặt/đầu (cấm che), phần tay phải nhìn thấy
  theo loại tay áo ảo, vùng cần phủ (`cover`) và vùng cho phép (`allowed`) của từng loại trang phục.

Detector được mô phỏng riêng ở `detector_sim.py`, nên ảnh chỉ cần đủ để đo ánh sáng và ghép ảnh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# Phiên bản định nghĩa ground truth: đổi khi mặt nạ/mốc thay đổi; mọi phép so cặp phải cùng phiên bản.
# v2: tay "beside" chồng viền thân là vùng không chấm; vùng phủ của quần không gồm pixel tay nhìn thấy;
#     vùng phủ gồm phần tay mà tay áo ảo phải che (theo kiểu tay áo của sản phẩm).
# v3: vùng bàn tay phải lộ bắt đầu phẳng ở cổ tay (không lấn phần cẳng tay mà tay áo dài được phép che).
GT_VERSION = 3

# ----------------------------------------------------------------------------- motion programs


def eval_signal(spec: dict[str, Any] | float | int | None, t: float) -> float:
    """Evaluate `base + sum(amp*sin(2*pi*f*t + phase)) + keys(t)`; keys are linear (or step) in t."""
    if spec is None:
        return 0.0
    if isinstance(spec, (int, float)):
        return float(spec)
    value = float(spec.get("base", 0.0))
    for amp, freq, phase in spec.get("sin", ()):
        value += float(amp) * math.sin(2.0 * math.pi * float(freq) * t + float(phase))
    keys = spec.get("keys")
    if keys:
        ts = [float(k[0]) for k in keys]
        vs = [float(k[1]) for k in keys]
        if spec.get("step"):
            idx = 0
            for i, tk in enumerate(ts):
                if t >= tk:
                    idx = i
            value += vs[idx]
        else:
            value += float(np.interp(t, ts, vs))
    return value


# ----------------------------------------------------------------------------- body model

JOINT_NAMES = (
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

POSE_KEYS = (
    "cx", "cy", "scale", "yaw", "roll", "pitch",
    "l_abd", "l_flex", "l_elbow", "l_twist",
    "r_abd", "r_flex", "r_elbow", "r_twist",
    "l_leg", "r_leg", "present",
)


@dataclass
class BodyShape:
    shoulder_m: float = 0.36
    torso_ratio: float = 1.40  # vai -> hông / chiều rộng vai
    hip_ratio: float = 0.75  # khoảng cách khớp hông / chiều rộng vai
    waist_ratio: float = 0.95
    chest_depth: float = 0.24  # nửa bề dày thân / chiều rộng vai
    upper_arm: float = 0.86
    forearm: float = 0.76
    hand: float = 0.26
    arm_radius: float = 0.12
    neck_len: float = 0.36
    head_w: float = 0.19
    head_h: float = 0.25
    thigh: float = 1.22
    shin: float = 1.16
    leg_radius: float = 0.17
    skin_bgr: tuple[int, int, int] = (150, 175, 215)
    hair_bgr: tuple[int, int, int] = (30, 30, 35)
    shirt_bgr: tuple[int, int, int] = (40, 120, 200)
    shirt_pattern: str = "plain"  # plain | stripes | logo
    own_sleeve: str = "short"  # none | short | long (áo người dùng đang mặc)
    pants_bgr: tuple[int, int, int] = (60, 50, 40)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "BodyShape":
        out = BodyShape()
        for k, v in d.items():
            if hasattr(out, k):
                setattr(out, k, tuple(int(c) for c in v) if isinstance(v, (list, tuple)) else v)
        return out


def rot_matrix(yaw: float, roll: float, pitch: float) -> np.ndarray:
    """Body-local -> camera rotation. yaw > 0 brings the image-right shoulder toward the camera."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float64)
    return rz @ ry @ rx


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def arm_dirs(side: float, abd: float, flex: float, elbow: float, twist: float) -> tuple[np.ndarray, np.ndarray]:
    """Upper-arm / forearm unit directions in body-local coords (x image-right, y down, z front).

    side=+1 is the image-right arm. abd lifts the arm sideways, flex lifts it toward the camera,
    elbow bends the forearm; twist=0 bends it toward the body midline, twist=pi/2 toward the camera.
    """
    d_up = _unit(
        np.array(
            [side * math.sin(abd), math.cos(abd) * math.cos(flex), math.cos(abd) * math.sin(flex)],
            dtype=np.float64,
        )
    )
    bend = np.array([-side * math.cos(twist), 0.0, math.sin(twist)], dtype=np.float64)
    bend = bend - float(np.dot(bend, d_up)) * d_up
    if float(np.linalg.norm(bend)) < 1e-6:
        bend = np.array([0.0, 0.0, 1.0]) - d_up[2] * d_up
    bend = _unit(bend)
    d_fore = _unit(math.cos(elbow) * d_up + math.sin(elbow) * bend)
    return d_up, d_fore


@dataclass
class GTFrame:
    t: float
    frame_bgr: np.ndarray
    present: bool
    scale_px: float  # chiều rộng vai 3D (px): đơn vị chuẩn hóa của mọi chỉ số
    joints: dict[str, tuple[float, float, float]]  # (x_img, y_img, z_cam px)
    world: dict[str, tuple[float, float, float]]
    in_frame: dict[str, bool]
    occluded: dict[str, bool]
    yaw: float
    roll: float
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # uint8 {0,1}
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)


class SyntheticScene:
    """Deterministic renderer for one LiveBench case (`case["params"]`)."""

    def __init__(self, case: dict[str, Any]) -> None:
        p = case["params"]
        self.case = case
        self.width = int(p["width"])
        self.height = int(p["height"])
        self.fps = float(p.get("fps", 30.0))
        self.frames = int(p["frames"])
        self.body = BodyShape.from_dict(p.get("body", {}))
        self.motion: dict[str, Any] = p["motion"]
        self.light: dict[str, Any] = p.get("light", {})
        self.category: str = p.get("category", "tops")
        self.garment_sleeve: str = p.get("garment_sleeve", "short")
        self.persp: float = float(p.get("persp", 12.0))
        rng = np.random.default_rng((int(case["seed"]) * 7919 + 17) & 0xFFFFFFFF)
        self._background = self._make_background(p.get("background", {}), rng)
        sigma = float(p.get("camera_noise", 2.0))
        self._noise_pos: list[np.ndarray] = []
        self._noise_neg: list[np.ndarray] = []
        if sigma > 0:
            for _ in range(3):
                n = rng.standard_normal((self.height, self.width, 3), dtype=np.float32) * sigma
                self._noise_pos.append(np.clip(n, 0, 255).astype(np.uint8))
                self._noise_neg.append(np.clip(-n, 0, 255).astype(np.uint8))
        self._stripe_phase = float(rng.uniform(0.0, 1.0))
        self._levels = self._torso_levels()

    # ------------------------------------------------------------------ background
    def _make_background(self, spec: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        h, w = self.height, self.width
        c0 = np.array(spec.get("c0", (200, 205, 210)), dtype=np.float32)
        c1 = np.array(spec.get("c1", (150, 160, 170)), dtype=np.float32)
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        g = 0.65 * yy + 0.35 * xx
        bg = (c0[None, None, :] * (1.0 - g) + c1[None, None, :] * g).astype(np.float32)  # (h, w, 3), ghi được
        for _ in range(int(spec.get("rects", 4))):
            x0 = int(rng.uniform(0, w * 0.9))
            y0 = int(rng.uniform(0, h * 0.9))
            x1 = int(min(w, x0 + rng.uniform(0.05, 0.35) * w))
            y1 = int(min(h, y0 + rng.uniform(0.05, 0.45) * h))
            col = rng.uniform(40, 235, size=3).astype(np.float32)
            bg[y0:y1, x0:x1] = 0.55 * bg[y0:y1, x0:x1] + 0.45 * col
        return np.clip(bg, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ geometry
    def pose_params(self, t: float) -> dict[str, float]:
        out = {k: eval_signal(self.motion.get(k), t) for k in POSE_KEYS}
        if "present" not in self.motion:
            out["present"] = 1.0
        return out

    def _torso_levels(self) -> tuple[np.ndarray, np.ndarray]:
        b = self.body
        tr = b.torso_ratio
        hip_half = 0.5 * b.hip_ratio + 0.17
        waist_half = max(0.36, 0.5 * 0.86 * b.waist_ratio)
        ys = np.array([-0.30, -0.02, 0.10, 0.30, 0.55 * tr, 0.80 * tr, tr, tr + 0.10, tr + 0.40, tr + 2.6])
        ws = np.array([0.58, 0.58, 0.57, 0.50, waist_half, 0.5 * (waist_half + hip_half), hip_half, hip_half,
                       hip_half * 0.98, hip_half * 0.90])
        return ys, ws

    def _half_width(self, y: float) -> float:
        ys, ws = self._levels
        return float(np.interp(y, ys, ws))

    def _depth(self, y: float) -> float:
        return self.body.chest_depth * (1.0 if y < self.body.torso_ratio else 0.9)

    def _joints_local(self, pp: dict[str, float]) -> dict[str, np.ndarray]:
        b = self.body
        j: dict[str, np.ndarray] = {
            "neck": np.array([0.0, 0.0, 0.0]),
            "left_shoulder": np.array([0.5, 0.0, 0.0]),
            "right_shoulder": np.array([-0.5, 0.0, 0.0]),
            "left_hip": np.array([0.5 * b.hip_ratio, b.torso_ratio, 0.0]),
            "right_hip": np.array([-0.5 * b.hip_ratio, b.torso_ratio, 0.0]),
        }
        head_c = np.array([0.0, -(b.neck_len + b.head_h), 0.03])
        j["head"] = head_c
        j["chin"] = np.array([0.0, -b.neck_len, 0.06])
        j["nose"] = head_c + np.array([0.0, 0.06, b.head_w * 0.95])
        j["left_ear"] = head_c + np.array([b.head_w * 0.98, -0.01, -0.02])
        j["right_ear"] = head_c + np.array([-b.head_w * 0.98, -0.01, -0.02])
        for side, pre, sk in ((1.0, "l", "left"), (-1.0, "r", "right")):
            d_up, d_fore = arm_dirs(side, pp[f"{pre}_abd"], pp[f"{pre}_flex"], pp[f"{pre}_elbow"], pp[f"{pre}_twist"])
            el = j[f"{sk}_shoulder"] + b.upper_arm * d_up
            wr = el + b.forearm * d_fore
            j[f"{sk}_elbow"] = el
            j[f"{sk}_wrist"] = wr
            j[f"{sk}_hand"] = wr + b.hand * d_fore
            leg = pp[f"{pre}_leg"]
            d_th = _unit(np.array([side * 0.06, math.cos(leg), math.sin(leg)]))
            kn = j[f"{sk}_hip"] + b.thigh * d_th
            bend = max(0.0, leg)
            d_sh = _unit(np.array([side * 0.02, math.cos(0.3 * bend), -math.sin(0.6 * bend)]))
            j[f"{sk}_knee"] = kn
            j[f"{sk}_ankle"] = kn + b.shin * d_sh
        return j

    def _project(self, pts_local: np.ndarray, pp: dict[str, float], rot: np.ndarray) -> np.ndarray:
        """Body-local (N,3) -> (N,3) [x_img, y_img, z_cam]; mild perspective around the torso center."""
        s = pp["scale"]
        center_local = np.array([0.0, 0.5 * self.body.torso_ratio, 0.0])
        cam = (np.atleast_2d(pts_local) - center_local) @ rot.T * s
        d = self.persp * s
        k = d / np.maximum(d - cam[:, 2], 0.25 * d)
        out = np.empty_like(cam)
        out[:, 0] = pp["cx"] * self.width + cam[:, 0] * k
        out[:, 1] = pp["cy"] * self.height + cam[:, 1] * k
        out[:, 2] = cam[:, 2]
        return out

    def _torso_outline(self, pp: dict[str, float], rot: np.ndarray, y0: float, y1: float, ease: float, n: int = 14) -> np.ndarray:
        """Projected silhouette polygon of the rotated elliptic torso between body levels y0..y1."""
        e2 = rot[:2, 0] / max(1e-9, float(np.linalg.norm(rot[:2, 0])))
        q0 = rot[0, 0] * e2[0] + rot[1, 0] * e2[1]
        q2 = rot[0, 2] * e2[0] + rot[1, 2] * e2[1]
        right: list[np.ndarray] = []
        left: list[np.ndarray] = []
        for y in np.linspace(y0 - 0.5 * ease, y1 + 0.5 * ease, n):
            a = self._half_width(float(y)) + ease
            bz = self._depth(float(y)) + ease
            th = math.atan2(bz * q2, a * q0)
            right.append(np.array([a * math.cos(th), y, bz * math.sin(th)]))
            left.append(np.array([-a * math.cos(th), y, -bz * math.sin(th)]))
        return self._project(np.stack(right + left[::-1]), pp, rot)

    def _depth_class(self, mid_local: np.ndarray, z_cam_mid: float, pp: dict[str, float], rot: np.ndarray) -> str:
        """'front' | 'beside' | 'behind' of a limb segment relative to the torso, seen from the camera.

        'beside' = cùng độ sâu với thân (tay buông hai bên): nếu hình chiếu của nó chồng lên viền thân thì
        đó là xuyên khối không có thật trong mô hình tổng hợp, nên vùng chồng lấn được coi là "không chấm".
        """
        y = float(np.clip(mid_local[1], 0.0, self.body.torso_ratio + 0.1))
        a = self._half_width(y)
        bz = self._depth(y)
        s = pp["scale"]
        z_center = float((np.array([0.0, y, 0.0]) - np.array([0.0, 0.5 * self.body.torso_ratio, 0.0])) @ rot[2]) * s
        z_extent = math.hypot(rot[2, 0] * a, rot[2, 2] * bz) * s
        if z_cam_mid > z_center + 0.6 * z_extent:
            return "front"
        if z_cam_mid < z_center - 0.6 * z_extent:
            return "behind"
        return "beside"

    # ------------------------------------------------------------------ rendering
    def render(self, index: int) -> GTFrame:
        t = index / self.fps
        pp = self.pose_params(t)
        b = self.body
        h, w = self.height, self.width
        rot = rot_matrix(pp["yaw"], pp["roll"], pp["pitch"])
        s = float(pp["scale"])
        present = pp["present"] >= 0.5

        jl = self._joints_local(pp)
        names = list(jl.keys())
        proj = self._project(np.stack([jl[n] for n in names]), pp, rot)
        J = {n: proj[i] for i, n in enumerate(names)}

        img = self._background.copy()
        masks = {
            k: np.zeros((h, w), dtype=np.uint8)
            for k in ("body", "torso", "torso_vis", "face", "limb_req", "cover", "allowed", "legs", "arms_vis", "dont_care")
        }
        segs = self._limb_segments(J, jl, pp, rot)

        if present:
            self._render_person(img, masks, segs, pp, rot, J)

        gain = eval_signal(self.light.get("gain", 1.0), t)
        tint = self.light.get("tint", (1.0, 1.0, 1.0))
        scale = (float(gain * tint[0]), float(gain * tint[1]), float(gain * tint[2]), 0.0)
        if any(abs(c - 1.0) > 1e-4 for c in scale[:3]):
            img = cv2.multiply(img, scale, dtype=cv2.CV_8U)
        if self._noise_pos:
            k = index % len(self._noise_pos)
            img = cv2.subtract(cv2.add(img, self._noise_pos[k]), self._noise_neg[k])

        torso_front_ref = self._torso_front_z(pp, rot)
        joints_out: dict[str, tuple[float, float, float]] = {}
        in_frame: dict[str, bool] = {}
        occluded: dict[str, bool] = {}
        for name in JOINT_NAMES:
            p3 = J[name]
            joints_out[name] = (float(p3[0]), float(p3[1]), float(p3[2]))
            in_frame[name] = bool(present and 0.0 <= p3[0] < w and 0.0 <= p3[1] < h)
            occ = False
            if present and name.endswith(("elbow", "wrist", "hand")) and p3[2] < torso_front_ref - 0.30 * s:
                xi, yi = int(round(p3[0])), int(round(p3[1]))
                occ = bool(0 <= xi < w and 0 <= yi < h and masks["torso"][yi, xi])
            occluded[name] = occ

        hip_mid_local = 0.5 * (jl["left_hip"] + jl["right_hip"])
        world: dict[str, tuple[float, float, float]] = {}
        for name in JOINT_NAMES:
            v = (jl[name] - hip_mid_local) @ rot.T * b.shoulder_m
            world[name] = (float(v[0]), float(v[1]), float(-v[2]))

        if J["right_shoulder"][0] <= J["left_shoulder"][0]:
            img_l, img_r = J["right_shoulder"], J["left_shoulder"]
        else:
            img_l, img_r = J["left_shoulder"], J["right_shoulder"]
        hip_c = 0.5 * (J["left_hip"] + J["right_hip"])
        knee_c = 0.5 * (J["left_knee"] + J["right_knee"])
        anchors = {
            "sh_l": (float(img_l[0]), float(img_l[1])),
            "sh_r": (float(img_r[0]), float(img_r[1])),
            "hip_c": (float(hip_c[0]), float(hip_c[1])),
            "knee_c": (float(knee_c[0]), float(knee_c[1])),
        }
        return GTFrame(
            t=t,
            frame_bgr=img,
            present=present,
            scale_px=s,
            joints=joints_out,
            world=world,
            in_frame=in_frame,
            occluded=occluded,
            yaw=float(pp["yaw"]),
            roll=float(pp["roll"]),
            masks=masks,
            anchors=anchors,
        )

    def _torso_front_z(self, pp: dict[str, float], rot: np.ndarray) -> float:
        c = np.array([[0.0, 0.35 * self.body.torso_ratio, self.body.chest_depth]])
        return float(self._project(c, pp, rot)[0, 2])

    def _limb_segments(self, J: dict[str, np.ndarray], jl: dict[str, np.ndarray], pp: dict[str, float], rot: np.ndarray) -> list[dict[str, Any]]:
        b = self.body
        s = pp["scale"]
        defs = []
        for sk in ("left", "right"):
            defs.append((f"{sk}_shoulder", f"{sk}_elbow", b.arm_radius, "upper", sk))
            defs.append((f"{sk}_elbow", f"{sk}_wrist", b.arm_radius * 0.82, "fore", sk))
            defs.append((f"{sk}_wrist", f"{sk}_hand", b.arm_radius * 0.72, "hand", sk))
            defs.append((f"{sk}_hip", f"{sk}_knee", b.leg_radius, "thigh", sk))
            defs.append((f"{sk}_knee", f"{sk}_ankle", b.leg_radius * 0.82, "shin", sk))
        segs: list[dict[str, Any]] = []
        for ja, jb, r, kind, sk in defs:
            mid_local = 0.5 * (jl[ja] + jl[jb])
            z_mid = 0.5 * (float(J[ja][2]) + float(J[jb][2]))
            depth = "leg" if kind in ("thigh", "shin") else self._depth_class(mid_local, z_mid, pp, rot)
            segs.append({"a": J[ja][:2].copy(), "b": J[jb][:2].copy(), "r": r * s, "kind": kind, "side": sk,
                         "front": depth == "front", "depth": depth, "z": z_mid})
        return segs

    def _limb_color(self, sg: dict[str, Any]) -> tuple[int, int, int]:
        b = self.body
        kind = sg["kind"]
        if kind == "hand":
            return b.skin_bgr
        if kind == "upper":
            return b.shirt_bgr if b.own_sleeve in ("short", "long") else b.skin_bgr
        if kind == "fore":
            return b.shirt_bgr if b.own_sleeve == "long" else b.skin_bgr
        return b.pants_bgr

    def _limb_required(self, sg: dict[str, Any]) -> bool:
        """Must this limb segment stay visible over the case's virtual garment?"""
        kind = sg["kind"]
        if kind in ("thigh", "shin"):
            return False
        if self.category == "bottoms":
            return True
        if kind == "hand":
            return True
        if kind == "fore":
            return self.garment_sleeve in ("none", "short")
        return self.garment_sleeve == "none"

    @staticmethod
    def _capsule(mask_or_img: np.ndarray, sg: dict[str, Any], color: Any, grow: float = 0.0, aa: bool = False,
                 flat_a: bool = False) -> None:
        a = np.asarray(sg["a"], dtype=np.float64)
        bpt = np.asarray(sg["b"], dtype=np.float64)
        r = max(1.0, float(sg["r"]) + grow)
        d = bpt - a
        n = float(np.linalg.norm(d))
        perp = np.array([-d[1], d[0]]) / n if n > 1e-6 else np.array([1.0, 0.0])
        poly = np.round(np.stack([a + perp * r, bpt + perp * r, bpt - perp * r, a - perp * r])).astype(np.int32)
        lt = cv2.LINE_AA if aa else cv2.LINE_8
        cv2.fillConvexPoly(mask_or_img, poly, color, lineType=lt)
        ri = int(round(r))
        if not flat_a:
            cv2.circle(mask_or_img, (int(round(a[0])), int(round(a[1]))), ri, color, -1, lt)
        cv2.circle(mask_or_img, (int(round(bpt[0])), int(round(bpt[1]))), ri, color, -1, lt)

    def _render_person(
        self,
        img: np.ndarray,
        masks: dict[str, np.ndarray],
        segs: list[dict[str, Any]],
        pp: dict[str, float],
        rot: np.ndarray,
        J: dict[str, np.ndarray],
    ) -> None:
        b = self.body
        s = pp["scale"]
        h, w = self.height, self.width
        torso_poly = self._torso_outline(pp, rot, -0.02, b.torso_ratio + 0.10, ease=0.0)
        torso_pts = np.round(torso_poly[:, :2]).astype(np.int32)

        for sg in segs:
            if sg["kind"] in ("thigh", "shin"):
                self._capsule(img, sg, b.pants_bgr, aa=True)
                self._capsule(masks["legs"], sg, 1)
        for sg in segs:
            if sg["kind"] not in ("thigh", "shin") and not sg["front"]:
                self._capsule(img, sg, self._limb_color(sg), aa=True)
                self._capsule(masks["body"], sg, 1)
        masks["body"] |= masks["legs"]

        self._draw_torso(img, torso_pts, pp, J)
        cv2.fillPoly(masks["torso"], [torso_pts], 1)
        masks["body"] |= masks["torso"]

        neck = {"a": J["neck"][:2], "b": J["chin"][:2], "r": 0.13 * s}
        self._capsule(img, neck, b.skin_bgr, aa=True)
        neck_m = np.zeros((h, w), dtype=np.uint8)
        self._capsule(neck_m, neck, 1)
        masks["body"] |= neck_m
        torso_vis = masks["torso"].copy()
        torso_vis[neck_m > 0] = 0

        for sg in segs:
            if sg["kind"] not in ("thigh", "shin") and sg["front"]:
                self._capsule(img, sg, self._limb_color(sg), aa=True)
                m = np.zeros((h, w), dtype=np.uint8)
                self._capsule(m, sg, 1)
                masks["body"] |= m
                torso_vis[m > 0] = 0

        hc = J["head"]
        ax = (max(2, int(round(b.head_w * s))), max(2, int(round(b.head_h * s))))
        ang = math.degrees(pp["roll"])
        center = (int(round(hc[0])), int(round(hc[1])))
        cv2.ellipse(img, center, ax, ang, 0, 360, b.skin_bgr, -1, cv2.LINE_AA)
        hair_c = (int(round(hc[0] + 0.25 * b.head_h * s * math.sin(pp["roll"]))), int(round(hc[1] - 0.25 * b.head_h * s * math.cos(pp["roll"]))))
        cv2.ellipse(img, hair_c, (ax[0], max(2, int(ax[1] * 0.78))), ang, 180, 360, b.hair_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(masks["face"], center, ax, ang, 0, 360, 1, -1)
        masks["body"] |= masks["face"]
        torso_vis[masks["face"] > 0] = 0
        masks["torso_vis"] = torso_vis

        # Phần tay nhìn thấy được (dùng cho vùng phủ của quần) và vùng "không chấm" (tay buông chồng viền thân)
        arms_vis = np.zeros((h, w), dtype=np.uint8)
        dont_care = np.zeros((h, w), dtype=np.uint8)
        for sg in segs:
            if sg["kind"] in ("thigh", "shin"):
                continue
            m = np.zeros((h, w), dtype=np.uint8)
            self._capsule(m, sg, 1)
            if sg["depth"] == "beside":
                dont_care |= m & masks["torso"]
            if not sg["front"]:
                m[masks["torso"] > 0] = 0
            arms_vis |= m
            if self._limb_required(sg):
                if sg["kind"] == "hand":
                    # bàn tay bắt đầu ở cổ tay: không tính phần bo tròn phía trên khớp cổ tay (thuộc cẳng tay)
                    m = np.zeros((h, w), dtype=np.uint8)
                    self._capsule(m, sg, 1, flat_a=True)
                    if not sg["front"]:
                        m[masks["torso"] > 0] = 0
                masks["limb_req"] |= m
        masks["limb_req"][masks["face"] > 0] = 0
        masks["arms_vis"] = arms_vis
        masks["dont_care"] = dont_care
        self._build_cover_allowed(masks, pp, rot, segs, torso_vis)

    def _draw_torso(self, img: np.ndarray, pts: np.ndarray, pp: dict[str, float], J: dict[str, np.ndarray]) -> None:
        b = self.body
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.width, int(x1) + 1), min(self.height, int(y1) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [pts - np.array([x0, y0], dtype=np.int32)], 1)
        tex = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)
        tex[:] = np.array(b.shirt_bgr, dtype=np.float32)
        if b.shirt_pattern == "stripes":
            yy = np.arange(y0, y1, dtype=np.float32)[:, None]
            period = max(6.0, 0.16 * pp["scale"])
            band = np.floor(yy / period + self._stripe_phase) % 2.0
            tex *= (0.65 + 0.35 * band)[:, :, None]
        elif b.shirt_pattern == "logo":
            c = 0.5 * (J["left_shoulder"] + J["right_shoulder"])
            lc = (int(round(c[0] - x0)), int(round(c[1] - y0 + 0.45 * pp["scale"])))
            cv2.circle(tex, lc, max(2, int(0.14 * pp["scale"])), (250.0, 250.0, 250.0), -1)
        xx = np.linspace(-1.0, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
        tex *= 1.0 - 0.18 * xx * xx
        roi = img[y0:y1, x0:x1]
        sel = m > 0
        roi[sel] = np.clip(tex[sel], 0, 255).astype(np.uint8)

    def _build_cover_allowed(
        self,
        masks: dict[str, np.ndarray],
        pp: dict[str, float],
        rot: np.ndarray,
        segs: list[dict[str, Any]],
        torso_vis: np.ndarray,
    ) -> None:
        b = self.body
        s = pp["scale"]
        h, w = self.height, self.width
        tr = b.torso_ratio
        cover = np.zeros((h, w), dtype=np.uint8)
        allowed = np.zeros((h, w), dtype=np.uint8)
        if self.category in ("tops", "one-pieces"):
            core = self._torso_outline(pp, rot, 0.14, 0.92 * tr, ease=0.0)
            cv2.fillPoly(cover, [np.round(core[:, :2]).astype(np.int32)], 1)
            cover &= torso_vis
            y_end = tr + (0.42 if self.category == "tops" else 0.95 * b.thigh)
            env = self._torso_outline(pp, rot, -0.30, y_end, ease=0.20)
            cv2.fillPoly(allowed, [np.round(env[:, :2]).astype(np.int32)], 1)
            if self.category == "one-pieces":
                skirt = self._torso_outline(pp, rot, tr + 0.05, tr + 0.35 * b.thigh, ease=0.0)
                sk = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(sk, [np.round(skirt[:, :2]).astype(np.int32)], 1)
                cover |= sk & masks["legs"]
            # Tay áo ảo phải phủ phần tay tương ứng: tay ngắn = nửa trên bắp tay; tay dài = bắp tay +
            # 85% cẳng tay (khoảng sát cổ tay để trống, không chấm, vì độ dài cổ tay áo mỗi mẫu khác nhau)
            for sg in segs:
                frac = 0.0
                if sg["kind"] == "upper" and self.garment_sleeve in ("short", "long"):
                    frac = 0.5 if self.garment_sleeve == "short" else 1.0
                elif sg["kind"] == "fore" and self.garment_sleeve == "long":
                    frac = 0.85
                if frac <= 0.0:
                    continue
                a = np.asarray(sg["a"], dtype=np.float64)
                tip = a + frac * (np.asarray(sg["b"], dtype=np.float64) - a)
                m = np.zeros((h, w), dtype=np.uint8)
                self._capsule(m, {**sg, "b": tip}, 1)
                if not sg["front"]:
                    m[masks["torso"] > 0] = 0
                cover |= m
            for sg in segs:
                if sg["kind"] == "upper" and self.garment_sleeve in ("short", "long"):
                    self._capsule(allowed, sg, 1, grow=0.12 * s)
                elif sg["kind"] == "fore" and self.garment_sleeve == "long":
                    self._capsule(allowed, sg, 1, grow=0.12 * s)
                elif sg["kind"] == "hand" and self.garment_sleeve == "long":
                    tip = np.asarray(sg["a"]) + 0.4 * (np.asarray(sg["b"]) - np.asarray(sg["a"]))
                    self._capsule(allowed, {**sg, "b": tip}, 1, grow=0.08 * s)
        else:
            for sg in segs:
                if sg["kind"] in ("thigh", "shin"):
                    self._capsule(allowed, sg, 1, grow=0.18 * s)
            pelvis = self._torso_outline(pp, rot, tr - 0.12, tr + 0.35, ease=0.18)
            cv2.fillPoly(allowed, [np.round(pelvis[:, :2]).astype(np.int32)], 1)
            pel_core = self._torso_outline(pp, rot, tr - 0.02, tr + 0.25, ease=0.0)
            cv2.fillPoly(cover, [np.round(pel_core[:, :2]).astype(np.int32)], 1)
            for sg in segs:
                if sg["kind"] == "thigh":
                    self._capsule(cover, sg, 1)
            cover &= masks["body"]
            # pixel tay đang nhìn thấy không phải quần cũ cần che
            cover[masks["arms_vis"] > 0] = 0
        cover[masks["dont_care"] > 0] = 0
        allowed[masks["face"] > 0] = 0
        masks["cover"] = cover
        masks["allowed"] = allowed
