"""Adaptive One-Euro Filter for smooth, low-latency 2D pose landmark tracking.

Tham khảo: Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input
in Interactive Systems" (CHI 2012). Giữ áo đứng yên mượt khi người đứng tĩnh và bám nhanh
khi người di chuyển mà không bị trễ lớn như EMA cố định.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
    return alpha * x + (1.0 - alpha) * x_prev


@dataclass
class OneEuroFilter1D:
    min_cutoff: float = 1.4
    beta: float = 0.015
    d_cutoff: float = 1.0
    max_gap_seconds: float = 0.5

    _x_prev: float | None = None
    _dx_prev: float = 0.0
    _t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, timestamp: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return self._x_prev

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev
        if dt > self.max_gap_seconds:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return self._x_prev

        dx = (x - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smoothing(a, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat


class PoseLandmarkSmoother:
    """Smooth a dictionary of named 2D body landmarks with per-joint One-Euro filters."""

    def __init__(
        self,
        *,
        min_cutoff: float = 1.6,
        beta: float = 0.018,
        d_cutoff: float = 1.0,
        z_min_cutoff: float | None = None,
        min_confidence: float = 0.30,
        hold_seconds: float = 0.35,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.z_min_cutoff = float(z_min_cutoff) if z_min_cutoff is not None else max(0.8, self.min_cutoff * 0.65)
        self.min_confidence = float(min_confidence)
        self.hold_seconds = float(hold_seconds)
        self._filters: dict[str, tuple[OneEuroFilter1D, OneEuroFilter1D]] = {}
        self._filters_3d: dict[str, tuple[OneEuroFilter1D, OneEuroFilter1D, OneEuroFilter1D]] = {}
        self._last_seen: dict[str, tuple[tuple[float, float], float, float]] = {}
        self._last_seen_3d: dict[str, tuple[tuple[float, float, float], float, float]] = {}

    def reset(self) -> None:
        self._filters.clear()
        self._filters_3d.clear()
        self._last_seen.clear()
        self._last_seen_3d.clear()

    def update(
        self,
        landmarks: dict[str, tuple[float, float]],
        confidences: dict[str, float],
        timestamp: float,
    ) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
        smoothed_pts: dict[str, tuple[float, float]] = {}
        smoothed_conf: dict[str, float] = {}

        all_keys = set(landmarks.keys()) | set(self._last_seen.keys())
        for name in all_keys:
            conf = float(confidences.get(name, 0.0))
            if name in landmarks and conf >= self.min_confidence:
                if name not in self._filters:
                    self._filters[name] = (
                        OneEuroFilter1D(min_cutoff=self.min_cutoff, beta=self.beta, d_cutoff=self.d_cutoff),
                        OneEuroFilter1D(min_cutoff=self.min_cutoff, beta=self.beta, d_cutoff=self.d_cutoff),
                    )
                fx, fy = self._filters[name]
                x, y = landmarks[name]
                sx = fx(float(x), timestamp)
                sy = fy(float(y), timestamp)
                smoothed_pts[name] = (sx, sy)
                smoothed_conf[name] = conf
                self._last_seen[name] = ((sx, sy), conf, timestamp)
            elif name in self._last_seen:
                prev_pt, prev_conf, prev_t = self._last_seen[name]
                age = timestamp - prev_t
                if 0.0 <= age <= self.hold_seconds:
                    decay = max(0.0, 1.0 - age / self.hold_seconds)
                    smoothed_pts[name] = prev_pt
                    smoothed_conf[name] = prev_conf * decay
                else:
                    self._last_seen.pop(name, None)
                    self._filters.pop(name, None)

        return smoothed_pts, smoothed_conf

    def update_3d(
        self,
        landmarks_3d: dict[str, tuple[float, float, float]],
        confidences: dict[str, float],
        timestamp: float,
    ) -> tuple[dict[str, tuple[float, float, float]], dict[str, float]]:
        """Smooth named 3D landmarks `(x, y, z)` independently with One-Euro filters."""
        smoothed_pts: dict[str, tuple[float, float, float]] = {}
        smoothed_conf: dict[str, float] = {}

        all_keys = set(landmarks_3d.keys()) | set(self._last_seen_3d.keys())
        for name in all_keys:
            conf = float(confidences.get(name, 0.0))
            if name in landmarks_3d and conf >= self.min_confidence:
                if name not in self._filters_3d:
                    # Trục z thường nhiễu hơn x/y -> giảm nhẹ min_cutoff cho z để góc xoay vai êm hơn
                    self._filters_3d[name] = (
                        OneEuroFilter1D(min_cutoff=self.min_cutoff, beta=self.beta, d_cutoff=self.d_cutoff),
                        OneEuroFilter1D(min_cutoff=self.min_cutoff, beta=self.beta, d_cutoff=self.d_cutoff),
                        OneEuroFilter1D(min_cutoff=self.z_min_cutoff, beta=self.beta * 0.6, d_cutoff=self.d_cutoff),
                    )
                fx, fy, fz = self._filters_3d[name]
                x, y, z = landmarks_3d[name]
                pt = (fx(float(x), timestamp), fy(float(y), timestamp), fz(float(z), timestamp))
                smoothed_pts[name] = pt
                smoothed_conf[name] = conf
                self._last_seen_3d[name] = (pt, conf, timestamp)
            elif name in self._last_seen_3d:
                prev_pt, prev_conf, prev_t = self._last_seen_3d[name]
                age = timestamp - prev_t
                if 0.0 <= age <= self.hold_seconds:
                    decay = max(0.0, 1.0 - age / self.hold_seconds)
                    smoothed_pts[name] = prev_pt
                    smoothed_conf[name] = prev_conf * decay
                else:
                    self._last_seen_3d.pop(name, None)
                    self._filters_3d.pop(name, None)

        return smoothed_pts, smoothed_conf


# ============================================================================ V2 robust filter

# Ngưỡng cổng ngoại lai cho một khung, theo chiều rộng vai (thân di chuyển chậm hơn cổ tay)
_GATE_BY_JOINT = {
    "nose": 0.30,
    "left_ear": 0.30,
    "right_ear": 0.30,
    "left_shoulder": 0.24,
    "right_shoulder": 0.24,
    "left_hip": 0.30,
    "right_hip": 0.30,
    "left_elbow": 0.50,
    "right_elbow": 0.50,
    "left_wrist": 0.65,
    "right_wrist": 0.65,
    "left_index": 0.70,
    "right_index": 0.70,
    "left_knee": 0.45,
    "right_knee": 0.45,
    "left_ankle": 0.55,
    "right_ankle": 0.55,
}
_ARM_CHAIN = (("left_elbow", "right_elbow"), ("left_wrist", "right_wrist"), ("left_index", "right_index"))
_TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


@dataclass
class ScaledOneEuro:
    """One-Euro filter whose speed term is normalised by a body scale (scale-invariant beta).

    cutoff = min_cutoff + beta * |dx/dt| / scale; với scale = chiều rộng vai (px) thì hành vi lọc
    giống nhau dù người đứng xa/gần hay camera 480p/1080p (MediaPipe cũng chuẩn hóa theo cỡ đối tượng).
    """

    min_cutoff: float = 1.6
    beta: float = 3.2
    d_cutoff: float = 1.0
    max_gap_seconds: float = 0.5
    glide_after_gap: bool = True
    _x: float | None = None
    _dx: float = 0.0
    _t: float | None = None
    _dt_typ: float = 1.0 / 30.0

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None
        self._dt_typ = 1.0 / 30.0

    @property
    def value(self) -> float | None:
        return self._x

    def predict(self, t: float) -> float | None:
        if self._x is None or self._t is None:
            return None
        return self._x + self._dx * max(0.0, min(0.1, t - self._t))

    def __call__(self, x: float, t: float, scale: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = float(x), 0.0, float(t)
            return self._x
        dt = t - self._t
        if dt <= 1e-6:
            return self._x
        if dt > self.max_gap_seconds:
            self._x, self._dx, self._t = float(x), 0.0, float(t)
            return self._x
        dx = (x - self._x) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = _exponential_smoothing(a_d, dx, self._dx)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat) / max(1.0, scale)
        # Sau một khoảng rớt khung (dt >> chu kỳ khung thường), cập nhật như một khung bình thường để áo
        # "lướt" về vị trí mới trong vài khung thay vì nhảy cóc một khung (gia tốc/rung lớn).
        dt_a = dt
        if self.glide_after_gap and dt > 2.5 * self._dt_typ:
            dt_a = 1.5 * self._dt_typ
        elif dt < 0.1:
            self._dt_typ += 0.2 * (dt - self._dt_typ)
        a = _smoothing_factor(dt_a, cutoff)
        self._x = _exponential_smoothing(a, x, self._x)
        self._dx = dx_hat
        self._t = float(t)
        return self._x


@dataclass
class RobustFilterConfig:
    min_cutoff: float = 1.6
    beta: float = 3.2  # tương đương beta=0.018 px/s của V1 ở vai ~180 px
    z_min_cutoff: float = 0.9
    z_beta_ratio: float = 0.6
    scale_min_cutoff: float = 1.0  # lọc riêng log(chiều rộng vai): chống "thở" kích thước áo
    scale_beta: float = 0.8
    min_confidence: float = 0.18
    hold_seconds: float = 0.35
    gate_mult: float = 1.0
    max_rejects: int = 2
    swap_repair: bool = True
    scale_filter: bool = True
    glide_after_gap: bool = True


@dataclass
class _JointState:
    fx: ScaledOneEuro
    fy: ScaledOneEuro
    fz: ScaledOneEuro
    conf: float = 0.0
    t: float = 0.0
    rejects: int = 0


@dataclass
class RobustPoseFilter:
    """Causal per-joint filter for MediaPipe landmarks (V2).

    1. Sửa tráo nhãn trái/phải của chuỗi tay (khuỷu, cổ tay, ngón trỏ) theo chi phí ghép nối thời gian.
    2. Cổng ngoại lai: điểm nhảy xa hơn ngưỡng (theo chiều rộng vai) so với dự đoán bị giữ lại tối đa
       `max_rejects` khung; nếu cả thân cùng nhảy thì coi là di chuyển thật và nhận ngay.
    3. One-Euro bất biến tỉ lệ cho x/y/z; giữ khớp tạm mất tối đa `hold_seconds` với độ tin cậy giảm dần.
    4. Lọc riêng log(chiều rộng vai) rồi dựng lại hai vai quanh trung điểm: áo không "phồng xẹp" theo nhiễu.
    """

    config: RobustFilterConfig = field(default_factory=RobustFilterConfig)
    _joints: dict[str, _JointState] = field(default_factory=dict)
    _scale_f: ScaledOneEuro | None = None
    _scale: float | None = None
    swaps_repaired: int = 0
    outliers_rejected: int = 0

    def reset(self) -> None:
        self._joints.clear()
        self._scale_f = None
        self._scale = None

    @property
    def scale(self) -> float | None:
        return self._scale

    def _new_state(self) -> _JointState:
        c = self.config
        g = c.glide_after_gap
        return _JointState(
            fx=ScaledOneEuro(min_cutoff=c.min_cutoff, beta=c.beta, glide_after_gap=g),
            fy=ScaledOneEuro(min_cutoff=c.min_cutoff, beta=c.beta, glide_after_gap=g),
            fz=ScaledOneEuro(min_cutoff=c.z_min_cutoff, beta=c.beta * c.z_beta_ratio, glide_after_gap=g),
        )

    def _pred(self, name: str, t: float) -> tuple[float, float] | None:
        st = self._joints.get(name)
        if st is None:
            return None
        px, py = st.fx.predict(t), st.fy.predict(t)
        if px is None or py is None:
            return None
        return px, py

    def _update_scale(self, pts: dict[str, tuple[float, float, float]], conf: dict[str, float], t: float) -> float | None:
        c = self.config
        l, r = pts.get("left_shoulder"), pts.get("right_shoulder")
        if l is not None and r is not None and conf.get("left_shoulder", 0.0) >= c.min_confidence and conf.get("right_shoulder", 0.0) >= c.min_confidence:
            d = math.hypot(l[0] - r[0], l[1] - r[1])
            if d > 4.0:
                if self._scale_f is None:
                    self._scale_f = ScaledOneEuro(min_cutoff=c.scale_min_cutoff, beta=c.scale_beta, glide_after_gap=c.glide_after_gap)
                # log-domain: tốc độ đo bằng tỉ lệ/giây nên `scale` của bộ lọc là 1
                self._scale = math.exp(self._scale_f(math.log(d), t, 1.0))
        return self._scale

    def _repair_swaps(self, pts: dict[str, tuple[float, float, float]], conf: dict[str, float], t: float, scale: float) -> bool:
        keep = swap = 0.0
        n = 0
        for a, b in _ARM_CHAIN:
            if a not in pts or b not in pts:
                continue
            pa, pb = self._pred(a, t), self._pred(b, t)
            if pa is None or pb is None:
                continue
            oa, ob = pts[a], pts[b]
            keep += math.hypot(oa[0] - pa[0], oa[1] - pa[1]) + math.hypot(ob[0] - pb[0], ob[1] - pb[1])
            swap += math.hypot(oa[0] - pb[0], oa[1] - pb[1]) + math.hypot(ob[0] - pa[0], ob[1] - pa[1])
            n += 1
        if n == 0 or keep <= 0.30 * scale * n or swap >= 0.55 * keep:
            return False
        for a, b in _ARM_CHAIN:
            if a in pts and b in pts:
                pts[a], pts[b] = pts[b], pts[a]
                conf[a], conf[b] = conf.get(b, 0.0), conf.get(a, 0.0)
        self.swaps_repaired += 1
        return True

    def update(
        self,
        landmarks_3d: dict[str, tuple[float, float, float]],
        confidences: dict[str, float],
        timestamp: float,
    ) -> tuple[dict[str, tuple[float, float, float]], dict[str, float], bool]:
        """Filter one observation. Returns (points_3d, confidences, arm_swap_repaired)."""
        c = self.config
        t = float(timestamp)
        pts = {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in landmarks_3d.items()}
        conf = {k: float(confidences.get(k, 0.0)) for k in pts}
        prev_scale = self._scale
        scale_now = None
        l, r = pts.get("left_shoulder"), pts.get("right_shoulder")
        if l is not None and r is not None:
            scale_now = math.hypot(l[0] - r[0], l[1] - r[1])
        scale_ref = prev_scale or scale_now or 100.0

        swapped = False
        if c.swap_repair and self._joints:
            swapped = self._repair_swaps(pts, conf, t, scale_ref)

        # Cổng ngoại lai trên phần dịch chuyển RIÊNG của từng khớp (trừ đi dịch chuyển chung của thân):
        # người đi/nhảy nhanh thì mọi khớp cùng dịch -> không bị chặn; một khớp văng một mình -> bị chặn.
        rejected: set[str] = set()
        if self._joints:
            innov: dict[str, tuple[float, float]] = {}
            for name, p in pts.items():
                if conf.get(name, 0.0) < c.min_confidence or name not in self._joints:
                    continue
                pr = self._pred(name, t)
                if pr is not None:
                    innov[name] = (p[0] - pr[0], p[1] - pr[1])
            torso_inn = [innov[n] for n in _TORSO if n in innov]
            if len(torso_inn) >= 2:
                common = (float(np.median([v[0] for v in torso_inn])), float(np.median([v[1] for v in torso_inn])))
            else:
                common = (0.0, 0.0)
            for name, (ix, iy) in innov.items():
                gate = _GATE_BY_JOINT.get(name, 0.5) * c.gate_mult * scale_ref
                if math.hypot(ix - common[0], iy - common[1]) > gate and self._joints[name].rejects < c.max_rejects:
                    rejected.add(name)
            torso_obs = [n for n in _TORSO if n in innov]
            if len(torso_obs) >= 2 and all(n in rejected for n in torso_obs):
                # mọi khớp thân cùng lệch bất thường so với nhau (không phải tịnh tiến chung): khởi tạo lại
                self._joints.clear()
                rejected.clear()
                self._scale_f = None
                self._scale = None

        self._update_scale({k: v for k, v in pts.items() if k not in rejected}, conf, t)
        scale = self._scale or scale_ref

        out_pts: dict[str, tuple[float, float, float]] = {}
        out_conf: dict[str, float] = {}
        for name in set(pts) | set(self._joints):
            st = self._joints.get(name)
            cf = conf.get(name, 0.0)
            if name in pts and cf >= c.min_confidence and name not in rejected:
                if st is None:
                    st = self._new_state()
                    self._joints[name] = st
                x, y, z = pts[name]
                sx = st.fx(x, t, scale)
                sy = st.fy(y, t, scale)
                sz = st.fz(z, t, scale)
                st.conf, st.t, st.rejects = cf, t, 0
                out_pts[name] = (sx, sy, sz)
                out_conf[name] = cf
            elif st is not None:
                age = t - st.t
                if name in rejected:
                    st.rejects += 1
                    self.outliers_rejected += 1
                if 0.0 <= age <= c.hold_seconds and st.fx.value is not None:
                    decay = max(0.0, 1.0 - age / c.hold_seconds) if age > 0 else 1.0
                    out_pts[name] = (st.fx.value, st.fy.value, st.fz.value)  # type: ignore[arg-type]
                    out_conf[name] = st.conf * (0.85 if name in rejected else decay)
                elif name not in rejected:
                    self._joints.pop(name, None)

        if c.scale_filter and self._scale is not None and "left_shoulder" in out_pts and "right_shoulder" in out_pts:
            lx, ly, lz = out_pts["left_shoulder"]
            rx, ry, rz = out_pts["right_shoulder"]
            mx, my = 0.5 * (lx + rx), 0.5 * (ly + ry)
            dx, dy = rx - lx, ry - ly
            d = math.hypot(dx, dy)
            if d > 1e-3:
                ux, uy = dx / d, dy / d
                h = 0.5 * self._scale
                out_pts["left_shoulder"] = (mx - ux * h, my - uy * h, lz)
                out_pts["right_shoulder"] = (mx + ux * h, my + uy * h, rz)
        return out_pts, out_conf, swapped
