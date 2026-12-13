"""Adaptive One-Euro Filter for smooth, low-latency 2D pose landmark tracking.

Tham khảo: Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input
in Interactive Systems" (CHI 2012). Giữ áo đứng yên mượt khi người đứng tĩnh và bám nhanh
khi người di chuyển mà không bị trễ lớn như EMA cố định.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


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
