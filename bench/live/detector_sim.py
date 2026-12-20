"""MediaPipe-PoseLandmarker-like detector simulation for LiveBench.

Sinh quan sát giống đầu ra MediaPipe từ ground truth của `synth.py`:
- tọa độ ảnh có nhiễu trắng + nhiễu tương quan thời gian AR(1) (tỉ lệ theo cỡ người),
- `z` tương đối theo giữa hông (âm = gần camera, cùng thang với x như tài liệu MediaPipe), nhiễu lớn hơn x/y,
- world landmarks (mét) có nhiễu, độ tin cậy `visibility`/`presence`,
- lỗi đặc thù: điểm văng (outlier), tráo nhãn trái/phải của tay, mất phát hiện theo từng khung
  hoặc theo cụm, hông bị "đoán" sát mép dưới khi ngồi gần webcam.

Đầu ra là dict trung tính; adapter của từng engine tự dựng `PoseFrame` của engine đó.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .synth import GTFrame

OBSERVED_JOINTS = (
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_index",
    "right_index",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# tên khớp trong ground truth của synth.py (đầu ngón trỏ = đầu bàn tay)
_GT_NAME = {"left_index": "left_hand", "right_index": "right_hand"}

_JOINT_NOISE = {
    "left_index": 1.9,
    "right_index": 1.9,
    "nose": 0.8,
    "left_ear": 0.9,
    "right_ear": 0.9,
    "left_shoulder": 1.0,
    "right_shoulder": 1.0,
    "left_elbow": 1.3,
    "right_elbow": 1.3,
    "left_wrist": 1.8,
    "right_wrist": 1.8,
    "left_hip": 1.5,
    "right_hip": 1.5,
    "left_knee": 1.5,
    "right_knee": 1.5,
    "left_ankle": 1.8,
    "right_ankle": 1.8,
}

_ARM_SWAP_PAIRS = (("left_elbow", "right_elbow"), ("left_wrist", "right_wrist"), ("left_index", "right_index"))


@dataclass
class DetectorParams:
    sigma: float = 0.010  # độ lệch chuẩn x/y theo chiều rộng vai
    rho: float = 0.80  # hệ số AR(1) của thành phần nhiễu chậm
    slow_frac: float = 0.6  # tỉ lệ nhiễu chậm trong tổng nhiễu
    z_mult: float = 4.0  # nhiễu z / nhiễu x-y
    world_sigma_m: float = 0.015
    outlier_p: float = 0.0  # xác suất mỗi khớp mỗi khung bắt đầu văng
    outlier_mag: float = 0.35  # biên độ văng theo chiều rộng vai
    swap_p: float = 0.0  # xác suất mỗi khung bắt đầu tráo nhãn tay trái/phải
    drop_p: float = 0.0  # xác suất mất phát hiện từng khung
    burst_p: float = 0.0  # xác suất bắt đầu một cụm mất phát hiện
    burst_len: tuple[int, int] = (3, 10)
    vis_base: float = 0.93
    hip_compress_p: float = 0.5  # khi hông ngoài khung: xác suất MediaPipe ép hông sát mép dưới
    min_visible_upper: float = 0.0  # tỉ lệ tối thiểu chiều rộng vai còn trong khung để phát hiện

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "DetectorParams":
        out = DetectorParams()
        for k, v in d.items():
            if hasattr(out, k):
                setattr(out, k, tuple(v) if isinstance(v, list) else v)
        return out


class DetectorSim:
    """Stateful per-case detector simulator (deterministic from the case seed)."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.params = DetectorParams.from_dict(case["params"].get("detector", {}))
        self._rng = np.random.default_rng((int(case["seed"]) * 104729 + 3) & 0xFFFFFFFF)
        self._ar: dict[str, np.ndarray] = {}
        self._outlier: dict[str, tuple[int, np.ndarray]] = {}
        self._swap_left = 0
        self._burst_left = 0
        self._hip_mode_compress = bool(self._rng.uniform() < self.params.hip_compress_p)
        self._hip_compress_u = float(self._rng.uniform(0.0, 0.12))

    def observe(self, gt: GTFrame, width: int, height: int) -> dict[str, Any]:
        p = self.params
        rng = self._rng
        s = max(4.0, gt.scale_px)
        inference_ms = float(max(6.0, rng.normal(18.0, 2.5)))

        # Luôn tiêu thụ cùng số mẫu ngẫu nhiên mỗi khung để chuỗi nhiễu không phụ thuộc kết quả phát hiện
        noise_white = rng.standard_normal((len(OBSERVED_JOINTS), 3))
        noise_ar = rng.standard_normal((len(OBSERVED_JOINTS), 3))
        u_out = rng.uniform(size=len(OBSERVED_JOINTS))
        dir_out = rng.standard_normal((len(OBSERVED_JOINTS), 2))
        len_out = rng.integers(1, 4, size=len(OBSERVED_JOINTS))
        vis_jit = rng.normal(0.0, 0.025, size=len(OBSERVED_JOINTS))
        world_noise = rng.standard_normal((len(OBSERVED_JOINTS), 3))
        u_drop, u_burst, u_swap = rng.uniform(size=3)
        burst_len = int(rng.integers(p.burst_len[0], p.burst_len[1] + 1))
        swap_len = int(rng.integers(2, 9))

        # trạng thái AR(1)
        for i, name in enumerate(OBSERVED_JOINTS):
            prev = self._ar.get(name)
            if prev is None:
                prev = noise_ar[i].copy()
            self._ar[name] = p.rho * prev + math.sqrt(max(0.0, 1.0 - p.rho * p.rho)) * noise_ar[i]

        # điểm văng đang diễn ra
        for i, name in enumerate(OBSERVED_JOINTS):
            left, vec = self._outlier.get(name, (0, np.zeros(2)))
            if left > 0:
                self._outlier[name] = (left - 1, vec)
            elif p.outlier_p > 0 and u_out[i] < p.outlier_p:
                d = dir_out[i] / max(1e-6, float(np.linalg.norm(dir_out[i])))
                self._outlier[name] = (int(len_out[i]) - 1, d * p.outlier_mag * s * (0.6 + 0.8 * u_out[i] / max(p.outlier_p, 1e-9)))
            else:
                self._outlier[name] = (0, np.zeros(2))

        if self._swap_left > 0:
            self._swap_left -= 1
        elif p.swap_p > 0 and u_swap < p.swap_p:
            self._swap_left = swap_len

        dropped = False
        if self._burst_left > 0:
            self._burst_left -= 1
            dropped = True
        elif p.burst_p > 0 and u_burst < p.burst_p:
            self._burst_left = burst_len - 1
            dropped = True
        elif p.drop_p > 0 and u_drop < p.drop_p:
            dropped = True

        if not gt.present or dropped or not self._upper_body_visible(gt, width, height):
            return {"detected": False, "frame_size": (width, height), "inference_ms": inference_ms}

        hip_mid_z = 0.5 * (gt.joints["left_hip"][2] + gt.joints["right_hip"][2])
        landmarks: dict[str, tuple[float, float]] = {}
        landmarks_3d: dict[str, tuple[float, float, float]] = {}
        world: dict[str, tuple[float, float, float]] = {}
        conf: dict[str, float] = {}
        for i, name in enumerate(OBSERVED_JOINTS):
            gt_name = _GT_NAME.get(name, name)
            gx, gy, gz = gt.joints[gt_name]
            sig = p.sigma * s * _JOINT_NOISE[name]
            mix = p.slow_frac * self._ar[name] + math.sqrt(max(0.0, 1.0 - p.slow_frac * p.slow_frac)) * noise_white[i]
            ox, oy = self._outlier[name][1]
            x = gx + sig * mix[0] + ox
            y = gy + sig * mix[1] + oy
            z_rel = -(gz - hip_mid_z) + p.z_mult * sig * mix[2]
            inside = 0.0 <= gx < width and 0.0 <= gy < height
            vis = p.vis_base + vis_jit[i]
            if not inside:
                # MediaPipe vẫn trả tọa độ khi khớp nằm ngoài khung, nhưng visibility thấp
                vis = 0.08 + 0.30 * abs(vis_jit[i]) / 0.025 * 0.25
                if name.endswith("hip") and gy >= height and self._hip_mode_compress:
                    y = height * (1.0 - self._hip_compress_u) - 1.0 + sig * mix[1] * 0.3
                    vis = 0.35 + 0.25 * min(1.0, abs(vis_jit[i]) / 0.05)
            elif gt.occluded.get(gt_name, False):
                vis = 0.45 + 2.0 * vis_jit[i]
            vis = float(np.clip(vis, 0.0, 0.999))
            presence = float(np.clip(vis + 0.04, 0.0, 0.999))
            landmarks[name] = (float(x), float(y))
            landmarks_3d[name] = (float(x), float(y), float(z_rel))
            wx, wy, wz = gt.world[gt_name]
            ws = p.world_sigma_m * _JOINT_NOISE[name]
            world[name] = (
                float(wx + ws * world_noise[i, 0]),
                float(wy + ws * world_noise[i, 1]),
                float(wz + 2.5 * ws * world_noise[i, 2]),
            )
            conf[name] = min(vis, presence)

        if self._swap_left > 0:
            for a, b in _ARM_SWAP_PAIRS:
                landmarks[a], landmarks[b] = landmarks[b], landmarks[a]
                landmarks_3d[a], landmarks_3d[b] = landmarks_3d[b], landmarks_3d[a]
                world[a], world[b] = world[b], world[a]
                conf[a], conf[b] = conf[b], conf[a]

        return {
            "detected": True,
            "landmarks": landmarks,
            "landmarks_3d": landmarks_3d,
            "world_landmarks": world,
            "confidences": conf,
            "frame_size": (width, height),
            "inference_ms": inference_ms,
        }

    def _upper_body_visible(self, gt: GTFrame, width: int, height: int) -> bool:
        """MediaPipe needs the shoulders (and some head/torso) inside the frame to detect a person."""
        need = ("left_shoulder", "right_shoulder")
        for name in need:
            x, y, _ = gt.joints[name]
            margin = 0.04 * max(width, height)
            if not (-margin <= x < width + margin and -margin <= y < height + margin):
                return False
        nx, ny, _ = gt.joints["nose"]
        return -0.3 * height <= ny < height and -0.2 * width <= nx < 1.2 * width
