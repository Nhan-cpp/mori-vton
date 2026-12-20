"""`anh_that` family: the real sample photo (data/mau/model.webp) under camera shake/zoom, real MediaPipe.

Ground truth là pseudo-GT: MediaPipe chạy chế độ IMAGE trên ảnh gốc độ phân giải đầy đủ, rồi
biến đổi theo đúng phép affine của từng khung. Mọi engine nhận cùng một chuỗi quan sát của
MediaPipe VIDEO (tracker mới cho mỗi ca) nên so sánh cặp là công bằng. Họ này không có mặt nạ,
chỉ đo REG/JIT/MISS/FP.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .synth import GTFrame

REPO_ROOT = Path(__file__).resolve().parents[2]

_NAMES = (
    "nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def pose_model_path() -> Path | None:
    from .frozen_v1.live_tryon.pose_tracker import resolve_pose_landmarker_model

    return resolve_pose_landmarker_model(app_root=REPO_ROOT)


@lru_cache(maxsize=4)
def _photo(rel: str) -> np.ndarray:
    img = cv2.imread(str(REPO_ROOT / rel), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(rel)
    return img


@lru_cache(maxsize=4)
def pseudo_gt_landmarks(rel: str) -> dict[str, tuple[float, float, float]]:
    """MediaPipe IMAGE-mode landmarks on the clean full-resolution photo (x, y px; z px rel. hips)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from .frozen_v1.live_tryon.pose_tracker import BLAZEPOSE_INDICES

    model = pose_model_path()
    if model is None:
        raise FileNotFoundError("pose_landmarker_lite.task")
    photo = _photo(rel)
    h, w = photo.shape[:2]
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        rgb = np.ascontiguousarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.pose_landmarks:
        raise RuntimeError("no pose on the reference photo")
    raw = res.pose_landmarks[0]
    out = {}
    for name, idx in BLAZEPOSE_INDICES.items():
        p = raw[idx]
        out[name] = (float(p.x) * w, float(p.y) * h, float(p.z) * w)
    return out


def _affine(params: dict[str, Any], t: float, photo_shape: tuple[int, int]) -> np.ndarray:
    ph, pw = photo_shape
    W, H = int(params["width"]), int(params["height"])
    base = params["photo_height_frac"] * H / ph
    zoom = 1.0 + params["zoom_amp"] * math.sin(2 * math.pi * 0.35 * t + 0.7)
    sc = base * zoom
    ang = math.radians(params["rot_deg"]) * math.sin(2 * math.pi * 0.25 * t + 1.3)
    ox = params["shake_px"] * math.sin(2 * math.pi * params["shake_hz"] * t)
    oy = params["shake_px"] * math.cos(2 * math.pi * params["shake_hz"] * 1.3 * t + 0.4)
    cx = params["photo_cx"] * W + ox
    top = params["photo_top"] * H + oy
    ca, sa = math.cos(ang) * sc, math.sin(ang) * sc
    # điểm neo: tâm cạnh trên của ảnh -> (cx, top); quay quanh điểm neo
    ax, ay = pw / 2.0, 0.0
    m = np.array([[ca, -sa, 0.0], [sa, ca, 0.0]], dtype=np.float64)
    m[0, 2] = cx - (ca * ax - sa * ay)
    m[1, 2] = top - (sa * ax + ca * ay)
    return m


class RealPhotoScene:
    def __init__(self, case: dict[str, Any]) -> None:
        self.p = case["params"]
        self.width = int(self.p["width"])
        self.height = int(self.p["height"])
        self.fps = float(self.p.get("fps", 30.0))
        self.frames = int(self.p["frames"])
        self.category = self.p.get("category", "tops")
        self.photo = _photo(self.p["photo"])
        self.ref = pseudo_gt_landmarks(self.p["photo"])
        rng = np.random.default_rng((int(case["seed"]) * 31337 + 11) & 0xFFFFFFFF)
        sigma = float(self.p.get("camera_noise", 0.0))
        self._noise = [rng.normal(0.0, sigma, (self.height, self.width, 3)).astype(np.float32) for _ in range(3)] if sigma > 0 else []

    def render(self, index: int) -> GTFrame:
        t = index / self.fps
        m = _affine(self.p, t, self.photo.shape[:2])
        frame = cv2.warpAffine(self.photo, m, (self.width, self.height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(236, 238, 240))
        if self.p.get("blur"):
            k = int(self.p["blur"])
            frame = cv2.GaussianBlur(frame, (k, k), 0)
        f = frame.astype(np.float32) * float(self.p.get("brightness", 1.0))
        if self._noise:
            f += self._noise[index % len(self._noise)]
        frame = np.clip(f, 0, 255).astype(np.uint8)
        sc = math.hypot(m[0, 0], m[1, 0])
        joints = {}
        for name in _NAMES:
            x, y, z = self.ref[name]
            px = m[0, 0] * x + m[0, 1] * y + m[0, 2]
            py = m[1, 0] * x + m[1, 1] * y + m[1, 2]
            joints[name] = (float(px), float(py), float(-z * sc))
        ls, rs = np.array(joints["left_shoulder"][:2]), np.array(joints["right_shoulder"][:2])
        s = float(np.linalg.norm(ls - rs))
        img_l, img_r = (ls, rs) if ls[0] <= rs[0] else (rs, ls)
        hip_c = 0.5 * (np.array(joints["left_hip"][:2]) + np.array(joints["right_hip"][:2]))
        knee_c = 0.5 * (np.array(joints["left_knee"][:2]) + np.array(joints["right_knee"][:2]))
        anchors = {
            "sh_l": (float(img_l[0]), float(img_l[1])),
            "sh_r": (float(img_r[0]), float(img_r[1])),
            "hip_c": (float(hip_c[0]), float(hip_c[1])),
            "knee_c": (float(knee_c[0]), float(knee_c[1])),
        }
        return GTFrame(
            t=t, frame_bgr=frame, present=True, scale_px=s, joints=joints, world={}, in_frame={}, occluded={},
            yaw=0.0, roll=0.0, masks={}, anchors=anchors,
        )


class RealDetector:
    """Real MediaPipe VIDEO-mode observations (fresh tracker per case), as engine-neutral dicts.

    Dùng tracker của bản hiện tại (cùng cấu hình đầu vào 384 px và ngưỡng như V1, thêm landmark
    ngón trỏ). V1 bỏ qua các khóa nó không dùng, nên mọi engine nhận đúng cùng một quan sát.
    """

    def __init__(self) -> None:
        from mori_vton.live_tryon.pose_tracker import MediaPipePoseTracker

        model = pose_model_path()
        if model is None:
            raise FileNotFoundError("pose_landmarker_lite.task")
        self.tracker = MediaPipePoseTracker(model)

    def observe(self, gt: GTFrame, width: int, height: int, t_ms: int) -> dict[str, Any]:
        pf = self.tracker.detect_bgr(gt.frame_bgr, timestamp_ms=t_ms)
        if not pf.detected:
            return {"detected": False, "frame_size": (width, height), "inference_ms": pf.inference_ms}
        return {
            "detected": True,
            "landmarks": dict(pf.landmarks),
            "landmarks_3d": dict(pf.landmarks_3d),
            "world_landmarks": dict(pf.world_landmarks),
            "confidences": dict(pf.confidences),
            "frame_size": (width, height),
            "inference_ms": pf.inference_ms,
        }

    def close(self) -> None:
        self.tracker.close()
