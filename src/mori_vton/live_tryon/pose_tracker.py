"""Real-time Apache-2.0 Pose Tracker built on MediaPipe PoseLandmarker Lite (VIDEO mode).

Chạy hoàn toàn trên CPU (XNNPACK delegate, ~18-26 ms/frame trên i7-12700H, 0 MB VRAM GPU)
để dành trọn 6 GB VRAM RTX 3060 cho FASHN VTON 1.5 khi bấm chụp ảnh HD.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..app_paths import get_app_root

POSE_MODEL_FILENAME = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Chỉ số landmark chuẩn của BlazePose 33 điểm (MediaPipe PoseLandmarker)
BLAZEPOSE_INDICES: dict[str, int] = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    # đầu ngón trỏ: hướng và chiều dài bàn tay cho bộ che khuất tay (V2)
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass
class PoseFrame:
    detected: bool
    landmarks: dict[str, tuple[float, float]] = field(default_factory=dict)
    landmarks_3d: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    world_landmarks: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    confidences: dict[str, float] = field(default_factory=dict)
    frame_size: tuple[int, int] = (0, 0)
    inference_ms: float = 0.0


def resolve_pose_landmarker_model(
    weights_dir: str | Path | None = None,
    app_root: Path | None = None,
) -> Path | None:
    """Locate `pose_landmarker_lite.task` in local weights or app directory."""
    root = app_root or get_app_root()
    candidates: list[Path] = []
    if weights_dir:
        w = Path(weights_dir).expanduser()
        candidates.extend([w / "live" / POSE_MODEL_FILENAME, w / POSE_MODEL_FILENAME])
    candidates.extend(
        [
            root / "weights" / "live" / POSE_MODEL_FILENAME,
            root / "live_models" / POSE_MODEL_FILENAME,
            Path.home() / "mori-weights" / "live" / POSE_MODEL_FILENAME,
        ]
    )
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 100_000:
            return cand.resolve()
    return None


def ensure_pose_landmarker_model(
    weights_dir: str | Path | None = None,
    app_root: Path | None = None,
) -> Path:
    """Return path to `pose_landmarker_lite.task`, downloading it (~5.8 MB, Apache-2.0) if missing."""
    existing = resolve_pose_landmarker_model(weights_dir=weights_dir, app_root=app_root)
    if existing is not None:
        return existing

    target_dir = (
        Path(weights_dir).expanduser() / "live"
        if weights_dir
        else Path.home() / "mori-weights" / "live"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / POSE_MODEL_FILENAME
    tmp = target.with_suffix(".task.tmp")
    req = urllib.request.Request(POSE_MODEL_URL, headers={"User-Agent": "mori-vton-live"})
    with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as handle:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            handle.write(chunk)
    tmp.replace(target)
    return target.resolve()


class MediaPipePoseTracker:
    """Thread-affine real-time pose tracker using MediaPipe PoseLandmarker Lite (VIDEO mode)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_input_width: int = 384,
        min_detection_confidence: float = 0.45,
        min_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
    ) -> None:
        model_file = Path(model_path).expanduser().resolve()
        if not model_file.is_file():
            raise FileNotFoundError(f"Không tìm thấy model PoseLandmarker: {model_file}")

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.model_path = model_file
        self.max_input_width = int(max_input_width)
        self._last_timestamp_ms = 0

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> PoseFrame:
        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]

        if width > self.max_input_width > 0:
            scale = self.max_input_width / float(width)
            small_w = self.max_input_width
            small_h = max(2, int(round(height * scale)))
            proc_bgr = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        else:
            proc_bgr = frame_bgr

        rgb = np.ascontiguousarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        if timestamp_ms is None:
            timestamp_ms = int(time.perf_counter() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not result.pose_landmarks:
            return PoseFrame(detected=False, frame_size=(width, height), inference_ms=elapsed_ms)

        raw = result.pose_landmarks[0]
        raw_world = result.pose_world_landmarks[0] if getattr(result, "pose_world_landmarks", None) else None
        landmarks: dict[str, tuple[float, float]] = {}
        landmarks_3d: dict[str, tuple[float, float, float]] = {}
        world_landmarks: dict[str, tuple[float, float, float]] = {}
        confidences: dict[str, float] = {}
        for name, idx in BLAZEPOSE_INDICES.items():
            if idx >= len(raw):
                continue
            lm = raw[idx]
            vis = float(getattr(lm, "visibility", 1.0) if getattr(lm, "visibility", None) is not None else 1.0)
            pres = float(getattr(lm, "presence", 1.0) if getattr(lm, "presence", None) is not None else 1.0)
            conf = min(vis, pres)
            px, py = float(lm.x) * width, float(lm.y) * height
            # MediaPipe z chuẩn hóa theo chiều rộng khung hình (âm là gần camera hơn)
            pz = float(getattr(lm, "z", 0.0)) * width
            landmarks[name] = (px, py)
            landmarks_3d[name] = (px, py, pz)
            confidences[name] = conf
            if raw_world is not None and idx < len(raw_world):
                wlm = raw_world[idx]
                world_landmarks[name] = (float(wlm.x), float(wlm.y), float(wlm.z))

        return PoseFrame(
            detected=True,
            landmarks=landmarks,
            landmarks_3d=landmarks_3d,
            world_landmarks=world_landmarks,
            confidences=confidences,
            frame_size=(width, height),
            inference_ms=elapsed_ms,
        )

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
