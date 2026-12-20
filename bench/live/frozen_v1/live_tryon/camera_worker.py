"""Pipelined 2-Thread Camera + Real-time 3D ModernGL Live Virtual Try-On worker.

Kiến trúc tách 2 luồng song song giúp đạt tốc độ tối đa phần cứng webcam (25-30 FPS):
- Luồng 1 (`MoriCamCapture`): mở webcam ưu tiên backend `CAP_MSMF` (tránh lỗi khóa 7.5 FPS YUY2
  của `CAP_DSHOW`), đọc `cap.read()` liên tục vào khe frame mới nhất không bao giờ bị chặn.
- Luồng 2 (`MoriCamRender3D`): sở hữu `MediaPipePoseTracker` (CPU XNNPACK) và `ModernGLGarmentRenderer`
  (OpenGL 3.3 GPU offscreen trên RTX 3060, đúng nguyên tắc thread-affinity), chạy song song với bước
  đọc frame kế tiếp và đẩy kết quả vào `queue.Queue(maxsize=1)` cho UI CustomTkinter.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# Tránh độ trễ 5-10 giây khi mở webcam qua Windows Media Foundation (CAP_MSMF)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
from PIL import Image

from ..demo_engine import compute_portrait_crop_box
from .garment_mesh import (
    Live3DAdjustments,
    build_bottoms_garment_mesh_3d,
    build_top_garment_mesh_3d,
    estimate_body_rig_3d,
)
from .garment_prep import PreparedGarment, prepare_flatlay_garment
from .gl_renderer import ModernGLGarmentRenderer
from .pose_tracker import (
    MediaPipePoseTracker,
    PoseFrame,
    ensure_pose_landmarker_model,
    resolve_pose_landmarker_model,
)
from .smoothing import PoseLandmarkSmoother
from .uv_mapper import PreparedGarment3D, build_uv_texture_atlas
from .warper import LiveAdjustments, warp_and_blend_garment


@dataclass
class LiveFramePacket:
    preview_rgb: Image.Image
    raw_bgr: np.ndarray
    fps: float
    total_ms: float  # Pure processing latency (Pose + GPU 3D render + overlay) in ms
    pose_ms: float
    warp_ms: float  # 3D ModernGL GPU render & composite time (or 2D fallback warp time)
    live_applied: bool
    pose_detected: bool
    error_message: str | None = None
    cam_fps: float = 0.0
    render_mode: str = "3D-GL"
    yaw_deg: float = 0.0
    hips_estimated: bool = False


def _coerce_3d_adjustments(adj: Live3DAdjustments | LiveAdjustments | None) -> Live3DAdjustments:
    if adj is None:
        return Live3DAdjustments()
    if isinstance(adj, Live3DAdjustments):
        return adj
    return Live3DAdjustments(
        width_scale=adj.width_scale,
        length_scale=adj.length_scale,
        offset_y=adj.offset_y,
        offset_x=adj.offset_x,
        chest_depth=1.0,
        enable_lighting_match=adj.enable_lighting_match,
        show_wireframe=False,
    )


def _draw_live_overlay_and_hud(
    vis_bgr: np.ndarray,
    *,
    crop_portrait: bool,
    countdown_seconds: int | None,
    live_enabled: bool,
    live_applied: bool,
    pose_detected: bool,
    fps: float,
    total_ms: float,
    pose_ms: float,
    warp_ms: float,
    render_mode: str = "3D-GL",
    yaw_deg: float = 0.0,
    hips_estimated: bool = False,
) -> Image.Image:
    """Draw 2:3 portrait guide, optional countdown badge, and 3D Live FPS / latency HUD."""
    height, width = vis_bgr.shape[:2]

    if crop_portrait:
        x0, y0, x1, y1 = compute_portrait_crop_box(width, height)
        if x0 > 0 or x1 < width:
            if x0 > 0:
                vis_bgr[:, :x0] = (vis_bgr[:, :x0].astype(np.uint16) * 90 // 255).astype(np.uint8)
            if x1 < width:
                vis_bgr[:, x1:] = (vis_bgr[:, x1:].astype(np.uint16) * 90 // 255).astype(np.uint8)

        accent_bgr = (165, 220, 80) if (not live_enabled or live_applied) else (90, 200, 255)
        cv2.rectangle(vis_bgr, (x0, y0), (x1 - 1, y1 - 1), accent_bgr, 2)
        corner = max(18, min(width, height) // 14)
        thick = 3
        cv2.line(vis_bgr, (x0, y0), (x0 + corner, y0), accent_bgr, thick)
        cv2.line(vis_bgr, (x0, y0), (x0, y0 + corner), accent_bgr, thick)
        cv2.line(vis_bgr, (x1 - 1, y0), (x1 - 1 - corner, y0), accent_bgr, thick)
        cv2.line(vis_bgr, (x1 - 1, y0), (x1 - 1, y0 + corner), accent_bgr, thick)
        cv2.line(vis_bgr, (x0, y1 - 1), (x0 + corner, y1 - 1), accent_bgr, thick)
        cv2.line(vis_bgr, (x0, y1 - 1), (x0, y1 - 1 - corner), accent_bgr, thick)
        cv2.line(vis_bgr, (x1 - 1, y1 - 1), (x1 - 1 - corner, y1 - 1), accent_bgr, thick)
        cv2.line(vis_bgr, (x1 - 1, y1 - 1), (x1 - 1, y1 - 1 - corner), accent_bgr, thick)

    if live_enabled:
        if live_applied:
            extra = f" | Yaw {yaw_deg:+.0f}d" + (" [Close]" if hips_estimated else "")
            step_lbl = "GL" if render_mode == "3D-GL" else "2D"
            hud_text = f"{render_mode} {fps:4.1f} FPS | {total_ms:4.1f}ms (Pose {pose_ms:.1f}+{step_lbl} {warp_ms:.1f}){extra}"
            hud_color = (140, 245, 160)
        elif render_mode == "LOADING":
            hud_text = f"CAM {fps:4.1f} FPS | Dang khoi tao MediaPipe 3D..."
            hud_color = (90, 210, 255)
        elif not pose_detected:
            hud_text = f"{render_mode} {fps:4.1f} FPS | {total_ms:4.1f}ms | Dang tim nguoi/vai..."
            hud_color = (90, 210, 255)
        else:
            hud_text = f"{render_mode} {fps:4.1f} FPS | {total_ms:4.1f}ms | Chua chon ao"
            hud_color = (90, 210, 255)
    else:
        hud_text = f"CAM {fps:4.1f} FPS | Proc {total_ms:4.1f}ms"
        hud_color = (220, 230, 240)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48 if width >= 720 else 0.40
    (tw, th), baseline = cv2.getTextSize(hud_text, font, font_scale, 1)
    pad_x, pad_y = 8, 6
    bx0, by0 = 10, 10
    bx1 = min(width - 10, bx0 + tw + pad_x * 2)
    by1 = min(height - 10, by0 + th + baseline + pad_y * 2)
    cv2.rectangle(vis_bgr, (bx0, by0), (bx1, by1), (18, 22, 28), -1)
    cv2.rectangle(vis_bgr, (bx0, by0), (bx1, by1), hud_color, 1)
    cv2.putText(vis_bgr, hud_text, (bx0 + pad_x, by0 + pad_y + th), font, font_scale, hud_color, 1, cv2.LINE_AA)

    if countdown_seconds is not None and countdown_seconds > 0:
        cx, cy = width // 2, height // 2
        radius = max(44, min(width, height) // 7)
        cv2.circle(vis_bgr, (cx, cy), radius, (22, 24, 30), -1)
        cv2.circle(vis_bgr, (cx, cy), radius, (90, 210, 255), 4)
        label = str(countdown_seconds)
        scale = max(1.6, min(width, height) / 220.0)
        (cw, ch), _ = cv2.getTextSize(label, font, scale, 4)
        cv2.putText(vis_bgr, label, (cx - cw // 2, cy + ch // 2), font, scale, (255, 255, 255), 4, cv2.LINE_AA)

    rgb = np.ascontiguousarray(vis_bgr[:, :, ::-1])
    return Image.fromarray(rgb, mode="RGB")


class LiveTryOnPipeline:
    """Single-frame real-time 3D ModernGL Live Try-On processor (with automatic 2D CPU fallback).

    - Chế độ mặc định (`use_3d=True`): MediaPipe 3D Pose -> One-Euro 3D Filter ->
      6-Bone LBS 3D Garment Mesh -> ModernGL Offscreen GPU Render (Z-buffer neck occlusion + shading).
    - Tự động chuyển về 2D Mesh Warp nếu máy không có OpenGL 3.3 khả dụng.
    """

    def __init__(
        self,
        *,
        weights_dir: str | Path | None = None,
        auto_download_pose_model: bool = True,
        tracker: MediaPipePoseTracker | None = None,
        use_3d: bool = True,
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser() if weights_dir else None
        self.auto_download_pose_model = auto_download_pose_model
        self.use_3d = bool(use_3d)
        self._tracker = tracker
        self._gl_renderer: ModernGLGarmentRenderer | None = ModernGLGarmentRenderer() if self.use_3d else None

        self._smoother_img = PoseLandmarkSmoother(
            min_cutoff=1.6, beta=0.018, d_cutoff=1.0, z_min_cutoff=0.9, min_confidence=0.18
        )
        self._smoother_world = PoseLandmarkSmoother(
            min_cutoff=1.1, beta=0.012, d_cutoff=1.0, z_min_cutoff=0.75, min_confidence=0.18
        )
        self._tracker_init_thread: threading.Thread | None = None
        self._tracker_init_error: str | None = None

        self._garment_3d_cache: dict[tuple[str, str], PreparedGarment3D] = {}
        self._garment_2d_cache: dict[tuple[str, str], PreparedGarment] = {}
        self._active_garment_3d: PreparedGarment3D | None = None
        self._active_garment_2d: PreparedGarment | None = None
        self._active_garment_src: Image.Image | str | Path | None = None
        self._active_garment_key: str | None = None
        self._active_category: str = "tops"
        self._lock = threading.Lock()

        # Telemetry gần nhất (đọc được sau mỗi process_bgr)
        self.active_render_mode: str = "3D-GL" if self.use_3d else "2D-CPU"
        self.gl_fallback_reason: str | None = None
        self.last_yaw_deg: float = 0.0
        self.last_hips_estimated: bool = False

    @property
    def gl_renderer_name(self) -> str:
        if self._gl_renderer is not None:
            return self._gl_renderer.renderer_name
        return "2D-CPU"

    def start_tracker_async(self) -> bool:
        """Non-blocking background MediaPipe init so camera preview streams immediately (< 1s)."""
        if self._tracker is not None:
            return True
        if self._tracker_init_error is not None:
            raise RuntimeError(self._tracker_init_error)
        if self._tracker_init_thread is None:
            def _load() -> None:
                try:
                    self._ensure_tracker()
                except Exception as exc:
                    self._tracker_init_error = str(exc)

            self._tracker_init_thread = threading.Thread(target=_load, name="MoriPoseInit", daemon=True)
            self._tracker_init_thread.start()
        return self._tracker is not None

    def _ensure_tracker(self) -> MediaPipePoseTracker:
        if self._tracker is None:
            model_path = (
                ensure_pose_landmarker_model(weights_dir=self.weights_dir)
                if self.auto_download_pose_model
                else resolve_pose_landmarker_model(weights_dir=self.weights_dir)
            )
            if model_path is None:
                raise FileNotFoundError(
                    "Không tìm thấy `pose_landmarker_lite.task` trong thư mục weights/live."
                )
            self._tracker = MediaPipePoseTracker(model_path=model_path)
        return self._tracker

    def set_garment(
        self,
        garment_image: Image.Image | str | Path | None,
        *,
        category: str = "tops",
        cache_key: str | None = None,
        chest_depth: float = 1.0,
    ) -> PreparedGarment3D | PreparedGarment | None:
        """Prepare & cache a flat-lay garment once (CPU-only, safe to call from UI/background threads)."""
        if garment_image is None:
            with self._lock:
                self._active_garment_3d = None
                self._active_garment_2d = None
                self._active_garment_src = None
                self._active_garment_key = None
                self._active_category = category
            return None

        key_str = cache_key or (
            str(Path(garment_image).resolve()) if isinstance(garment_image, (str, Path)) else f"mem:{id(garment_image)}"
        )
        cache_id = (key_str, category)

        if self.use_3d:
            with self._lock:
                cached3d = self._garment_3d_cache.get(cache_id)
            if cached3d is None:
                prepared3d = build_uv_texture_atlas(garment_image, category=category, chest_depth=chest_depth)
                with self._lock:
                    if len(self._garment_3d_cache) >= 16:
                        self._garment_3d_cache.clear()
                    self._garment_3d_cache[cache_id] = prepared3d
                    cached3d = prepared3d
            with self._lock:
                self._active_garment_3d = cached3d
                self._active_garment_src = garment_image
                self._active_garment_key = key_str
                self._active_category = category
            return cached3d

        with self._lock:
            cached2d = self._garment_2d_cache.get(cache_id)
        if cached2d is None:
            prepared2d = prepare_flatlay_garment(garment_image, category=category)
            with self._lock:
                if len(self._garment_2d_cache) >= 16:
                    self._garment_2d_cache.clear()
                self._garment_2d_cache[cache_id] = prepared2d
                cached2d = prepared2d
        with self._lock:
            self._active_garment_2d = cached2d
            self._active_garment_src = garment_image
            self._active_garment_key = key_str
            self._active_category = category
        return cached2d

    def _ensure_fallback_2d_garment(self) -> PreparedGarment | None:
        with self._lock:
            if self._active_garment_2d is not None:
                return self._active_garment_2d
            src = self._active_garment_src
            key = self._active_garment_key
            cat = self._active_category
        if src is None or key is None:
            return None
        prep = prepare_flatlay_garment(src, category=cat)
        with self._lock:
            self._garment_2d_cache[(key, cat)] = prep
            self._active_garment_2d = prep
        return prep

    def reset_smoothing(self) -> None:
        self._smoother_img.reset()
        self._smoother_world.reset()

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        adjustments: Live3DAdjustments | LiveAdjustments | None = None,
        timestamp_s: float | None = None,
    ) -> tuple[np.ndarray, float, float, bool, bool]:
        """Run 3D pose tracking + One-Euro 3D smoothing + ModernGL 3D cloth render on a BGR frame.

        Returns `(output_bgr, pose_ms, render_ms, live_applied, pose_detected)`.
        """
        adj3d = _coerce_3d_adjustments(adjustments)

        with self._lock:
            garment3d = self._active_garment_3d
            garment2d = self._active_garment_2d

        tracker = self._ensure_tracker()
        now_s = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        pose_raw: PoseFrame = tracker.detect_bgr(frame_bgr, timestamp_ms=int(now_s * 1000.0))

        if not pose_raw.detected:
            return frame_bgr, pose_raw.inference_ms, 0.0, False, False

        # Làm mượt 3D trên tọa độ khung hình + tọa độ metric world_landmarks (chống rung góc yaw)
        raw_3d = pose_raw.landmarks_3d or {k: (pt[0], pt[1], 0.0) for k, pt in pose_raw.landmarks.items()}
        smooth_3d, smooth_confs = self._smoother_img.update_3d(raw_3d, pose_raw.confidences, now_s)
        smooth_2d = {k: (pt[0], pt[1]) for k, pt in smooth_3d.items()}

        smooth_world: dict[str, tuple[float, float, float]] = {}
        if pose_raw.world_landmarks:
            smooth_world, _ = self._smoother_world.update_3d(pose_raw.world_landmarks, pose_raw.confidences, now_s)

        smooth_pose = PoseFrame(
            detected=bool(smooth_2d),
            landmarks=smooth_2d,
            confidences=smooth_confs,
            frame_size=pose_raw.frame_size,
            inference_ms=pose_raw.inference_ms,
            landmarks_3d=smooth_3d,
            world_landmarks=smooth_world,
        )

        # ==================== NHÁNH 3D MODERNGL GPU ====================
        if self.use_3d and garment3d is not None and self._gl_renderer is not None:
            # Nếu người dùng kéo thanh trượt "Phồng ngực 3D", chỉ tái tạo lưới nhẹ (< 1.5 ms),
            # giữ nguyên UV Texture Atlas (không tách nền lại và không nạp lại texture GPU!)
            if abs(adj3d.chest_depth - garment3d.chest_depth) > 0.015:
                if garment3d.category == "bottoms":
                    new_mesh = build_bottoms_garment_mesh_3d(chest_depth=adj3d.chest_depth)
                else:
                    new_mesh = build_top_garment_mesh_3d(
                        category=garment3d.category,
                        sleeve_type=garment3d.sleeve_type,  # type: ignore[arg-type]
                        chest_depth=adj3d.chest_depth,
                    )
                garment3d = PreparedGarment3D(
                    mesh=new_mesh,
                    atlas_rgba=garment3d.atlas_rgba,
                    dominant_rgb=garment3d.dominant_rgb,
                    mean_luminance=garment3d.mean_luminance,
                    category=garment3d.category,
                    sleeve_type=garment3d.sleeve_type,
                    chest_depth=adj3d.chest_depth,
                )
                with self._lock:
                    self._active_garment_3d = garment3d

            rig = estimate_body_rig_3d(smooth_pose, category=garment3d.category, adjustments=adj3d)
            if rig is None:
                return frame_bgr, pose_raw.inference_ms, 0.0, False, True

            self.last_yaw_deg = rig.yaw_deg
            self.last_hips_estimated = rig.hips_estimated

            try:
                out_bgr, render_ms, applied = self._gl_renderer.render_and_composite(
                    frame_bgr, garment3d, rig, adj3d
                )
                self.active_render_mode = "3D-GL"
                return out_bgr, pose_raw.inference_ms, render_ms, applied, True
            except Exception as gl_exc:
                # Dự phòng an toàn sang 2D CPU nếu driver không tạo được OpenGL 3.3
                self.gl_fallback_reason = str(gl_exc)
                self._gl_renderer.close()
                self._gl_renderer = None
                self.use_3d = False
                self.active_render_mode = "2D-CPU"
                garment2d = self._ensure_fallback_2d_garment()

        # ==================== NHÁNH DỰ PHÒNG 2D CPU ====================
        if garment2d is None:
            return frame_bgr, pose_raw.inference_ms, 0.0, False, True

        adj2d = LiveAdjustments(
            width_scale=adj3d.width_scale,
            length_scale=adj3d.length_scale,
            offset_y=adj3d.offset_y,
            offset_x=adj3d.offset_x,
            enable_lighting_match=adj3d.enable_lighting_match,
        )
        self.active_render_mode = "2D-CPU"
        out_bgr, warp_ms, applied = warp_and_blend_garment(frame_bgr, garment2d, smooth_pose, adj2d)
        return out_bgr, pose_raw.inference_ms, warp_ms, applied, True

    def close(self) -> None:
        if self._tracker_init_thread is not None and self._tracker_init_thread.is_alive():
            self._tracker_init_thread.join(timeout=2.0)
        self._tracker_init_thread = None
        self._tracker_init_error = None
        if self._gl_renderer is not None:
            self._gl_renderer.close()
            self._gl_renderer = None
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None


def _open_fast_camera(camera_index: int) -> tuple[cv2.VideoCapture | None, str]:
    """Open webcam preferring CAP_MSMF (3x faster than CAP_DSHOW's YUY2 7.5 FPS lock on Windows)."""
    backends: list[tuple[int | None, str]] = [
        (getattr(cv2, "CAP_MSMF", None), "MSMF"),
        (getattr(cv2, "CAP_DSHOW", None), "DSHOW"),
        (None, "DEFAULT"),
    ]
    for backend, name in backends:
        try:
            cap = cv2.VideoCapture(camera_index, backend) if backend is not None else cv2.VideoCapture(camera_index)
        except Exception:
            continue
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            return cap, name
        try:
            cap.release()
        except Exception:
            pass
    return None, "NONE"


class CameraLiveWorker:
    """2-thread pipelined Webcam Capture + 3D ModernGL Render worker (queue maxsize=1)."""

    def __init__(
        self,
        camera_index: int = 0,
        *,
        weights_dir: str | Path | None = None,
        mirror: bool = True,
        crop_portrait: bool = True,
        live_enabled: bool = False,
        adjustments: Live3DAdjustments | LiveAdjustments | None = None,
        use_3d: bool = True,
    ) -> None:
        self.camera_index = int(camera_index)
        self.weights_dir = weights_dir
        self.use_3d = bool(use_3d)
        self._pipeline = LiveTryOnPipeline(weights_dir=weights_dir, use_3d=self.use_3d)
        self._state_lock = threading.Lock()
        self._mirror = bool(mirror)
        self._crop_portrait = bool(crop_portrait)
        self._live_enabled = bool(live_enabled)
        self._countdown_seconds: int | None = None
        self._adjustments: Live3DAdjustments = _coerce_3d_adjustments(adjustments)

        self._queue: queue.Queue[LiveFramePacket] = queue.Queue(maxsize=1)
        self._capture_lock = threading.Lock()
        self._latest_raw_bgr: np.ndarray | None = None
        self._latest_capture_ts: float = 0.0
        self._latest_frame_seq: int = 0
        self._cam_fps: float = 0.0
        self._backend_name: str = "NONE"

        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()
        self._open_event = threading.Event()
        self._opened_ok = False
        self._open_error: str | None = None
        self._capture_thread: threading.Thread | None = None
        self._render_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return (
            self._capture_thread is not None
            and self._capture_thread.is_alive()
            and not self._stop_event.is_set()
        )

    @property
    def open_error(self) -> str | None:
        return self._open_error

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def start(self, wait_timeout: float = 8.0) -> bool:
        self.stop()
        # Bảo đảm pipeline sẵn sàng tạo OpenGL context mới trên đúng luồng render mới
        if self.use_3d and self._pipeline._gl_renderer is None:
            self._pipeline._gl_renderer = ModernGLGarmentRenderer()
            self._pipeline.use_3d = True

        self._stop_event.clear()
        self._open_event.clear()
        self._frame_ready.clear()
        self._opened_ok = False
        self._open_error = None
        self._latest_frame_seq = 0

        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="MoriCamCapture", daemon=True
        )
        self._capture_thread.start()
        self._open_event.wait(timeout=wait_timeout)
        if not self._opened_ok:
            self.stop()
            return False

        self._render_thread = threading.Thread(
            target=self._render_loop, name="MoriCamRender3D", daemon=True
        )
        self._render_thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_ready.set()
        if self._render_thread is not None and self._render_thread.is_alive():
            self._render_thread.join(timeout=3.0)
        self._render_thread = None
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        self._capture_thread = None
        self._drain_queue()

    def close(self) -> None:
        self.stop()
        # Nếu render thread chưa chạy hoặc còn giữ tracker, giải phóng an toàn
        self._pipeline.close()

    def set_mirror(self, value: bool) -> None:
        with self._state_lock:
            changed = self._mirror != bool(value)
            self._mirror = bool(value)
        if changed:
            self._pipeline.reset_smoothing()

    def set_crop_portrait(self, value: bool) -> None:
        with self._state_lock:
            self._crop_portrait = bool(value)

    def set_live_enabled(self, value: bool) -> None:
        with self._state_lock:
            changed = self._live_enabled != bool(value)
            self._live_enabled = bool(value)
        if changed:
            self._pipeline.reset_smoothing()

    def set_countdown(self, seconds: int | None) -> None:
        with self._state_lock:
            self._countdown_seconds = seconds

    def set_adjustments(self, adjustments: Live3DAdjustments | LiveAdjustments) -> None:
        coerced = _coerce_3d_adjustments(adjustments)
        with self._state_lock:
            self._adjustments = coerced

    def set_garment(
        self,
        garment_image: Image.Image | str | Path | None,
        *,
        category: str = "tops",
        cache_key: str | None = None,
    ) -> PreparedGarment3D | PreparedGarment | None:
        with self._state_lock:
            depth = self._adjustments.chest_depth
        return self._pipeline.set_garment(
            garment_image, category=category, cache_key=cache_key, chest_depth=depth
        )

    def get_latest_packet(self) -> LiveFramePacket | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def get_latest_raw_bgr(self) -> np.ndarray | None:
        with self._capture_lock:
            return None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _push_latest(self, packet: LiveFramePacket) -> None:
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            pass

    def _capture_loop(self) -> None:
        cap, backend_name = _open_fast_camera(self.camera_index)
        if cap is None:
            self._opened_ok = False
            self._open_error = f"Không mở được Camera {self.camera_index}."
            self._open_event.set()
            return

        self._backend_name = backend_name
        self._opened_ok = True
        self._open_event.set()

        cap_times: deque[float] = deque(maxlen=24)
        try:
            while not self._stop_event.is_set():
                ok, raw_bgr = cap.read()
                if not ok or raw_bgr is None:
                    time.sleep(0.005)
                    continue
                now = time.perf_counter()
                cap_times.append(now)
                cam_fps = 0.0
                if len(cap_times) >= 2:
                    span = cap_times[-1] - cap_times[0]
                    cam_fps = (len(cap_times) - 1) / span if span > 1e-4 else 0.0
                with self._capture_lock:
                    self._latest_raw_bgr = raw_bgr
                    self._latest_capture_ts = now
                    self._latest_frame_seq += 1
                    self._cam_fps = cam_fps
                self._frame_ready.set()
        finally:
            try:
                cap.release()
            except Exception:
                pass

    def _render_loop(self) -> None:
        display_times: deque[float] = deque(maxlen=24)
        last_seq = -1

        try:
            while not self._stop_event.is_set():
                self._frame_ready.wait(timeout=0.08)
                self._frame_ready.clear()
                if self._stop_event.is_set():
                    break

                with self._capture_lock:
                    seq = self._latest_frame_seq
                    raw_bgr = self._latest_raw_bgr
                    cap_ts = self._latest_capture_ts
                    cam_fps = self._cam_fps

                if raw_bgr is None or seq == last_seq:
                    continue
                last_seq = seq

                t_proc_start = time.perf_counter()
                with self._state_lock:
                    mirror = self._mirror
                    crop_portrait = self._crop_portrait
                    live_enabled = self._live_enabled
                    countdown = self._countdown_seconds
                    a = self._adjustments
                    adj = Live3DAdjustments(
                        width_scale=a.width_scale,
                        length_scale=a.length_scale,
                        offset_y=a.offset_y,
                        offset_x=a.offset_x,
                        chest_depth=a.chest_depth,
                        enable_lighting_match=a.enable_lighting_match,
                        show_wireframe=a.show_wireframe,
                    )

                vis_bgr = np.ascontiguousarray(raw_bgr[:, ::-1, :3]) if mirror else raw_bgr[:, :, :3].copy()

                pose_ms = 0.0
                render_ms = 0.0
                live_applied = False
                pose_detected = False
                err_msg: str | None = None

                if live_enabled:
                    try:
                        if not self._pipeline.start_tracker_async():
                            render_mode = "LOADING"
                        else:
                            vis_bgr, pose_ms, render_ms, live_applied, pose_detected = self._pipeline.process_bgr(
                                vis_bgr,
                                adjustments=adj,
                                timestamp_s=cap_ts,
                            )
                            render_mode = self._pipeline.active_render_mode
                    except Exception as exc:
                        err_msg = str(exc)
                        render_mode = self._pipeline.active_render_mode
                else:
                    render_mode = self._pipeline.active_render_mode

                now_end = time.perf_counter()
                proc_ms = (now_end - t_proc_start) * 1000.0
                display_times.append(now_end)
                if len(display_times) >= 2:
                    span = display_times[-1] - display_times[0]
                    fps = (len(display_times) - 1) / span if span > 1e-4 else 0.0
                else:
                    fps = cam_fps

                yaw_deg = self._pipeline.last_yaw_deg
                hips_est = self._pipeline.last_hips_estimated

                preview_rgb = _draw_live_overlay_and_hud(
                    vis_bgr,
                    crop_portrait=crop_portrait,
                    countdown_seconds=countdown,
                    live_enabled=live_enabled,
                    live_applied=live_applied,
                    pose_detected=pose_detected,
                    fps=fps,
                    total_ms=proc_ms,
                    pose_ms=pose_ms,
                    warp_ms=render_ms,
                    render_mode=render_mode,
                    yaw_deg=yaw_deg,
                    hips_estimated=hips_est,
                )

                self._push_latest(
                    LiveFramePacket(
                        preview_rgb=preview_rgb,
                        raw_bgr=raw_bgr,
                        fps=fps,
                        total_ms=proc_ms,
                        pose_ms=pose_ms,
                        warp_ms=render_ms,
                        live_applied=live_applied,
                        pose_detected=pose_detected,
                        error_message=err_msg,
                        cam_fps=cam_fps,
                        render_mode=render_mode,
                        yaw_deg=yaw_deg,
                        hips_estimated=hips_est,
                    )
                )
        finally:
            # Giải phóng OpenGL context & MediaPipe trên ĐÚNG luồng render đã tạo ra chúng!
            self._pipeline.close()
