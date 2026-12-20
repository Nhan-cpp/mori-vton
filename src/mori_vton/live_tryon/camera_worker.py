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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Tránh độ trễ 5-10 giây khi mở webcam qua Windows Media Foundation (CAP_MSMF)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
from PIL import Image

from ..app_paths import compute_portrait_crop_box
from .garment_mesh import (
    BodyProportionMemory,
    BodyRig3D,
    Live3DAdjustments,
    build_bottoms_garment_mesh_3d,
    build_top_garment_mesh_3d,
    estimate_body_rig_3d,
)
from .garment_prep import PreparedGarment, prepare_flatlay_garment
from .gl_renderer import ModernGLGarmentRenderer, _estimate_scene_lighting, composite_bgr_alpha
from .occlusion import LimbSegment, carve_alpha, limb_segments
from .pose_tracker import (
    MediaPipePoseTracker,
    PoseFrame,
    ensure_pose_landmarker_model,
    resolve_pose_landmarker_model,
)
from .smoothing import PoseLandmarkSmoother, RobustFilterConfig, RobustPoseFilter
from .uv_mapper import PreparedGarment3D, build_uv_texture_atlas
from .warper import LiveAdjustments, body_anchors_2d, warp_and_blend_garment, warp_garment_layer


@dataclass
class LiveConfig:
    """Behaviour switches of the live pipeline. Defaults = V2; `LiveConfig.legacy()` = V1 (479b5cf).

    Mọi giá trị mặc định được chọn bằng LiveBench (bench/live, xem docs/livebench.md).
    """

    robust_filter: bool = True  # One-Euro bất biến tỉ lệ + cổng ngoại lai + sửa tráo trái/phải
    filter_min_cutoff: float = 1.6
    filter_beta: float = 3.2
    scale_filter: bool = True  # lọc riêng chiều rộng vai (chống áo "phồng xẹp")
    scale_min_cutoff: float = 1.0
    scale_beta: float = 0.8
    gate_mult: float = 1.0
    filter_glide: bool = True  # sau khi rớt khung: áo lướt về chỗ mới trong vài khung, không nhảy cóc
    hold_seconds: float = 0.30  # giữ áo khi detector rớt khung ngắn
    fade_seconds: float = 0.12
    hold_min_track: int = 1  # chỉ giữ khi đã bám ổn định ít nhất chừng này khung liên tiếp
    hold_max_speed: float = 1.5  # ... và thân đang gần đứng yên (chiều rộng vai / giây)
    hold_min_ncc: float = 0.8  # ... và ảnh vùng áo vẫn giống khung bám cuối (NCC, bất biến độ sáng)
    limb_occlusion: bool = True  # cẳng tay/bàn tay (theo kiểu tay áo) luôn lộ trên áo
    occlusion_min_conf: float = 0.35
    occlusion_behind_margin: float = 0.15
    occlusion_guided: bool = True  # tinh biên mặt nạ tay theo mép ảnh camera (guided filter)
    occlusion_guided_r: float = 0.05  # bán kính lọc theo chiều rộng vai
    bottoms_2d: bool = True  # quần/váy dùng lưới 2D (đúng khe chân) thay cho ống 3D
    proportion_memory: bool = True  # tỉ lệ thân của chính người dùng khi mất hông
    arm_depth_scale: float = 1.0
    arm_depth_relative: bool = True
    light_smoothing_s: float = 0.25  # lọc thời gian cho cân sáng (chống nhấp nháy màu áo)
    premultiplied_edges: bool = True

    @staticmethod
    def legacy() -> "LiveConfig":
        return LiveConfig(
            robust_filter=False,
            scale_filter=False,
            hold_seconds=0.0,
            limb_occlusion=False,
            bottoms_2d=False,
            proportion_memory=False,
            arm_depth_scale=0.20,
            arm_depth_relative=False,
            light_smoothing_s=0.0,
            premultiplied_edges=False,
        )


@dataclass
class LiveResult:
    out_bgr: np.ndarray
    pose_ms: float
    render_ms: float
    applied: bool
    pose_detected: bool
    alpha: np.ndarray | None = None  # float32 [0,1] của lớp áo trong ROI (sau khoét tay/mờ dần)
    roi: tuple[int, int, int, int] | None = None
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)
    held: bool = False  # áo đang được giữ từ khung trước (detector rớt khung)
    render_mode: str = "3D-GL"
    yaw_deg: float = 0.0
    hips_estimated: bool = False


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


def _spine_from_anchors(anchors: dict[str, tuple[float, float]] | None) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """(shoulder midpoint, hip center) in image px from body anchors, or None."""
    if not anchors or "sh_l" not in anchors or "sh_r" not in anchors or "hip_c" not in anchors:
        return None
    (lx, ly), (rx, ry) = anchors["sh_l"], anchors["sh_r"]
    return (0.5 * (lx + rx), 0.5 * (ly + ry)), anchors["hip_c"]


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

    - Chế độ mặc định (`use_3d=True`): MediaPipe 3D Pose -> bộ lọc landmark -> 6-Bone LBS 3D Garment
      Mesh -> ModernGL Offscreen GPU Render (Z-buffer che cổ) -> khoét tay -> ghép ảnh.
    - Tự động chuyển về 2D Mesh Warp nếu máy không có OpenGL 3.3 khả dụng; quần/váy dùng 2D (V2).
    - `config=LiveConfig.legacy()` tái hiện đúng hành vi V1 (commit 479b5cf).
    """

    def __init__(
        self,
        *,
        weights_dir: str | Path | None = None,
        auto_download_pose_model: bool = True,
        tracker: MediaPipePoseTracker | None = None,
        use_3d: bool = True,
        config: LiveConfig | None = None,
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser() if weights_dir else None
        self.auto_download_pose_model = auto_download_pose_model
        self.use_3d = bool(use_3d)
        self.config = config or LiveConfig()
        self._tracker = tracker
        self._gl_renderer: ModernGLGarmentRenderer | None = ModernGLGarmentRenderer() if self.use_3d else None

        self._smoother_img = PoseLandmarkSmoother(
            min_cutoff=1.6, beta=0.018, d_cutoff=1.0, z_min_cutoff=0.9, min_confidence=0.18
        )
        self._smoother_world = PoseLandmarkSmoother(
            min_cutoff=1.1, beta=0.012, d_cutoff=1.0, z_min_cutoff=0.75, min_confidence=0.18
        )
        self._pose_filter = RobustPoseFilter(
            RobustFilterConfig(
                min_cutoff=self.config.filter_min_cutoff,
                beta=self.config.filter_beta,
                scale_filter=self.config.scale_filter,
                scale_min_cutoff=self.config.scale_min_cutoff,
                scale_beta=self.config.scale_beta,
                gate_mult=self.config.gate_mult,
                glide_after_gap=self.config.filter_glide,
            )
        )
        self._memory = BodyProportionMemory()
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

        # Trạng thái thời gian của V2: khung tốt gần nhất (để giữ áo khi rớt khung) và ánh sáng đã lọc
        self._last_good: dict[str, Any] | None = None
        self._light: tuple[float, np.ndarray, float] | None = None  # (gain, tint_rgb, t)
        self._track_frames = 0  # số khung render bình thường liên tiếp
        self._mid_hist: deque[tuple[float, float, float, float]] = deque(maxlen=2)  # (t, x, y, vai)
        self._hold_ref: tuple[tuple[int, int, int, int], np.ndarray] | None = None  # (vùng, ảnh thu nhỏ)
        self._prev_applied = False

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
                self._last_good = None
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
                # Không để sót áo 2D của lựa chọn cũ (dùng khi rơi về 2D hoặc với quần/váy)
                self._active_garment_2d = self._garment_2d_cache.get(cache_id)
                self._active_garment_src = garment_image
                self._active_garment_key = key_str
                self._active_category = category
                self._last_good = None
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
            self._last_good = None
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
            if self._active_garment_key == key:
                self._garment_2d_cache[(key, cat)] = prep
                self._active_garment_2d = prep
        return prep

    def reset_smoothing(self) -> None:
        self._smoother_img.reset()
        self._smoother_world.reset()
        self._pose_filter.reset()
        self._memory.reset()
        self._last_good = None
        self._light = None
        self._track_frames = 0
        self._mid_hist.clear()
        self._hold_ref = None
        self._prev_applied = False

    # ------------------------------------------------------------------ V2 frame processing
    def _smooth_pose(self, pose_raw: PoseFrame, now_s: float) -> PoseFrame:
        raw_3d = pose_raw.landmarks_3d or {k: (pt[0], pt[1], 0.0) for k, pt in pose_raw.landmarks.items()}
        if self.config.robust_filter:
            smooth_3d, smooth_confs, _swapped = self._pose_filter.update(raw_3d, pose_raw.confidences, now_s)
        else:
            smooth_3d, smooth_confs = self._smoother_img.update_3d(raw_3d, pose_raw.confidences, now_s)
        smooth_2d = {k: (pt[0], pt[1]) for k, pt in smooth_3d.items()}
        smooth_world: dict[str, tuple[float, float, float]] = {}
        if pose_raw.world_landmarks:
            smooth_world, _ = self._smoother_world.update_3d(pose_raw.world_landmarks, pose_raw.confidences, now_s)
        return PoseFrame(
            detected=bool(smooth_2d),
            landmarks=smooth_2d,
            confidences=smooth_confs,
            frame_size=pose_raw.frame_size,
            inference_ms=pose_raw.inference_ms,
            landmarks_3d=smooth_3d,
            world_landmarks=smooth_world,
        )

    def _scene_light(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int], mean_lum: float, now_s: float) -> tuple[float, np.ndarray]:
        """Ambient gain + RGB tint like V1, low-pass filtered over time (V2)."""
        gain, tint = _estimate_scene_lighting(frame_bgr, roi[0], roi[1], roi[2], roi[3], mean_lum)
        tint_v = np.asarray(tint, dtype=np.float32)
        tau = self.config.light_smoothing_s
        if self._light is not None and tau > 0:
            g0, t0_v, t_prev = self._light
            dt = max(0.0, now_s - t_prev)
            a = 1.0 - float(np.exp(-dt / tau)) if dt < 1.0 else 1.0
            gain = g0 + a * (gain - g0)
            tint_v = t0_v + a * (tint_v - t0_v)
        self._light = (float(gain), tint_v, now_s)
        return float(gain), tint_v

    def _carver(self, segments: list[LimbSegment], roi: tuple[int, int, int, int], frame_bgr: np.ndarray):
        if not segments:
            return None
        origin = (roi[0], roi[1])
        cfg = self.config
        guide = None
        radius = 0
        if cfg.occlusion_guided:
            guide = frame_bgr[roi[1] : roi[3], roi[0] : roi[2]]
            s = max(sg.radius / 0.115 for sg in segments)  # bán kính ống tỉ lệ với chiều rộng vai
            radius = int(max(2, min(12, round(cfg.occlusion_guided_r * s))))
        return lambda alpha: carve_alpha(alpha, origin, segments, guide_bgr=guide, guide_radius=radius)

    def _render_3d(
        self,
        frame_bgr: np.ndarray,
        garment3d: PreparedGarment3D,
        rig: BodyRig3D,
        adj3d: Live3DAdjustments,
        segments: list[LimbSegment],
        now_s: float,
        fade: float,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
        assert self._gl_renderer is not None
        smooth_light = self.config.light_smoothing_s > 0 and adj3d.enable_lighting_match
        layer = self._gl_renderer.render_layer(
            frame_bgr, garment3d, rig, adj3d,
            scene_gain=1.0 if smooth_light else None,
            scene_tint=(1.0, 1.0, 1.0) if smooth_light else None,
        )
        if layer is None:
            return None
        roi, rgba = layer
        color_bgr = cv2.cvtColor(np.ascontiguousarray(rgba), cv2.COLOR_RGBA2BGR)
        if smooth_light:
            gain, tint = self._scene_light(frame_bgr, roi, garment3d.mean_luminance, now_s)
            g = gain * tint  # thứ tự RGB
            color_bgr = cv2.multiply(color_bgr, (float(g[2]), float(g[1]), float(g[0]), 0.0))
        out, alpha = composite_bgr_alpha(
            frame_bgr, roi, color_bgr, np.ascontiguousarray(rgba[:, :, 3]),
            soften=not adj3d.show_wireframe,
            premultiplied=self.config.premultiplied_edges,
            carve=self._carver(segments, roi, frame_bgr),
            fade=fade,
        )
        return out, alpha, roi

    def _render_2d(
        self,
        frame_bgr: np.ndarray,
        garment2d: PreparedGarment,
        pose: PoseFrame,
        adj3d: Live3DAdjustments,
        segments: list[LimbSegment],
        fade: float,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
        adj2d = LiveAdjustments(
            width_scale=adj3d.width_scale,
            length_scale=adj3d.length_scale,
            offset_y=adj3d.offset_y,
            offset_x=adj3d.offset_x,
            enable_lighting_match=adj3d.enable_lighting_match,
        )
        layer = warp_garment_layer(frame_bgr, garment2d, pose, adj2d)
        if layer is None:
            return None
        roi, cloth_bgr, alpha_u8 = layer
        out, alpha = composite_bgr_alpha(
            frame_bgr, roi, cloth_bgr, alpha_u8, soften=True, sigma=0.7,
            premultiplied=self.config.premultiplied_edges,
            carve=self._carver(segments, roi, frame_bgr), fade=fade,
        )
        return out, alpha, roi

    @staticmethod
    def _thumb(frame_bgr: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray | None:
        x0, y0, x1, y1 = region
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        g = cv2.cvtColor(np.ascontiguousarray(frame_bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY)
        t = cv2.resize(g, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        return t - float(t.mean())

    def _note_good_frame(self, anchors: dict[str, tuple[float, float]], now_s: float,
                         frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> None:
        """Remember the torso midpoint and a thumbnail of the garment region of a normally rendered frame."""
        self._track_frames += 1
        if "sh_l" in anchors and "sh_r" in anchors:
            (lx, ly), (rx, ry) = anchors["sh_l"], anchors["sh_r"]
            self._mid_hist.append((now_s, 0.5 * (lx + rx), 0.5 * (ly + ry), max(1.0, float(np.hypot(rx - lx, ry - ly)))))
        if self.config.hold_min_ncc > -1.0:
            h, w = frame_bgr.shape[:2]
            x0, y0, x1, y1 = roi
            mx, my = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
            region = (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my))
            th = self._thumb(frame_bgr, region)
            self._hold_ref = (region, th) if th is not None else None

    def _scene_unchanged(self, frame_bgr: np.ndarray) -> bool:
        """Normalised cross-correlation of the garment region vs the last tracked frame (gain-invariant)."""
        if self.config.hold_min_ncc <= -1.0 or self._hold_ref is None:
            return True
        region, ref = self._hold_ref
        cur = self._thumb(frame_bgr, region)
        if cur is None:
            return False
        den = float(np.sqrt(float((ref * ref).sum()) * float((cur * cur).sum())))
        if den < 1e-6:
            return True  # vùng phẳng hoàn toàn: không có bằng chứng chuyển động
        return float((ref * cur).sum()) / den >= self.config.hold_min_ncc

    def _hold_allowed(self) -> bool:
        """Hold only a stable, near-stationary track: a static garment on a fast-moving person detaches."""
        cfg = self.config
        if self._track_frames < cfg.hold_min_track:
            return False
        if len(self._mid_hist) == 2:
            (t0, x0, y0, s0), (t1, x1, y1, s1) = self._mid_hist
            dt = t1 - t0
            if dt > 1e-4 and float(np.hypot(x1 - x0, y1 - y0)) / dt / (0.5 * (s0 + s1)) > cfg.hold_max_speed:
                return False
        return True

    def _hold(self, frame_bgr: np.ndarray, now_s: float, pose_ms: float, detected: bool) -> LiveResult:
        """Keep showing the last good garment briefly when tracking drops (V2), fading out at the end."""
        lg = self._last_good
        cfg = self.config
        empty = LiveResult(frame_bgr, pose_ms, 0.0, False, detected, render_mode=self.active_render_mode)
        allowed = self._hold_allowed()
        self._track_frames = 0
        if lg is None or cfg.hold_seconds <= 0:
            return empty
        if not lg.get("hold_ok", allowed) or not self._scene_unchanged(frame_bgr):
            # người đã di chuyển (ảnh vùng áo khác hẳn) hoặc vừa mới bám: không để áo "trôi" khỏi người
            self._last_good = None
            return empty
        lg["hold_ok"] = True  # đã quyết định giữ ở khung rớt đầu tiên: giữ tiếp tới hết hold_seconds
        age = now_s - lg["t"]
        with self._lock:
            same = lg["garment"] is (self._active_garment_3d if lg["mode"] == "3d" else self._active_garment_2d)
        if age < 0 or age > cfg.hold_seconds or not same:
            self._last_good = None
            return empty
        fade_start = max(0.0, cfg.hold_seconds - cfg.fade_seconds)
        fade = 1.0 if age <= fade_start else max(0.0, (cfg.hold_seconds - age) / max(1e-6, cfg.fade_seconds))
        t0 = time.perf_counter()
        if lg["mode"] == "3d" and self._gl_renderer is not None:
            res = self._render_3d(frame_bgr, lg["garment"], lg["rig"], lg["adj"], lg["segments"], now_s, fade)
        else:
            res = self._render_2d(frame_bgr, lg["garment"], lg["pose"], lg["adj"], lg["segments"], fade)
        if res is None:
            return empty
        out, alpha, roi = res
        return LiveResult(out, pose_ms, (time.perf_counter() - t0) * 1000.0, True, detected, alpha=alpha, roi=roi,
                          anchors=dict(lg["anchors"]), held=True, render_mode=self.active_render_mode,
                          yaw_deg=self.last_yaw_deg, hips_estimated=self.last_hips_estimated)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        adjustments: Live3DAdjustments | LiveAdjustments | None = None,
        timestamp_s: float | None = None,
    ) -> LiveResult:
        """Pose tracking + filtering + garment render + compositing for one BGR frame (V2 API)."""
        if self.config.robust_filter and not self._prev_applied:
            # Khung trước không hiện áo: không có gì để nối mượt, nên bắt đầu lọc lại từ quan sát mới
            # (tránh kéo áo từ vị trí cũ khi người đã đi chỗ khác trong lúc mất dấu).
            self._pose_filter.reset()
        res = self._process_frame(frame_bgr, adjustments=adjustments, timestamp_s=timestamp_s)
        self._prev_applied = bool(res.applied)
        return res

    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        adjustments: Live3DAdjustments | LiveAdjustments | None,
        timestamp_s: float | None,
    ) -> LiveResult:
        adj3d = _coerce_3d_adjustments(adjustments)
        cfg = self.config

        with self._lock:
            garment3d = self._active_garment_3d
            garment2d = self._active_garment_2d
            category = self._active_category

        tracker = self._ensure_tracker()
        now_s = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        pose_raw: PoseFrame = tracker.detect_bgr(frame_bgr, timestamp_ms=int(now_s * 1000.0))

        if not pose_raw.detected:
            return self._hold(frame_bgr, now_s, pose_raw.inference_ms, False)

        smooth_pose = self._smooth_pose(pose_raw, now_s)
        if garment3d is None and garment2d is None:
            return LiveResult(frame_bgr, pose_raw.inference_ms, 0.0, False, True, render_mode=self.active_render_mode)

        route_3d = (
            self.use_3d
            and garment3d is not None
            and self._gl_renderer is not None
            and not (cfg.bottoms_2d and garment3d.category == "bottoms")
        )

        # ==================== NHÁNH 3D MODERNGL GPU ====================
        if route_3d:
            assert garment3d is not None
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

            rig = estimate_body_rig_3d(
                smooth_pose,
                category=garment3d.category,
                adjustments=adj3d,
                memory=self._memory if cfg.proportion_memory else None,
                arm_depth_scale=cfg.arm_depth_scale,
                arm_depth_relative=cfg.arm_depth_relative,
            )
            if rig is None:
                return self._hold(frame_bgr, now_s, pose_raw.inference_ms, True)

            self.last_yaw_deg = rig.yaw_deg
            self.last_hips_estimated = rig.hips_estimated
            segments = (
                limb_segments(
                    smooth_pose,
                    shoulder_width_px=rig.shoulder_width_px,
                    sleeve_type=garment3d.sleeve_type,
                    category=garment3d.category,
                    min_conf=cfg.occlusion_min_conf,
                    behind_margin=cfg.occlusion_behind_margin,
                    spine=_spine_from_anchors(rig.anchors),
                )
                if cfg.limb_occlusion
                else []
            )
            t0 = time.perf_counter()
            try:
                res = self._render_3d(frame_bgr, garment3d, rig, adj3d, segments, now_s, 1.0)
                self.active_render_mode = "3D-GL"
            except Exception as gl_exc:
                # Dự phòng an toàn sang 2D CPU nếu driver không tạo được OpenGL 3.3
                self.gl_fallback_reason = str(gl_exc)
                self._gl_renderer.close()  # type: ignore[union-attr]
                self._gl_renderer = None
                self.use_3d = False
                self.active_render_mode = "2D-CPU"
                garment2d = self._ensure_fallback_2d_garment()
                res = None
                route_3d = False
            if route_3d:
                anchors = dict(rig.anchors or {})
                if res is None:
                    return LiveResult(frame_bgr, pose_raw.inference_ms, (time.perf_counter() - t0) * 1000.0, False, True,
                                      anchors=anchors, render_mode="3D-GL", yaw_deg=rig.yaw_deg, hips_estimated=rig.hips_estimated)
                out, alpha, roi = res
                self._last_good = {"t": now_s, "mode": "3d", "garment": garment3d, "rig": rig, "adj": adj3d,
                                   "segments": segments, "anchors": anchors}
                self._note_good_frame(anchors, now_s, frame_bgr, roi)
                return LiveResult(out, pose_raw.inference_ms, (time.perf_counter() - t0) * 1000.0, True, True,
                                  alpha=alpha, roi=roi, anchors=anchors, render_mode="3D-GL",
                                  yaw_deg=rig.yaw_deg, hips_estimated=rig.hips_estimated)

        # ==================== NHÁNH 2D CPU (dự phòng, hoặc quần/váy ở V2) ====================
        if garment2d is None:
            garment2d = self._ensure_fallback_2d_garment()
        if garment2d is None:
            return LiveResult(frame_bgr, pose_raw.inference_ms, 0.0, False, True, render_mode=self.active_render_mode)
        mode = "2D-CPU" if not self.use_3d or self._gl_renderer is None else "2D-MESH"
        self.active_render_mode = mode
        sh_w = self._pose_filter.scale if cfg.robust_filter else None
        if sh_w is None:
            ls, rs = smooth_pose.landmarks.get("left_shoulder"), smooth_pose.landmarks.get("right_shoulder")
            sh_w = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])) if ls and rs else 0.0
        if garment2d.category == "bottoms" and sh_w <= 1.0:
            lh, rh = smooth_pose.landmarks.get("left_hip"), smooth_pose.landmarks.get("right_hip")
            sh_w = float(np.hypot(lh[0] - rh[0], lh[1] - rh[1])) / 0.75 if lh and rh else 0.0
        t0 = time.perf_counter()
        anchors = body_anchors_2d(garment2d, smooth_pose)
        segments = (
            limb_segments(
                smooth_pose,
                shoulder_width_px=sh_w,
                sleeve_type=garment2d.sleeve_type,
                category=garment2d.category,
                min_conf=cfg.occlusion_min_conf,
                behind_margin=cfg.occlusion_behind_margin,
                spine=_spine_from_anchors(anchors),
            )
            if cfg.limb_occlusion
            else []
        )
        res2 = self._render_2d(frame_bgr, garment2d, smooth_pose, adj3d, segments, 1.0)
        if res2 is None:
            if not anchors:
                return self._hold(frame_bgr, now_s, pose_raw.inference_ms, True)
            return LiveResult(frame_bgr, pose_raw.inference_ms, (time.perf_counter() - t0) * 1000.0, False, True,
                              anchors=anchors, render_mode=mode)
        out, alpha, roi = res2
        self._last_good = {"t": now_s, "mode": "2d", "garment": garment2d, "pose": smooth_pose, "adj": adj3d,
                           "segments": segments, "anchors": anchors}
        self._note_good_frame(anchors, now_s, frame_bgr, roi)
        return LiveResult(out, pose_raw.inference_ms, (time.perf_counter() - t0) * 1000.0, True, True,
                          alpha=alpha, roi=roi, anchors=anchors, render_mode=mode)

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        adjustments: Live3DAdjustments | LiveAdjustments | None = None,
        timestamp_s: float | None = None,
    ) -> tuple[np.ndarray, float, float, bool, bool]:
        """Backward-compatible wrapper of `process_frame`.

        Returns `(output_bgr, pose_ms, render_ms, live_applied, pose_detected)`.
        """
        r = self.process_frame(frame_bgr, adjustments=adjustments, timestamp_s=timestamp_s)
        return r.out_bgr, r.pose_ms, r.render_ms, r.applied, r.pose_detected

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
