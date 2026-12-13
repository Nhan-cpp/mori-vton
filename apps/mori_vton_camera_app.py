#!/usr/bin/env python3
"""MORI VTON — Camera Try-On Desktop App (CustomTkinter + OpenCV + FASHN VTON 1.5).

Ứng dụng desktop thử nghiệm trên Windows GPU (tối ưu cho RTX 3060 6 GB BF16):
- Mở webcam trực tiếp kèm khung căn dáng dọc 2:3 và đếm ngược 3 giây.
- Tự động kiểm tra tư thế trên CPU (DWPose) trước khi chạy thử đồ.
- Hỗ trợ chuyển tức thì giữa Base FASHN 1.5 (Apache-2.0) và LoRA adapter (.safetensors)
  mà không cần nạp lại mô hình gốc.
- Hỗ trợ cờ `--smoke-test` (kiểm tra khởi động UI cho CI/build .exe) và `--benchmark`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

# PyInstaller --windowed đặt sys.stdout/sys.stderr = None trên Windows, khiến tqdm và
# logging.StreamHandler trong fashn_vton bị crash nếu không gán lại luồng ghi an toàn.
if sys.stdout is None or sys.stderr is None:
    try:
        _log_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
        _log_stream = (_log_dir / "mori_vton.log").open("a", encoding="utf-8", buffering=1)
    except OSError:
        _log_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _log_stream
    if sys.stderr is None:
        sys.stderr = _log_stream

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

# Bảo đảm tìm thấy src/mori_vton khi chạy trực tiếp từ repo (chưa đóng gói)
if not getattr(sys, "frozen", False):
    _SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

from mori_vton.demo_engine import (
    AppConfig,
    PoseCheckReport,
    TryOnDemoEngine,
    TryOnRunResult,
    build_comparison_strip,
    discover_garment_files,
    discover_lora_files,
    extract_person_pil_from_bgr,
    get_app_root,
    is_noncommercial_test_lora,
    is_valid_weights_dir,
    load_app_config,
    save_app_config,
)
from mori_vton.image_io import load_rgb_image
from mori_vton.live_tryon import (
    CameraLiveWorker,
    Live3DAdjustments,
    LiveTryOnPipeline,
    PreparedGarment3D,
    resolve_pose_landmarker_model,
)


def _fit_pil_for_box(image: Image.Image, max_w: int, max_h: int) -> Image.Image:
    scale = min(max_w / float(image.width), max_h / float(image.height))
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


class MoriVtonCameraApp(ctk.CTk):
    def __init__(self, *, autostart_camera: bool = True, preload_model: bool = True) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.app_root = get_app_root()
        self.config_data: AppConfig = load_app_config(self.app_root)
        self.output_dir = (
            self.app_root / "saved_tryons"
            if getattr(sys, "frozen", False)
            else self.app_root / "outputs" / "camera-demo"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.title("MORI VTON — Camera Try-On Studio")
        self.geometry("1380x860")
        self.minsize(1180, 740)

        # Runtime state
        self.engine: TryOnDemoEngine | None = (
            TryOnDemoEngine(self.config_data.weights_dir) if is_valid_weights_dir(self.config_data.weights_dir) else None
        )
        self.camera_worker: CameraLiveWorker | None = None
        self.camera_running = False
        self.show_live_view = True
        self.latest_frame_bgr = None
        self.countdown_remaining: int | None = None
        self._countdown_after_id: str | None = None
        self._camera_after_id: str | None = None
        self._last_live_error: str | None = None

        self.captured_person_pil: Image.Image | None = None
        self.selected_garment_path: Path | None = None
        self.selected_garment_pil: Image.Image | None = None
        self.last_pose_report: PoseCheckReport | None = None
        self.last_result: TryOnRunResult | None = None
        self.last_comparison_pil: Image.Image | None = None
        self.is_inferring = False
        self._infer_start_ts: float | None = None

        # Giữ tham chiếu CTkImage tránh GC
        self._person_ctk_img: ctk.CTkImage | None = None
        self._garment_ctk_img: ctk.CTkImage | None = None
        self._result_ctk_img: ctk.CTkImage | None = None

        self.garment_choices: dict[str, Path] = {}
        self.lora_choices: dict[str, Path] = {}

        self._build_ui()
        self._populate_initial_assets()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if autostart_camera:
            self.after(250, self._start_camera)
        if preload_model and self.engine is not None:
            self.after(600, self._preload_model_async)

    # ------------------------------------------------------------------ UI setup
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=4)
        self.grid_columnconfigure(1, weight=3)
        self.grid_columnconfigure(2, weight=4)
        self.grid_rowconfigure(1, weight=1)

        # Top status bar
        top = ctk.CTkFrame(self, corner_radius=0, fg_color="#141820")
        top.grid(row=0, column=0, columnspan=3, sticky="ew")
        top.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            top,
            text="MORI VTON  |  Camera Try-On Studio",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        title_lbl.grid(row=0, column=0, padx=16, pady=10, sticky="w")

        device_text = self.engine.get_device_summary() if self.engine else "Chưa tìm thấy weights"
        self.device_badge = ctk.CTkLabel(
            top,
            text=f"Thiết bị: {device_text}",
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
        )
        self.device_badge.grid(row=0, column=1, padx=12, pady=10, sticky="e")

        self.weights_btn = ctk.CTkButton(
            top,
            text="Chọn thư mục weights...",
            width=165,
            height=30,
            fg_color="#263042",
            hover_color="#334155",
            command=self._choose_weights_dir,
        )
        self.weights_btn.grid(row=0, column=2, padx=(4, 16), pady=10, sticky="e")

        # ==================== LEFT PANEL: CAMERA & PERSON ====================
        left = ctk.CTkFrame(self, corner_radius=12)
        left.grid(row=1, column=0, padx=(14, 7), pady=12, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        left_hdr = ctk.CTkFrame(left, fg_color="transparent")
        left_hdr.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="ew")
        left_hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            left_hdr,
            text="1. Camera & Ảnh người mẫu",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

        self.person_view_switch = ctk.CTkSegmentedButton(
            left_hdr,
            values=["Camera Live", "Ảnh đã chụp"],
            command=self._on_person_view_changed,
        )
        self.person_view_switch.set("Camera Live")
        self.person_view_switch.grid(row=0, column=1, sticky="e")

        self.person_preview_lbl = ctk.CTkLabel(
            left,
            text="Đang mở camera...\nHoặc bấm 'Mở ảnh người...'",
            fg_color="#0f131a",
            corner_radius=10,
            width=400,
            height=380,
        )
        self.person_preview_lbl.grid(row=1, column=0, padx=12, pady=6, sticky="nsew")

        # Camera control row 1
        cam_row1 = ctk.CTkFrame(left, fg_color="transparent")
        cam_row1.grid(row=2, column=0, padx=12, pady=(4, 2), sticky="ew")

        self.cam_idx_var = tk.StringVar(value=f"Camera {self.config_data.camera_index}")
        self.cam_menu = ctk.CTkOptionMenu(
            cam_row1,
            values=["Camera 0", "Camera 1", "Camera 2"],
            variable=self.cam_idx_var,
            width=105,
            command=self._on_camera_index_changed,
        )
        self.cam_menu.pack(side="left", padx=(0, 6))

        self.cam_toggle_btn = ctk.CTkButton(
            cam_row1,
            text="Tắt Cam",
            width=80,
            fg_color="#334155",
            hover_color="#475569",
            command=self._toggle_camera,
        )
        self.cam_toggle_btn.pack(side="left", padx=(0, 8))

        self.mirror_var = tk.BooleanVar(value=self.config_data.mirror_preview)
        ctk.CTkCheckBox(
            cam_row1,
            text="Lật gương",
            variable=self.mirror_var,
            command=self._on_mirror_changed,
            width=90,
        ).pack(side="left", padx=(0, 6))

        self.crop_var = tk.BooleanVar(value=self.config_data.crop_portrait)
        ctk.CTkCheckBox(
            cam_row1,
            text="Cắt dọc 2:3",
            variable=self.crop_var,
            command=self._on_crop_changed,
            width=95,
        ).pack(side="left")

        # Camera control row 2
        cam_row2 = ctk.CTkFrame(left, fg_color="transparent")
        cam_row2.grid(row=3, column=0, padx=12, pady=4, sticky="ew")
        cam_row2.grid_columnconfigure((0, 1, 2), weight=1)

        self.capture_btn = ctk.CTkButton(
            cam_row2,
            text="Chụp ngay",
            height=34,
            fg_color="#0ea5e9",
            hover_color="#0284c7",
            command=self._capture_now,
        )
        self.capture_btn.grid(row=0, column=0, padx=(0, 5), sticky="ew")

        self.countdown_btn = ctk.CTkButton(
            cam_row2,
            text="Đếm ngược 3s",
            height=34,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self._start_countdown_capture,
        )
        self.countdown_btn.grid(row=0, column=1, padx=5, sticky="ew")

        self.open_person_btn = ctk.CTkButton(
            cam_row2,
            text="Mở ảnh người...",
            height=34,
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_person_file,
        )
        self.open_person_btn.grid(row=0, column=2, padx=(5, 0), sticky="ew")

        # Live Virtual Try-On 3D Filter Card (ModernGL GPU + MediaPipe 3D Pose)
        self.live_card = ctk.CTkFrame(left, corner_radius=8, fg_color="#141a24", border_width=1, border_color="#1e293b")
        self.live_card.grid(row=4, column=0, padx=12, pady=(4, 4), sticky="ew")
        self.live_card.grid_columnconfigure(1, weight=1)

        live_top = ctk.CTkFrame(self.live_card, fg_color="transparent")
        live_top.grid(row=0, column=0, columnspan=3, padx=8, pady=(6, 2), sticky="ew")
        live_top.grid_columnconfigure(1, weight=1)

        self.live_filter_var = tk.BooleanVar(value=self.config_data.live_filter_enabled)
        self.live_switch = ctk.CTkSwitch(
            live_top,
            text="Mặc thử trực tiếp 3D (Live Filter)",
            variable=self.live_filter_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color="#16a34a",
            command=self._on_live_filter_toggled,
        )
        self.live_switch.grid(row=0, column=0, sticky="w")

        self.live_fps_lbl = ctk.CTkLabel(
            live_top,
            text="— FPS | — ms",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        )
        self.live_fps_lbl.grid(row=0, column=1, padx=6, sticky="e")

        ctk.CTkButton(
            live_top,
            text="Reset",
            width=50,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#263042",
            hover_color="#334155",
            command=self._reset_live_adjustments,
        ).grid(row=0, column=2, sticky="e")

        live_wire_row = ctk.CTkFrame(self.live_card, fg_color="transparent")
        live_wire_row.grid(row=1, column=0, columnspan=3, padx=8, pady=(0, 3), sticky="ew")
        self.live_wireframe_var = tk.BooleanVar(value=self.config_data.live_show_wireframe)
        self.live_wireframe_chk = ctk.CTkCheckBox(
            live_wire_row,
            text="Hiện lưới 3D (Debug Wireframe)",
            variable=self.live_wireframe_var,
            font=ctk.CTkFont(size=11),
            checkbox_width=16,
            checkbox_height=16,
            command=self._on_live_wireframe_toggled,
        )
        self.live_wireframe_chk.pack(side="left")

        self.live_w_lbl = ctk.CTkLabel(
            self.live_card, text=f"Độ rộng: {self.config_data.live_width_scale:.2f}x", font=ctk.CTkFont(size=11), width=98, anchor="w"
        )
        self.live_w_lbl.grid(row=2, column=0, padx=(8, 4), pady=1, sticky="w")
        self.live_w_slider = ctk.CTkSlider(
            self.live_card, from_=0.75, to=1.40, number_of_steps=65, height=13, command=self._on_live_sliders_changed
        )
        self.live_w_slider.set(self.config_data.live_width_scale)
        self.live_w_slider.grid(row=2, column=1, columnspan=2, padx=(4, 8), pady=1, sticky="ew")

        self.live_h_lbl = ctk.CTkLabel(
            self.live_card, text=f"Độ dài: {self.config_data.live_length_scale:.2f}x", font=ctk.CTkFont(size=11), width=98, anchor="w"
        )
        self.live_h_lbl.grid(row=3, column=0, padx=(8, 4), pady=1, sticky="w")
        self.live_h_slider = ctk.CTkSlider(
            self.live_card, from_=0.75, to=1.40, number_of_steps=65, height=13, command=self._on_live_sliders_changed
        )
        self.live_h_slider.set(self.config_data.live_length_scale)
        self.live_h_slider.grid(row=3, column=1, columnspan=2, padx=(4, 8), pady=1, sticky="ew")

        self.live_y_lbl = ctk.CTkLabel(
            self.live_card, text=f"Vị trí dọc: {self.config_data.live_offset_y:+.0%}", font=ctk.CTkFont(size=11), width=98, anchor="w"
        )
        self.live_y_lbl.grid(row=4, column=0, padx=(8, 4), pady=1, sticky="w")
        self.live_y_slider = ctk.CTkSlider(
            self.live_card, from_=-0.25, to=0.25, number_of_steps=50, height=13, command=self._on_live_sliders_changed
        )
        self.live_y_slider.set(self.config_data.live_offset_y)
        self.live_y_slider.grid(row=4, column=1, columnspan=2, padx=(4, 8), pady=1, sticky="ew")

        self.live_d_lbl = ctk.CTkLabel(
            self.live_card, text=f"Phồng ngực: {self.config_data.live_chest_depth:.2f}x", font=ctk.CTkFont(size=11), width=98, anchor="w"
        )
        self.live_d_lbl.grid(row=5, column=0, padx=(8, 4), pady=(1, 6), sticky="w")
        self.live_d_slider = ctk.CTkSlider(
            self.live_card, from_=0.60, to=1.50, number_of_steps=45, height=13, command=self._on_live_sliders_changed
        )
        self.live_d_slider.set(self.config_data.live_chest_depth)
        self.live_d_slider.grid(row=5, column=1, columnspan=2, padx=(4, 8), pady=(1, 6), sticky="ew")

        # Pose check status card
        self.pose_box = ctk.CTkTextbox(
            left,
            height=56,
            corner_radius=8,
            fg_color="#11161f",
            border_width=1,
            border_color="#334155",
            font=ctk.CTkFont(size=12),
            wrap="word",
        )
        self.pose_box.grid(row=5, column=0, padx=12, pady=(2, 10), sticky="ew")
        self._set_pose_box("Chưa chụp ảnh người. Bật 'Live Filter' để xem trước 30 FPS hoặc bấm Chụp để render HD.", "#334155")

        # ==================== CENTER PANEL: GARMENT & CONTROLS ====================
        center = ctk.CTkFrame(self, corner_radius=12)
        center.grid(row=1, column=1, padx=7, pady=12, sticky="nsew")
        center.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            center,
            text="2. Trang phục & Cấu hình",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.garment_preview_lbl = ctk.CTkLabel(
            center,
            text="Chưa chọn ảnh áo\n(ảnh trải phẳng flat-lay)",
            fg_color="#0f131a",
            corner_radius=10,
            width=260,
            height=220,
        )
        self.garment_preview_lbl.grid(row=1, column=0, padx=12, pady=4, sticky="ew")

        garm_pick = ctk.CTkFrame(center, fg_color="transparent")
        garm_pick.grid(row=2, column=0, padx=12, pady=4, sticky="ew")
        garm_pick.grid_columnconfigure(0, weight=1)

        self.garment_var = tk.StringVar(value="(Chọn ảnh áo)")
        self.garment_menu = ctk.CTkOptionMenu(
            garm_pick,
            values=["(Chọn ảnh áo)"],
            variable=self.garment_var,
            command=self._on_garment_selected,
        )
        self.garment_menu.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        ctk.CTkButton(
            garm_pick,
            text="Chọn file...",
            width=95,
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_garment_file,
        ).grid(row=0, column=1, sticky="e")

        # Category
        cat_row = ctk.CTkFrame(center, fg_color="transparent")
        cat_row.grid(row=3, column=0, padx=12, pady=(6, 4), sticky="ew")
        cat_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(cat_row, text="Danh mục:", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, padx=(0, 8), sticky="w"
        )
        self.category_seg = ctk.CTkSegmentedButton(
            cat_row,
            values=["tops", "bottoms", "one-pieces"],
            command=self._on_category_changed,
        )
        self.category_seg.set(self.config_data.category if self.config_data.category in ("tops", "bottoms", "one-pieces") else "tops")
        self.category_seg.grid(row=0, column=1, sticky="ew")

        # Model mode (Base vs LoRA)
        lora_frame = ctk.CTkFrame(center, corner_radius=8, fg_color="#141a24")
        lora_frame.grid(row=4, column=0, padx=12, pady=6, sticky="ew")
        lora_frame.grid_columnconfigure(0, weight=1)

        self.mode_seg = ctk.CTkSegmentedButton(
            lora_frame,
            values=["Base FASHN 1.5", "LoRA Adapter"],
            command=self._on_model_mode_changed,
        )
        self.mode_seg.set("LoRA Adapter" if self.config_data.use_lora else "Base FASHN 1.5")
        self.mode_seg.grid(row=0, column=0, columnspan=2, padx=8, pady=(8, 4), sticky="ew")

        self.lora_var = tk.StringVar(value="(Chưa có file LoRA)")
        self.lora_menu = ctk.CTkOptionMenu(
            lora_frame,
            values=["(Chưa có file LoRA)"],
            variable=self.lora_var,
            command=self._on_lora_selected,
        )
        self.lora_menu.grid(row=1, column=0, padx=(8, 4), pady=4, sticky="ew")

        ctk.CTkButton(
            lora_frame,
            text="Chọn...",
            width=72,
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_lora_file,
        ).grid(row=1, column=1, padx=(4, 8), pady=4, sticky="e")

        self.lora_notice_lbl = ctk.CTkLabel(
            lora_frame,
            text="Base FASHN 1.5 (Apache-2.0, an toàn demo thương mại)",
            font=ctk.CTkFont(size=11),
            text_color="#86efac",
            wraplength=290,
            justify="left",
        )
        self.lora_notice_lbl.grid(row=2, column=0, columnspan=2, padx=8, pady=(2, 8), sticky="w")

        # Sampling params
        params_frame = ctk.CTkFrame(center, corner_radius=8, fg_color="#141a24")
        params_frame.grid(row=5, column=0, padx=12, pady=6, sticky="ew")
        params_frame.grid_columnconfigure(1, weight=1)

        self.steps_lbl = ctk.CTkLabel(params_frame, text=f"Số bước: {self.config_data.num_timesteps}")
        self.steps_lbl.grid(row=0, column=0, padx=8, pady=(8, 2), sticky="w")
        self.steps_slider = ctk.CTkSlider(
            params_frame,
            from_=8,
            to=30,
            number_of_steps=22,
            command=self._on_steps_changed,
        )
        self.steps_slider.set(self.config_data.num_timesteps)
        self.steps_slider.grid(row=0, column=1, padx=8, pady=(8, 2), sticky="ew")

        self.cfg_lbl = ctk.CTkLabel(params_frame, text=f"Guidance: {self.config_data.guidance_scale:.1f}")
        self.cfg_lbl.grid(row=1, column=0, padx=8, pady=2, sticky="w")
        self.cfg_slider = ctk.CTkSlider(
            params_frame,
            from_=1.0,
            to=3.0,
            number_of_steps=20,
            command=self._on_cfg_changed,
        )
        self.cfg_slider.set(self.config_data.guidance_scale)
        self.cfg_slider.grid(row=1, column=1, padx=8, pady=2, sticky="ew")

        seed_row = ctk.CTkFrame(params_frame, fg_color="transparent")
        seed_row.grid(row=2, column=0, columnspan=2, padx=8, pady=(4, 4), sticky="ew")
        ctk.CTkLabel(seed_row, text="Seed:").pack(side="left", padx=(0, 6))
        self.seed_entry = ctk.CTkEntry(seed_row, width=78)
        self.seed_entry.insert(0, str(self.config_data.seed))
        self.seed_entry.pack(side="left", padx=(0, 10))
        self.random_seed_var = tk.BooleanVar(value=self.config_data.random_seed)
        ctk.CTkCheckBox(
            seed_row,
            text="Ngẫu nhiên",
            variable=self.random_seed_var,
            command=self._persist_config,
        ).pack(side="left")

        self.bypass_pose_var = tk.BooleanVar(value=self.config_data.bypass_pose_check)
        ctk.CTkCheckBox(
            params_frame,
            text="Bỏ qua kiểm tra tư thế (ép chạy thử)",
            variable=self.bypass_pose_var,
            command=self._persist_config,
            font=ctk.CTkFont(size=12),
        ).grid(row=3, column=0, columnspan=2, padx=8, pady=(2, 8), sticky="w")

        # Main CTA + progress
        self.run_btn = ctk.CTkButton(
            center,
            text="THỬ ĐỒ NGAY",
            height=46,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._run_tryon_clicked,
        )
        self.run_btn.grid(row=6, column=0, padx=12, pady=(8, 4), sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(center)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=7, column=0, padx=12, pady=(4, 2), sticky="ew")

        self.status_lbl = ctk.CTkLabel(
            center,
            text="Sẵn sàng.",
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
            wraplength=310,
            justify="center",
        )
        self.status_lbl.grid(row=8, column=0, padx=12, pady=(2, 12), sticky="ew")

        # ==================== RIGHT PANEL: RESULT ====================
        right = ctk.CTkFrame(self, corner_radius=12)
        right.grid(row=1, column=2, padx=(7, 14), pady=12, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        right_hdr = ctk.CTkFrame(right, fg_color="transparent")
        right_hdr.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="ew")
        right_hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_hdr,
            text="3. Kết quả Thử đồ",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

        self.result_view_switch = ctk.CTkSegmentedButton(
            right_hdr,
            values=["Ảnh kết quả", "So sánh 3 cột"],
            command=self._refresh_result_preview,
        )
        self.result_view_switch.set("Ảnh kết quả")
        self.result_view_switch.grid(row=0, column=1, sticky="e")

        self.result_preview_lbl = ctk.CTkLabel(
            right,
            text="Ảnh kết quả sẽ hiển thị tại đây\nsau khi bấm 'THỬ ĐỒ NGAY'.",
            fg_color="#0f131a",
            corner_radius=10,
            width=400,
            height=480,
        )
        self.result_preview_lbl.grid(row=1, column=0, padx=12, pady=6, sticky="nsew")

        self.telemetry_lbl = ctk.CTkLabel(
            right,
            text="Thời gian: —  |  Peak VRAM: —  |  Chế độ: —",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        )
        self.telemetry_lbl.grid(row=2, column=0, padx=12, pady=(4, 6), sticky="w")

        save_row = ctk.CTkFrame(right, fg_color="transparent")
        save_row.grid(row=3, column=0, padx=12, pady=(2, 12), sticky="ew")
        save_row.grid_columnconfigure((0, 1, 2), weight=1)

        self.save_img_btn = ctk.CTkButton(
            save_row,
            text="Lưu ảnh kết quả",
            height=36,
            state="disabled",
            command=lambda: self._save_output(comparison=False),
        )
        self.save_img_btn.grid(row=0, column=0, padx=(0, 5), sticky="ew")

        self.save_cmp_btn = ctk.CTkButton(
            save_row,
            text="Lưu lưới 3 cột",
            height=36,
            state="disabled",
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: self._save_output(comparison=True),
        )
        self.save_cmp_btn.grid(row=0, column=1, padx=5, sticky="ew")

        ctk.CTkButton(
            save_row,
            text="Mở thư mục lưu",
            height=36,
            fg_color="#263042",
            hover_color="#334155",
            command=self._open_output_folder,
        ).grid(row=0, column=2, padx=(5, 0), sticky="ew")

    # ------------------------------------------------------------------ Assets & Config
    def _populate_initial_assets(self) -> None:
        garments = discover_garment_files(self.app_root)
        if garments:
            self.garment_choices = {p.name: p for p in garments}
            names = list(self.garment_choices.keys())
            self.garment_menu.configure(values=names)
            self.garment_var.set(names[0])
            self._load_garment(garments[0])

        loras = discover_lora_files(self.app_root)
        if self.config_data.lora_path and Path(self.config_data.lora_path).is_file():
            cfg_lora = Path(self.config_data.lora_path).resolve()
            if cfg_lora not in loras:
                loras.insert(0, cfg_lora)
        if loras:
            self.lora_choices = {self._format_lora_label(p): p for p in loras}
            labels = list(self.lora_choices.keys())
            self.lora_menu.configure(values=labels)
            self.lora_var.set(labels[0])
        self._update_lora_notice()

    @staticmethod
    def _format_lora_label(path: Path) -> str:
        name = f"{path.parent.name}/{path.name}" if path.name.endswith("weights.safetensors") else path.name
        if is_noncommercial_test_lora(path):
            return f"[Test] {name}"
        return name

    def _persist_config(self) -> None:
        self.config_data.mirror_preview = bool(self.mirror_var.get())
        self.config_data.crop_portrait = bool(self.crop_var.get())
        self.config_data.category = self.category_seg.get()
        self.config_data.use_lora = self.mode_seg.get() == "LoRA Adapter"
        self.config_data.num_timesteps = int(round(self.steps_slider.get()))
        self.config_data.guidance_scale = round(float(self.cfg_slider.get()), 1)
        self.config_data.random_seed = bool(self.random_seed_var.get())
        self.config_data.bypass_pose_check = bool(self.bypass_pose_var.get())
        self.config_data.live_filter_enabled = bool(self.live_filter_var.get())
        self.config_data.live_width_scale = round(float(self.live_w_slider.get()), 2)
        self.config_data.live_length_scale = round(float(self.live_h_slider.get()), 2)
        self.config_data.live_offset_y = round(float(self.live_y_slider.get()), 2)
        self.config_data.live_chest_depth = round(float(self.live_d_slider.get()), 2)
        self.config_data.live_show_wireframe = bool(self.live_wireframe_var.get())
        try:
            self.config_data.seed = int(self.seed_entry.get().strip())
        except ValueError:
            pass
        try:
            save_app_config(self.config_data, self.app_root)
        except OSError:
            pass

    def _choose_weights_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Chọn thư mục chứa model.safetensors và dwpose/")
        if not chosen:
            return
        if not is_valid_weights_dir(chosen):
            messagebox.showerror(
                "Thiếu tệp trọng số",
                "Thư mục được chọn phải chứa:\n• model.safetensors\n• dwpose/yolox_l.onnx\n• dwpose/dw-ll_ucoco_384.onnx",
            )
            return
        self.config_data.weights_dir = str(Path(chosen).resolve())
        self._persist_config()
        self.engine = TryOnDemoEngine(self.config_data.weights_dir)
        self.device_badge.configure(text=f"Thiết bị: {self.engine.get_device_summary()}")
        self._set_status(f"Đã chọn weights: {self.config_data.weights_dir}")
        self._preload_model_async()

    def _preload_model_async(self) -> None:
        if self.engine is None or self.engine.is_loaded:
            return

        def _worker():
            try:
                assert self.engine is not None
                self.engine.ensure_pipeline_loaded(status_cb=lambda msg: self.after(0, self._set_status, msg))
                self.after(0, lambda: self.device_badge.configure(text=f"Thiết bị: {self.engine.get_device_summary()}"))
            except Exception as exc:
                self.after(0, self._set_status, f"Lỗi nạp mô hình: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------ Camera & Live Filter
    def _current_live_adjustments(self) -> Live3DAdjustments:
        return Live3DAdjustments(
            width_scale=round(float(self.live_w_slider.get()), 2),
            length_scale=round(float(self.live_h_slider.get()), 2),
            offset_y=round(float(self.live_y_slider.get()), 2),
            chest_depth=round(float(self.live_d_slider.get()), 2),
            show_wireframe=bool(self.live_wireframe_var.get()),
        )

    def _sync_live_garment_async(self) -> None:
        worker = self.camera_worker
        garment_src = self.selected_garment_path or self.selected_garment_pil
        if worker is None or garment_src is None:
            return
        category = self.category_seg.get()
        cache_key = str(self.selected_garment_path) if self.selected_garment_path else None

        def _prep() -> None:
            try:
                worker.set_garment(garment_src, category=category, cache_key=cache_key)
            except Exception as exc:
                self.after(0, self._set_status, f"Lỗi chuẩn bị áo Live Filter: {exc}")

        threading.Thread(target=_prep, daemon=True).start()

    def _on_mirror_changed(self) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_mirror(bool(self.mirror_var.get()))
        self._persist_config()

    def _on_crop_changed(self) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_crop_portrait(bool(self.crop_var.get()))
        self._persist_config()

    def _on_live_filter_toggled(self) -> None:
        enabled = bool(self.live_filter_var.get())
        if self.camera_worker is not None:
            self.camera_worker.set_live_enabled(enabled)
            if enabled:
                self._sync_live_garment_async()
        self._persist_config()
        if enabled:
            self._set_status("Đã bật Live Filter 3D (MediaPipe 3D Pose + ModernGL GPU). Giữ FASHN 1.5 cho nút 'THỬ ĐỒ NGAY'.")
        else:
            self._set_status("Đã tắt Live Filter 3D.")

    def _on_live_wireframe_toggled(self) -> None:
        adj = self._current_live_adjustments()
        if self.camera_worker is not None:
            self.camera_worker.set_adjustments(adj)
        self._persist_config()

    def _on_live_sliders_changed(self, _value: float) -> None:
        adj = self._current_live_adjustments()
        self.live_w_lbl.configure(text=f"Độ rộng: {adj.width_scale:.2f}x")
        self.live_h_lbl.configure(text=f"Độ dài: {adj.length_scale:.2f}x")
        self.live_y_lbl.configure(text=f"Vị trí dọc: {adj.offset_y:+.0%}")
        self.live_d_lbl.configure(text=f"Phồng ngực: {adj.chest_depth:.2f}x")
        if self.camera_worker is not None:
            self.camera_worker.set_adjustments(adj)
        self._persist_config()

    def _reset_live_adjustments(self) -> None:
        self.live_w_slider.set(1.0)
        self.live_h_slider.set(1.0)
        self.live_y_slider.set(0.0)
        self.live_d_slider.set(1.0)
        self.live_wireframe_var.set(False)
        self._on_live_sliders_changed(0.0)

    def _start_camera(self) -> None:
        self._stop_camera()
        cam_idx = self.config_data.camera_index
        worker = CameraLiveWorker(
            camera_index=cam_idx,
            weights_dir=self.config_data.weights_dir or None,
            mirror=bool(self.mirror_var.get()),
            crop_portrait=bool(self.crop_var.get()),
            live_enabled=bool(self.live_filter_var.get()),
            adjustments=self._current_live_adjustments(),
        )
        if not worker.start(wait_timeout=8.0):
            worker.close()
            self.camera_running = False
            self.cam_toggle_btn.configure(text="Bật Cam")
            self.live_fps_lbl.configure(text="Cam tắt")
            self.person_preview_lbl.configure(
                image=None,
                text=f"Không mở được Camera {cam_idx}.\nBạn vẫn có thể bấm 'Mở ảnh người...' để test ảnh từ máy.",
            )
            return

        self.camera_worker = worker
        self.camera_running = True
        self.show_live_view = True
        self._last_live_error = None
        self.person_view_switch.set("Camera Live")
        self.cam_toggle_btn.configure(text="Tắt Cam")
        self._sync_live_garment_async()
        self._poll_camera_frame()

    def _stop_camera(self) -> None:
        self.camera_running = False
        if self._camera_after_id is not None:
            try:
                self.after_cancel(self._camera_after_id)
            except Exception:
                pass
            self._camera_after_id = None
        if self.camera_worker is not None:
            try:
                self.camera_worker.close()
            except Exception:
                pass
            self.camera_worker = None
        self.cam_toggle_btn.configure(text="Bật Cam")
        if hasattr(self, "live_fps_lbl"):
            self.live_fps_lbl.configure(text="— FPS | — ms")

    def _toggle_camera(self) -> None:
        if self.camera_running:
            self._stop_camera()
            if self.captured_person_pil is not None:
                self._show_captured_person_preview()
            else:
                self.person_preview_lbl.configure(image=None, text="Camera đang tắt.")
        else:
            self._start_camera()

    def _on_camera_index_changed(self, choice: str) -> None:
        try:
            idx = int(choice.split()[-1])
        except ValueError:
            idx = 0
        self.config_data.camera_index = idx
        self._persist_config()
        if self.camera_running:
            self._start_camera()

    def _on_person_view_changed(self, mode: str) -> None:
        self.show_live_view = mode == "Camera Live"
        if not self.show_live_view:
            self._show_captured_person_preview()
        elif not self.camera_running:
            self._start_camera()

    def _poll_camera_frame(self) -> None:
        if not self.camera_running or self.camera_worker is None:
            return
        packet = self.camera_worker.get_latest_packet()
        if packet is not None:
            self.latest_frame_bgr = packet.raw_bgr
            if packet.error_message and packet.error_message != self._last_live_error:
                self._last_live_error = packet.error_message
                self._set_status(f"Lỗi Live Filter: {packet.error_message}")
            if self.show_live_view:
                fitted = _fit_pil_for_box(packet.preview_rgb, 420, 395)
                self._person_ctk_img = ctk.CTkImage(light_image=fitted, dark_image=fitted, size=fitted.size)
                self.person_preview_lbl.configure(image=self._person_ctk_img, text="")
                fps_color = "#86efac" if (self.live_filter_var.get() and packet.live_applied) else "#94a3b8"
                self.live_fps_lbl.configure(
                    text=f"{packet.fps:.1f} FPS | {packet.total_ms:.0f}ms ({packet.render_mode})",
                    text_color=fps_color,
                )
        self._camera_after_id = self.after(20, self._poll_camera_frame)

    def _start_countdown_capture(self) -> None:
        if not self.camera_running:
            self._start_camera()
            if not self.camera_running:
                messagebox.showwarning("Chưa có camera", "Không thể mở webcam để chụp đếm ngược.")
                return
        self.show_live_view = True
        self.person_view_switch.set("Camera Live")
        if self._countdown_after_id is not None:
            try:
                self.after_cancel(self._countdown_after_id)
            except Exception:
                pass
        self._tick_countdown(3)

    def _tick_countdown(self, remaining: int) -> None:
        if remaining <= 0:
            self.countdown_remaining = None
            if self.camera_worker is not None:
                self.camera_worker.set_countdown(None)
            self._countdown_after_id = None
            self._capture_now()
            return
        self.countdown_remaining = remaining
        if self.camera_worker is not None:
            self.camera_worker.set_countdown(remaining)
        self._set_status(f"Chuẩn bị chụp sau {remaining} giây... đứng gọn trong khung 2:3!")
        self._countdown_after_id = self.after(1000, lambda: self._tick_countdown(remaining - 1))

    def _capture_now(self) -> None:
        raw_frame = self.camera_worker.get_latest_raw_bgr() if self.camera_worker is not None else self.latest_frame_bgr
        if raw_frame is None:
            messagebox.showwarning("Chưa có khung hình", "Camera chưa có khung hình nào. Hãy bật camera hoặc chọn ảnh từ máy.")
            return
        person_pil = extract_person_pil_from_bgr(
            raw_frame,
            mirror=bool(self.mirror_var.get()),
            crop_portrait=bool(self.crop_var.get()),
        )
        self._set_captured_person(person_pil, source="camera")

    def _open_person_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh người mẫu",
            filetypes=[("Ảnh", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("Tất cả", "*.*")],
        )
        if not file_path:
            return
        try:
            person_pil = load_rgb_image(file_path)
        except Exception as exc:
            messagebox.showerror("Lỗi đọc ảnh", f"Không đọc được ảnh người:\n{exc}")
            return
        self._set_captured_person(person_pil, source=Path(file_path).name)

    def _set_captured_person(self, person_pil: Image.Image, *, source: str) -> None:
        self.captured_person_pil = person_pil
        self.show_live_view = False
        self.person_view_switch.set("Ảnh đã chụp")
        self._show_captured_person_preview()
        self._set_status(f"Đã nhận ảnh người ({person_pil.width}×{person_pil.height}) từ {source}. Đang kiểm tra tư thế...")
        self._run_pose_check_async()

    def _show_captured_person_preview(self) -> None:
        if self.captured_person_pil is None:
            self.person_preview_lbl.configure(image=None, text="Chưa có ảnh đã chụp.")
            return
        fitted = _fit_pil_for_box(self.captured_person_pil, 420, 490)
        self._person_ctk_img = ctk.CTkImage(light_image=fitted, dark_image=fitted, size=fitted.size)
        self.person_preview_lbl.configure(image=self._person_ctk_img, text="")

    def _run_pose_check_async(self) -> None:
        if self.captured_person_pil is None:
            return
        if self.engine is None:
            self._set_pose_box("Chưa cấu hình thư mục weights nên chưa thể chạy kiểm tra DWPose.", "#f59e0b")
            return
        img_copy = self.captured_person_pil.copy()
        category = self.category_seg.get()
        self._set_pose_box("Đang chạy kiểm tra tư thế DWPose (CPU)...", "#38bdf8")

        def _worker():
            try:
                assert self.engine is not None
                report = self.engine.check_person(img_copy, category, require_single_person=True)
                self.after(0, self._apply_pose_report, report)
            except Exception as exc:
                self.after(0, self._set_pose_box, f"Lỗi kiểm tra tư thế: {exc}", "#ef4444")

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_pose_report(self, report: PoseCheckReport) -> None:
        self.last_pose_report = report
        if report.ok and not report.warnings:
            color = "#22c55e"
        elif report.ok:
            color = "#f59e0b"
        else:
            color = "#ef4444"
        self._set_pose_box(f"{report.summary_text()}  ({report.elapsed_seconds:.2f}s)", color)

    def _set_pose_box(self, text: str, border_color: str) -> None:
        self.pose_box.configure(state="normal", border_color=border_color)
        self.pose_box.delete("1.0", "end")
        self.pose_box.insert("1.0", text)
        self.pose_box.configure(state="disabled")

    # ------------------------------------------------------------------ Garment & LoRA
    def _on_garment_selected(self, label: str) -> None:
        path = self.garment_choices.get(label)
        if path is not None:
            self._load_garment(path)

    def _open_garment_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh áo trải phẳng (flat-lay)",
            filetypes=[("Ảnh", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("Tất cả", "*.*")],
        )
        if not file_path:
            return
        path = Path(file_path).resolve()
        self.garment_choices[path.name] = path
        self.garment_menu.configure(values=list(self.garment_choices.keys()))
        self.garment_var.set(path.name)
        self._load_garment(path)

    def _load_garment(self, path: Path) -> None:
        try:
            pil = load_rgb_image(path)
        except Exception as exc:
            messagebox.showerror("Lỗi đọc ảnh áo", f"Không đọc được ảnh áo:\n{exc}")
            return
        self.selected_garment_path = path
        self.selected_garment_pil = pil
        fitted = _fit_pil_for_box(pil, 250, 210)
        self._garment_ctk_img = ctk.CTkImage(light_image=fitted, dark_image=fitted, size=fitted.size)
        self.garment_preview_lbl.configure(image=self._garment_ctk_img, text="")
        self._sync_live_garment_async()

    def _on_category_changed(self, _value: str) -> None:
        self._persist_config()
        self._sync_live_garment_async()
        if self.captured_person_pil is not None:
            self._run_pose_check_async()

    def _on_model_mode_changed(self, _value: str) -> None:
        self._update_lora_notice()
        self._persist_config()

    def _on_lora_selected(self, label: str) -> None:
        path = self.lora_choices.get(label)
        if path is not None:
            self.config_data.lora_path = str(path)
            self._update_lora_notice()
            self._persist_config()

    def _open_lora_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn file LoRA (.safetensors)",
            filetypes=[("Safetensors", "*.safetensors"), ("Tất cả", "*.*")],
        )
        if not file_path:
            return
        path = Path(file_path).resolve()
        label = self._format_lora_label(path)
        self.lora_choices[label] = path
        self.lora_menu.configure(values=list(self.lora_choices.keys()))
        self.lora_var.set(label)
        self.config_data.lora_path = str(path)
        self.mode_seg.set("LoRA Adapter")
        self._update_lora_notice()
        self._persist_config()

    def _update_lora_notice(self) -> None:
        use_lora = self.mode_seg.get() == "LoRA Adapter"
        if not use_lora:
            self.lora_notice_lbl.configure(
                text="Base FASHN 1.5 (Apache-2.0, an toàn demo thương mại)",
                text_color="#86efac",
            )
            return
        path = self.lora_choices.get(self.lora_var.get()) or (
            Path(self.config_data.lora_path) if self.config_data.lora_path else None
        )
        if path is None or not path.exists():
            self.lora_notice_lbl.configure(
                text="Chưa chọn file .safetensors — bấm 'Chọn...' để nạp LoRA.",
                text_color="#f87171",
            )
        elif is_noncommercial_test_lora(path):
            self.lora_notice_lbl.configure(
                text="Lưu ý: Checkpoint test VITON-HD chỉ dùng kiểm thử nội bộ (phi thương mại).",
                text_color="#fbbf24",
            )
        else:
            self.lora_notice_lbl.configure(
                text=f"LoRA sẵn sàng: {path.name}",
                text_color="#93c5fd",
            )

    def _on_steps_changed(self, value: float) -> None:
        steps = int(round(value))
        self.steps_lbl.configure(text=f"Số bước: {steps}")
        self._persist_config()

    def _on_cfg_changed(self, value: float) -> None:
        self.cfg_lbl.configure(text=f"Guidance: {value:.1f}")
        self._persist_config()

    # ------------------------------------------------------------------ Inference
    def _run_tryon_clicked(self) -> None:
        if self.is_inferring:
            return
        if self.engine is None:
            messagebox.showwarning("Chưa có weights", "Hãy bấm 'Chọn thư mục weights...' trỏ tới thư mục chứa model.safetensors.")
            return
        if self.captured_person_pil is None:
            if self.latest_frame_bgr is not None:
                self._capture_now()
            else:
                messagebox.showwarning("Thiếu ảnh người", "Hãy chụp ảnh từ camera hoặc chọn ảnh người từ máy trước.")
                return
        if self.selected_garment_pil is None:
            messagebox.showwarning("Thiếu ảnh áo", "Hãy chọn một ảnh áo trải phẳng (flat-lay) trước khi thử đồ.")
            return

        if (
            not self.bypass_pose_var.get()
            and self.last_pose_report is not None
            and not self.last_pose_report.ok
        ):
            proceed = messagebox.askyesno(
                "Cảnh báo tư thế",
                f"Ảnh người hiện tại chưa đạt kiểm tra DWPose:\n\n{self.last_pose_report.summary_text()}\n\n"
                "Bạn vẫn muốn ép chạy thử đồ chứ?",
            )
            if not proceed:
                return

        use_lora = self.mode_seg.get() == "LoRA Adapter"
        lora_path = None
        if use_lora:
            lora_path = self.lora_choices.get(self.lora_var.get()) or (
                Path(self.config_data.lora_path) if self.config_data.lora_path else None
            )
            if lora_path is None or not lora_path.exists():
                messagebox.showwarning("Thiếu file LoRA", "Hãy chọn file LoRA .safetensors hoặc chuyển về Base FASHN 1.5.")
                return

        if self.random_seed_var.get():
            seed = random.randint(1, 999999)
            self.seed_entry.delete(0, "end")
            self.seed_entry.insert(0, str(seed))
        else:
            try:
                seed = int(self.seed_entry.get().strip())
            except ValueError:
                seed = 42
                self.seed_entry.delete(0, "end")
                self.seed_entry.insert(0, "42")

        steps = int(round(self.steps_slider.get()))
        cfg = round(float(self.cfg_slider.get()), 1)
        category = self.category_seg.get()
        self._persist_config()

        person_copy = self.captured_person_pil.copy()
        garment_copy = self.selected_garment_pil.copy()

        self.is_inferring = True
        self._infer_start_ts = time.perf_counter()
        self.run_btn.configure(state="disabled", text="ĐANG XỬ LÝ...")
        self.progress_bar.set(0.0)
        self._set_status("Đang chuẩn bị suy luận...")

        def _on_progress(curr: int, total: int) -> None:
            frac = curr / float(max(total, 1))
            elapsed = time.perf_counter() - (self._infer_start_ts or time.perf_counter())
            self.after(0, lambda: self._update_progress_ui(frac, curr, total, elapsed))

        def _worker() -> None:
            try:
                assert self.engine is not None
                result = self.engine.run_tryon(
                    person_image=person_copy,
                    garment_image=garment_copy,
                    category=category,  # type: ignore[arg-type]
                    num_timesteps=steps,
                    guidance_scale=cfg,
                    seed=seed,
                    use_lora=use_lora,
                    lora_path=lora_path,
                    progress_cb=_on_progress,
                    status_cb=lambda msg: self.after(0, self._set_status, msg),
                )
                cmp_pil = build_comparison_strip(
                    person_copy,
                    garment_copy,
                    result.image,
                    mode_label=result.mode_label,
                )
                self.after(0, lambda: self._on_tryon_success(result, cmp_pil))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_tryon_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _update_progress_ui(self, frac: float, curr: int, total: int, elapsed: float) -> None:
        self.progress_bar.set(frac)
        self._set_status(f"Đang lấy mẫu bước {curr}/{total} ({frac:.0%}) — {elapsed:.1f}s...")

    def _on_tryon_success(self, result: TryOnRunResult, cmp_pil: Image.Image) -> None:
        self.is_inferring = False
        self.last_result = result
        self.last_comparison_pil = cmp_pil
        self.run_btn.configure(state="normal", text="THỬ ĐỒ NGAY")
        self.progress_bar.set(1.0)
        self.save_img_btn.configure(state="normal")
        self.save_cmp_btn.configure(state="normal")

        vram_txt = f"{result.peak_vram_mb:.0f} MB" if result.peak_vram_mb is not None else "N/A"
        self.telemetry_lbl.configure(
            text=f"Thời gian: {result.elapsed_seconds:.1f}s  |  Peak VRAM: {vram_txt}  |  {result.mode_label} ({result.dtype})"
        )
        self._set_status(f"Hoàn tất trong {result.elapsed_seconds:.1f}s ({result.image.width}×{result.image.height}).")
        self._refresh_result_preview()

        # Tự động lưu bản ghi gần nhất vào thư mục saved_tryons
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        auto_path = self.output_dir / f"tryon_{stamp}_{result.category}_seed{result.seed}.png"
        try:
            result.image.save(auto_path)
        except OSError:
            pass

    def _on_tryon_error(self, exc: Exception) -> None:
        self.is_inferring = False
        self.run_btn.configure(state="normal", text="THỬ ĐỒ NGAY")
        self.progress_bar.set(0.0)
        self._set_status(f"Lỗi: {exc}")
        messagebox.showerror("Lỗi khi thử đồ", str(exc))

    def _refresh_result_preview(self, *_args) -> None:
        if self.last_result is None:
            return
        show_cmp = self.result_view_switch.get() == "So sánh 3 cột"
        img = self.last_comparison_pil if (show_cmp and self.last_comparison_pil is not None) else self.last_result.image
        fitted = _fit_pil_for_box(img, 420, 490)
        self._result_ctk_img = ctk.CTkImage(light_image=fitted, dark_image=fitted, size=fitted.size)
        self.result_preview_lbl.configure(image=self._result_ctk_img, text="")

    def _save_output(self, *, comparison: bool) -> None:
        if self.last_result is None:
            return
        img = self.last_comparison_pil if comparison else self.last_result.image
        if img is None:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"mori_compare_{stamp}.png" if comparison else f"mori_tryon_{stamp}.png"
        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh",
            initialdir=str(self.output_dir),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not save_path:
            return
        img.save(save_path)
        self._set_status(f"Đã lưu ảnh: {save_path}")

    def _open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(self.output_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showinfo("Thư mục lưu", f"Thư mục lưu ảnh:\n{self.output_dir}\n({exc})")

    def _set_status(self, message: str) -> None:
        self.status_lbl.configure(text=message)

    def _on_close(self) -> None:
        self._stop_camera()
        self._persist_config()
        self.destroy()


def _run_smoke_test(smoke_out: Path | None = None) -> int:
    app = MoriVtonCameraApp(autostart_camera=False, preload_model=False)
    app.update_idletasks()
    app.update()
    summary = {
        "smoke_test": "ok",
        "frozen": bool(getattr(sys, "frozen", False)),
        "app_root": str(app.app_root),
        "weights_dir": app.config_data.weights_dir,
        "weights_valid": is_valid_weights_dir(app.config_data.weights_dir),
        "garments_found": len(app.garment_choices),
        "loras_found": len(app.lora_choices),
        "live_pose_model_found": resolve_pose_landmarker_model(weights_dir=app.config_data.weights_dir) is not None,
        "device_summary": app.engine.get_device_summary() if app.engine else None,
    }
    app._on_close()
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if smoke_out is not None:
        smoke_out.parent.mkdir(parents=True, exist_ok=True)
        smoke_out.write_text(text + "\n", encoding="utf-8")
    if sys.stdout is not None:
        print(text)
    return 0


def _run_benchmark(steps: int, use_lora: bool, out_dir: Path) -> int:
    root = get_app_root()
    cfg = load_app_config(root)
    if not is_valid_weights_dir(cfg.weights_dir):
        print(f"Không tìm thấy thư mục weights hợp lệ (đã kiểm tra {cfg.weights_dir!r}).", file=sys.stderr)
        return 1
    person_candidates = [root / "garments" / "model.webp", root / "data" / "mau" / "model.webp"]
    garment_candidates = [
        root / "garments" / "01_mori_flatlay_tee.png",
        root / "data" / "mau" / "01_mori_flatlay_tee.png",
        root / "garments" / "garment.webp",
        root / "data" / "mau" / "garment.webp",
    ]
    person_path = next((p for p in person_candidates if p.is_file()), None)
    garment_path = next((p for p in garment_candidates if p.is_file()), None)
    if person_path is None or garment_path is None:
        print("Không thấy ảnh mẫu model.webp / garment.webp để chạy benchmark.", file=sys.stderr)
        return 1

    engine = TryOnDemoEngine(cfg.weights_dir)
    t_load = time.perf_counter()
    engine.ensure_pipeline_loaded()
    load_sec = round(time.perf_counter() - t_load, 2)

    person_pil = load_rgb_image(person_path)
    garment_pil = load_rgb_image(garment_path)
    pose_report = engine.check_person(person_pil, "tops")

    res = engine.run_tryon(
        person_image=person_pil,
        garment_image=garment_pil,
        category="tops",
        num_timesteps=steps,
        guidance_scale=1.5,
        seed=42,
        use_lora=use_lora,
        lora_path=cfg.lora_path if use_lora else None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"bench_{'lora' if use_lora else 'base'}_{steps}steps.png"
    res.image.save(out_file)
    report = {
        "device": res.device,
        "device_summary": engine.get_device_summary(),
        "dtype": res.dtype,
        "mode": res.mode_label,
        "model_load_seconds": load_sec,
        "pose_check_ok": pose_report.ok,
        "pose_check_seconds": pose_report.elapsed_seconds,
        "inference_seconds": res.elapsed_seconds,
        "num_timesteps": res.num_timesteps,
        "peak_vram_mb": res.peak_vram_mb,
        "output_size": list(res.image.size),
        "output_file": str(out_file),
    }
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    (out_dir / "bench_report.json").write_text(report_json + "\n", encoding="utf-8")
    print(report_json)
    return 0


def _run_live_benchmark(frames: int, out_dir: Path) -> int:
    root = get_app_root()
    cfg = load_app_config(root)
    person_candidates = [root / "garments" / "model.webp", root / "data" / "mau" / "model.webp"]
    garment_candidates = [
        root / "garments" / "01_mori_flatlay_tee.png",
        root / "data" / "mau" / "01_mori_flatlay_tee.png",
        root / "garments" / "garment.webp",
        root / "data" / "mau" / "garment.webp",
    ]
    person_path = next((p for p in person_candidates if p.is_file()), None)
    garment_path = next((p for p in garment_candidates if p.is_file()), None)
    if person_path is None or garment_path is None:
        print("Không thấy ảnh mẫu model.webp / garment.webp để benchmark Live Try-On.", file=sys.stderr)
        return 1

    person_rgb = np.array(load_rgb_image(person_path))
    person_bgr = np.ascontiguousarray(person_rgb[:, :, ::-1])

    pipeline = LiveTryOnPipeline(weights_dir=cfg.weights_dir or None, use_3d=True)
    t_prep = time.perf_counter()
    prep = pipeline.set_garment(garment_path, category="tops")
    prep_ms = round((time.perf_counter() - t_prep) * 1000.0, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    results_by_res: list[dict[str, object]] = []
    saved_sample: Path | None = None
    saved_wireframe: Path | None = None

    try:
        for label, target_w, target_h in (("640x480", 640, 480), ("1280x720", 1280, 720)):
            canvas = np.full((target_h, target_w, 3), 230, dtype=np.uint8)
            scale = target_h / float(person_bgr.shape[0])
            pw = min(target_w, max(2, int(round(person_bgr.shape[1] * scale))))
            resized = cv2.resize(person_bgr, (pw, target_h), interpolation=cv2.INTER_AREA)
            x0 = (target_w - pw) // 2
            canvas[:, x0 : x0 + pw] = resized

            # Warmup 3 frames
            pipeline.reset_smoothing()
            t_sim = 1.0
            for _ in range(3):
                pipeline.process_bgr(canvas, timestamp_s=t_sim)
                t_sim += 1.0 / 30.0

            pose_times: list[float] = []
            render_times: list[float] = []
            total_times: list[float] = []
            last_out = canvas
            applied_count = 0

            for _ in range(frames):
                t0 = time.perf_counter()
                out_bgr, p_ms, r_ms, applied, _det = pipeline.process_bgr(canvas, timestamp_s=t_sim)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                pose_times.append(p_ms)
                render_times.append(r_ms)
                total_times.append(tot_ms)
                if applied:
                    applied_count += 1
                    last_out = out_bgr
                t_sim += 1.0 / 30.0

            avg_total = float(np.mean(total_times))
            results_by_res.append(
                {
                    "resolution": label,
                    "frames": frames,
                    "applied_frames": applied_count,
                    "render_mode": pipeline.active_render_mode,
                    "avg_pose_ms": round(float(np.mean(pose_times)), 2),
                    "avg_gl_render_ms": round(float(np.mean(render_times)), 2),
                    "avg_total_ms": round(avg_total, 2),
                    "fps": round(1000.0 / max(avg_total, 1e-3), 1),
                    "yaw_deg": pipeline.last_yaw_deg,
                }
            )
            sample_path = out_dir / f"live_3d_shaded_{label}.png"
            cv2.imwrite(str(sample_path), last_out)
            if label == "1280x720":
                saved_sample = sample_path
                wire_bgr, _, _, wire_ok, _ = pipeline.process_bgr(
                    canvas,
                    adjustments=Live3DAdjustments(show_wireframe=True),
                    timestamp_s=t_sim,
                )
                if wire_ok:
                    saved_wireframe = out_dir / f"live_3d_wireframe_{label}.png"
                    cv2.imwrite(str(saved_wireframe), wire_bgr)
        gl_renderer_name = pipeline.gl_renderer_name
    finally:
        pipeline.close()

    mesh_info: dict[str, object]
    if isinstance(prep, PreparedGarment3D):
        mesh_info = {
            "mode": "3D-Topology-Mesh",
            "vertices": int(prep.mesh.vertices.shape[0]),
            "triangles": int(prep.mesh.indices.shape[0]),
            "atlas_size": list(prep.atlas_rgba.shape[:2]),
            "sleeve_type": prep.sleeve_type,
        }
    else:
        mesh_info = {"mode": "2D", "vertices": 0, "triangles": 0}

    report = {
        "pose_model": "MediaPipe PoseLandmarker Lite (Apache-2.0, CPU XNNPACK, 3D world_landmarks)",
        "gl_renderer": gl_renderer_name,
        "garment_prep_ms": prep_ms,
        "garment_mesh": mesh_info,
        "benchmarks": results_by_res,
        "sample_shaded": str(saved_sample) if saved_sample else None,
        "sample_wireframe": str(saved_wireframe) if saved_wireframe else None,
    }
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    (out_dir / "live_bench_report.json").write_text(report_json + "\n", encoding="utf-8")
    print(report_json)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MORI VTON Camera Try-On Desktop App")
    ap.add_argument("--smoke-test", action="store_true", help="Khởi tạo UI không bật cam/model để kiểm thử tự động")
    ap.add_argument("--smoke-out", type=Path, default=None, help="Ghi kết quả JSON của --smoke-test ra tệp (hữu ích với --windowed)")
    ap.add_argument("--benchmark", action="store_true", help="Chạy benchmark 1 ảnh mẫu trên GPU và in JSON kết quả")
    ap.add_argument("--benchmark-live", action="store_true", help="Đo FPS thực tế của pipeline Camera Live Try-On (2D Mesh Warp)")
    ap.add_argument("--live-frames", type=int, default=40, help="Số frame benchmark cho --benchmark-live")
    ap.add_argument("--steps", type=int, default=15, help="Số bước lấy mẫu khi chạy --benchmark")
    ap.add_argument("--use-lora", action="store_true", help="Bật LoRA mặc định khi chạy --benchmark")
    ap.add_argument("--bench-out", type=Path, default=Path("outputs/rtx3060-bench"), help="Thư mục lưu ảnh benchmark")
    args = ap.parse_args(argv)

    if args.smoke_test:
        return _run_smoke_test(smoke_out=args.smoke_out)
    if args.benchmark_live:
        return _run_live_benchmark(frames=args.live_frames, out_dir=args.bench_out)
    if args.benchmark:
        return _run_benchmark(steps=args.steps, use_lora=args.use_lora, out_dir=args.bench_out)

    app = MoriVtonCameraApp(autostart_camera=True, preload_model=True)
    app.mainloop()
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    sys.exit(main())
