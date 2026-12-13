"""Core runtime engine for the MORI VTON desktop camera & try-on demo app.

Tách biệt hoàn toàn khỏi giao diện (GUI) để:
- Dùng chung được cả khi chạy trực tiếp từ repo và khi đóng gói PyInstaller (`--onedir`).
- Tối ưu VRAM trên GPU 6 GB (RTX 3060 BF16): nạp `TryOnModel` đúng 1 lần, bật RoPE PE cache,
  chạy DWPose kiểm tra tư thế trên CPU, và bật/tắt LoRA tức thì qua `set_lora_enabled` không cần
  nạp lại mô hình gốc.
- Hỗ trợ unit test độc lập hoàn toàn bằng mock.
"""

from __future__ import annotations

import gc
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image, ImageDraw

from .image_io import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    atomic_write_json,
    load_rgb_image,
    normalize_pil_to_rgb,
    pre_resize_pil,
)
from .lora_model import (
    LoRALinear,
    enable_rope_pe_cache,
    load_lora_checkpoint_into_model,
    load_lora_weights,
    resolve_lora_weights_file,
    set_lora_enabled,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VALID_CATEGORIES = ("tops", "bottoms", "one-pieces")

# 17 khớp thân đầu tiên của COCO-WholeBody (khớp scripts/check_person.py)
_KP = {
    "mũi": 0,
    "mắt trái": 1,
    "mắt phải": 2,
    "tai trái": 3,
    "tai phải": 4,
    "vai trái": 5,
    "vai phải": 6,
    "khuỷu trái": 7,
    "khuỷu phải": 8,
    "cổ tay trái": 9,
    "cổ tay phải": 10,
    "hông trái": 11,
    "hông phải": 12,
    "gối trái": 13,
    "gối phải": 14,
    "cổ chân trái": 15,
    "cổ chân phải": 16,
}
_REQUIRED_KP = {
    "tops": ("vai trái", "vai phải", "hông trái", "hông phải"),
    "bottoms": ("hông trái", "hông phải", "gối trái", "gối phải"),
    "one-pieces": ("vai trái", "vai phải", "hông trái", "hông phải", "gối trái", "gối phải"),
}
_RECOMMENDED_KP = {
    "tops": ("khuỷu trái", "khuỷu phải"),
    "bottoms": ("cổ chân trái", "cổ chân phải"),
    "one-pieces": ("cổ chân trái", "cổ chân phải"),
}


@dataclass
class PoseCheckReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    people_count: int = 0
    person_height_ratio: float | None = None
    elapsed_seconds: float = 0.0

    def summary_text(self) -> str:
        if self.ok and not self.warnings:
            h_txt = f"{self.person_height_ratio:.0%}" if self.person_height_ratio is not None else "—"
            return f"ĐẠT: phát hiện {self.people_count} người (chiều cao {h_txt} khung 576×864)."
        lines: list[str] = []
        if self.ok:
            lines.append("ĐẠT (có cảnh báo):")
        else:
            lines.append("CHƯA ĐẠT:")
        for err in self.errors:
            lines.append(f"• [Lỗi] {err}")
        for warn in self.warnings:
            lines.append(f"• [Lưu ý] {warn}")
        return "\n".join(lines)


@dataclass
class TryOnRunResult:
    image: Image.Image
    elapsed_seconds: float
    device: str
    dtype: str
    mode_label: str
    peak_vram_mb: float | None
    num_timesteps: int
    guidance_scale: float
    seed: int
    category: str


@dataclass
class AppConfig:
    weights_dir: str = ""
    lora_path: str = ""
    use_lora: bool = False
    camera_index: int = 0
    mirror_preview: bool = True
    crop_portrait: bool = True
    category: str = "tops"
    num_timesteps: int = 15
    guidance_scale: float = 1.5
    seed: int = 42
    random_seed: bool = False
    bypass_pose_check: bool = False
    live_filter_enabled: bool = False
    live_width_scale: float = 1.0
    live_length_scale: float = 1.0
    live_offset_y: float = 0.0
    live_chest_depth: float = 1.0
    live_show_wireframe: bool = False


def is_frozen_app() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return directory next to .exe when frozen, or repo root when running from source."""
    if is_frozen_app():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def is_valid_weights_dir(path: str | Path | None) -> bool:
    if not path:
        return False
    root = Path(path).expanduser()
    return (
        (root / "model.safetensors").is_file()
        and (root / "dwpose" / "yolox_l.onnx").is_file()
        and (root / "dwpose" / "dw-ll_ucoco_384.onnx").is_file()
    )


def resolve_default_weights_dir(app_root: Path | None = None, configured: str | None = None) -> Path | None:
    root = app_root or get_app_root()
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend(
        [
            root / "weights",
            Path.home() / "mori-weights",
            root.parent / "weights",
        ]
    )
    for cand in candidates:
        if is_valid_weights_dir(cand):
            return cand.resolve()
    return None


def discover_garment_files(app_root: Path | None = None) -> list[Path]:
    """Find bundled or sample flat-lay garment images."""
    root = app_root or get_app_root()
    found: list[Path] = []
    seen: set[Path] = set()
    search_dirs = [root / "garments", root / "data" / "mau"]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for item in sorted(directory.iterdir()):
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            # Bỏ qua ảnh mẫu người `model.*` khỏi danh sách áo
            if item.stem.lower().startswith("model"):
                continue
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def discover_lora_files(app_root: Path | None = None) -> list[Path]:
    """Find external LoRA .safetensors adapters (next to .exe or in local verification outputs)."""
    root = app_root or get_app_root()
    found: list[Path] = []
    seen: set[Path] = set()

    lora_dir = root / "lora"
    if lora_dir.is_dir():
        for item in sorted(lora_dir.rglob("*.safetensors")):
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)

    known_test_ckpt = (
        root
        / "outputs"
        / "kaggle-resume-eval"
        / "outputs"
        / "lora-viton-t4"
        / "checkpoint-000300"
        / "ema_weights.safetensors"
    )
    if known_test_ckpt.is_file():
        resolved = known_test_ckpt.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(resolved)
    return found


def is_noncommercial_test_lora(path: str | Path | None) -> bool:
    if not path:
        return False
    lowered = str(path).lower()
    return any(token in lowered for token in ("viton", "noncommercial", "kaggle-resume-eval", "kaggle-v3"))


def load_app_config(app_root: Path | None = None) -> AppConfig:
    root = app_root or get_app_root()
    cfg_path = root / "config.json"
    cfg = AppConfig()
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in cfg.__dataclass_fields__:
                    if key in raw:
                        setattr(cfg, key, raw[key])
        except (OSError, json.JSONDecodeError):
            pass

    if not is_valid_weights_dir(cfg.weights_dir):
        found_weights = resolve_default_weights_dir(root, configured=cfg.weights_dir)
        if found_weights is not None:
            cfg.weights_dir = str(found_weights)

    if cfg.lora_path and not Path(cfg.lora_path).expanduser().exists():
        cfg.lora_path = ""
        cfg.use_lora = False
    if not cfg.lora_path:
        loras = discover_lora_files(root)
        if loras:
            cfg.lora_path = str(loras[0])
    return cfg


def save_app_config(cfg: AppConfig, app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    payload = {key: getattr(cfg, key) for key in cfg.__dataclass_fields__}
    return atomic_write_json(root / "config.json", payload)


def compute_portrait_crop_box(
    width: int,
    height: int,
    target_ratio: float = MODEL_WIDTH / MODEL_HEIGHT,
) -> tuple[int, int, int, int]:
    """Compute centered 2:3 portrait crop rectangle (x0, y0, x1, y1) inside a camera frame."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước khung hình không hợp lệ: {width}x{height}")
    current_ratio = width / float(height)
    if current_ratio > target_ratio + 1e-4:
        crop_w = max(2, int(round(height * target_ratio)))
        crop_w = min(crop_w, width)
        x0 = (width - crop_w) // 2
        return (x0, 0, x0 + crop_w, height)
    return (0, 0, width, height)


def extract_person_pil_from_bgr(
    frame_bgr: np.ndarray,
    *,
    mirror: bool = True,
    crop_portrait: bool = True,
) -> Image.Image:
    """Convert OpenCV BGR camera frame into a clean RGB PIL image for VTON inference."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        raise ValueError("Khung hình camera không hợp lệ.")
    frame = frame_bgr[:, ::-1, :3] if mirror else frame_bgr[:, :, :3]
    height, width = frame.shape[:2]
    if crop_portrait:
        x0, y0, x1, y1 = compute_portrait_crop_box(width, height)
        frame = frame[y0:y1, x0:x1]
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    return Image.fromarray(rgb, mode="RGB")


def render_camera_preview_rgb(
    frame_bgr: np.ndarray,
    *,
    mirror: bool = True,
    crop_portrait: bool = True,
    countdown_seconds: int | None = None,
) -> Image.Image:
    """Render live camera preview RGB PIL with 2:3 framing overlay and optional countdown badge."""
    import cv2

    vis = frame_bgr[:, ::-1, :3].copy() if mirror else frame_bgr[:, :, :3].copy()
    height, width = vis.shape[:2]

    if crop_portrait:
        x0, y0, x1, y1 = compute_portrait_crop_box(width, height)
        if x0 > 0 or x1 < width:
            overlay = vis.copy()
            if x0 > 0:
                overlay[:, :x0] = (overlay[:, :x0] * 0.35).astype(np.uint8)
            if x1 < width:
                overlay[:, x1:] = (overlay[:, x1:] * 0.35).astype(np.uint8)
            vis = overlay

        accent_bgr = (165, 220, 80)  # Mint/teal accent
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), accent_bgr, 2)
        corner = max(18, min(width, height) // 14)
        thick = 4
        # Corner brackets
        cv2.line(vis, (x0, y0), (x0 + corner, y0), accent_bgr, thick)
        cv2.line(vis, (x0, y0), (x0, y0 + corner), accent_bgr, thick)
        cv2.line(vis, (x1 - 1, y0), (x1 - 1 - corner, y0), accent_bgr, thick)
        cv2.line(vis, (x1 - 1, y0), (x1 - 1, y0 + corner), accent_bgr, thick)
        cv2.line(vis, (x0, y1 - 1), (x0 + corner, y1 - 1), accent_bgr, thick)
        cv2.line(vis, (x0, y1 - 1), (x0, y1 - 1 - corner), accent_bgr, thick)
        cv2.line(vis, (x1 - 1, y1 - 1), (x1 - 1 - corner, y1 - 1), accent_bgr, thick)
        cv2.line(vis, (x1 - 1, y1 - 1), (x1 - 1, y1 - 1 - corner), accent_bgr, thick)

        # Guide head/shoulder reference line
        cv2.putText(
            vis,
            "KHUNG 2:3 (DUNG THAY VAI & HONG)",
            (x0 + 10, max(26, y0 + 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            accent_bgr,
            1,
            cv2.LINE_AA,
        )

    if countdown_seconds is not None and countdown_seconds > 0:
        cx, cy = width // 2, height // 2
        radius = max(44, min(width, height) // 7)
        cv2.circle(vis, (cx, cy), radius, (25, 25, 30), -1)
        cv2.circle(vis, (cx, cy), radius, (90, 210, 255), 4)
        label = str(countdown_seconds)
        scale = max(1.6, min(width, height) / 220.0)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 4)
        cv2.putText(
            vis,
            label,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            4,
            cv2.LINE_AA,
        )

    rgb = np.ascontiguousarray(vis[:, :, ::-1])
    return Image.fromarray(rgb, mode="RGB")


def evaluate_detected_people(
    width: int,
    height: int,
    people: list[tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]],
    category: str,
    *,
    require_single_person: bool = True,
) -> PoseCheckReport:
    """Evaluate person pose quality matching scripts/check_person.py rules."""
    if category not in _REQUIRED_KP:
        raise ValueError(f"category không hợp lệ: {category!r}")
    errors: list[str] = []
    warnings: list[str] = []

    if min(width, height) < 512:
        warnings.append(f"Ảnh nhỏ ({width}×{height}); nếu có thể hãy bật độ phân giải webcam cao hơn.")
    if width > height:
        warnings.append("Ảnh đang nằm ngang: nên bật 'Cắt dọc 2:3' để người không bị thu nhỏ.")

    if not people:
        errors.append("Không tìm thấy người trong ảnh. Hãy đứng vào giữa khung và đủ sáng.")
        return PoseCheckReport(ok=False, errors=errors, warnings=warnings, people_count=0)

    def _area(item: tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]) -> float:
        x0, y0, x1, y1 = item[0]
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    ranked = sorted(people, key=_area, reverse=True)
    main_box, main_kps, main_scores = ranked[0]
    if len(ranked) > 1:
        if require_single_person:
            errors.append(f"Phát hiện {len(ranked)} người trong khung. Hãy đứng một mình trong khung hình.")
        else:
            warnings.append(f"Phát hiện {len(ranked)} người; hệ thống sẽ chọn người lớn nhất.")

    x0, y0, x1, y1 = main_box
    scale = min(MODEL_WIDTH / float(width), MODEL_HEIGHT / float(height))
    person_height = (y1 - y0) * scale / float(MODEL_HEIGHT)
    if person_height < 0.45:
        errors.append(f"Người hơi nhỏ ({person_height:.0%} khung, tối thiểu 45%). Hãy đứng gần camera hơn.")
    elif person_height < 0.65:
        warnings.append(f"Người chiếm {person_height:.0%} khung; đứng gần hơn chút ảnh sẽ nét hơn.")

    def _visible(kp_idx: int) -> bool:
        kx, ky = main_kps[kp_idx]
        return bool(main_scores[kp_idx] >= 0.3 and 0 <= kx < width and 0 <= ky < height)

    visible = {name: _visible(idx) for name, idx in _KP.items()}
    missing = [name for name in _REQUIRED_KP[category] if not visible[name]]
    if missing:
        errors.append(
            f"Chưa thấy rõ {', '.join(missing)} (cần cho {category}). Hãy lùi ra xa camera hơn một chút."
        )
    soft_missing = [name for name in _RECOMMENDED_KP[category] if not visible[name]]
    if soft_missing:
        warnings.append(f"Chưa thấy rõ {', '.join(soft_missing)}; độ dài tay/gấu áo có thể kém chính xác.")

    return PoseCheckReport(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        people_count=len(ranked),
        person_height_ratio=round(float(person_height), 3),
    )


class CpuPoseChecker:
    """Frozen-safe CPU DWPose checker (uses zero GPU VRAM)."""

    def __init__(self, weights_dir: Path) -> None:
        import onnxruntime as ort
        from fashn_vton.dwpose import onnxdet, onnxpose

        dwpose_dir = weights_dir / "dwpose"
        det_path = dwpose_dir / "yolox_l.onnx"
        pose_path = dwpose_dir / "dw-ll_ucoco_384.onnx"
        if not det_path.is_file() or not pose_path.is_file():
            raise FileNotFoundError(f"Thiếu trọng số DWPose trong {dwpose_dir}")

        self._onnxdet = onnxdet
        self._onnxpose = onnxpose
        providers = ["CPUExecutionProvider"]
        self._session_det = ort.InferenceSession(str(det_path), providers=providers)
        self._session_pose = ort.InferenceSession(str(pose_path), providers=providers)
        self.weights_dir = weights_dir.resolve()

    def check_pil(
        self,
        person_rgb: Image.Image,
        category: str,
        *,
        require_single_person: bool = True,
    ) -> PoseCheckReport:
        t0 = time.perf_counter()
        rgb_pil = normalize_pil_to_rgb(person_rgb)
        orig_w, orig_h = rgb_pil.size
        resized_pil = pre_resize_pil(rgb_pil, max_dim=max(MODEL_WIDTH, MODEL_HEIGHT))
        res_w, res_h = resized_pil.size
        bgr = np.ascontiguousarray(np.array(resized_pil)[..., ::-1])

        boxes = self._onnxdet.inference_detector(self._session_det, bgr)
        people: list[tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]] = []
        if len(boxes) > 0:
            keypoints, scores = self._onnxpose.inference_pose(self._session_pose, boxes, bgr)
            scale_x = orig_w / float(res_w)
            scale_y = orig_h / float(res_h)
            for box, kps, sc in zip(boxes, keypoints, scores):
                x0, y0, x1, y1 = map(float, box)
                scaled_kps = np.asarray(kps, dtype=np.float32).copy()
                scaled_kps[..., 0] *= scale_x
                scaled_kps[..., 1] *= scale_y
                people.append(((x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y), scaled_kps, np.asarray(sc)))

        report = evaluate_detected_people(
            orig_w,
            orig_h,
            people,
            category,
            require_single_person=require_single_person,
        )
        report.elapsed_seconds = round(time.perf_counter() - t0, 2)
        return report


def build_comparison_strip(
    person_rgb: Image.Image,
    garment_rgb: Image.Image,
    result_rgb: Image.Image,
    *,
    panel_height: int = 720,
    mode_label: str = "Kết quả",
) -> Image.Image:
    """Create a crisp 3-column comparison strip: Người gốc | Trang phục | Kết quả."""
    panels = [
        ("Anh goc", normalize_pil_to_rgb(person_rgb)),
        ("Trang phuc", normalize_pil_to_rgb(garment_rgb)),
        (mode_label, normalize_pil_to_rgb(result_rgb)),
    ]
    header_h = 34
    gap = 12
    resized_panels: list[tuple[str, Image.Image]] = []
    for title, img in panels:
        scale = panel_height / float(img.height)
        new_w = max(1, int(round(img.width * scale)))
        resized_panels.append((title, img.resize((new_w, panel_height), Image.Resampling.BICUBIC)))

    total_w = sum(im.width for _, im in resized_panels) + gap * (len(resized_panels) + 1)
    canvas = Image.new("RGB", (total_w, panel_height + header_h + gap), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    x = gap
    for title, im in resized_panels:
        draw.text((x + 6, 10), title, fill=(235, 240, 248))
        canvas.paste(im, (x, header_h))
        x += im.width + gap
    return canvas


class TryOnDemoEngine:
    """Thread-safe inference engine managing FASHN 1.5 (parser-free) + instant LoRA switching."""

    def __init__(self, weights_dir: str | Path, *, device: str | None = None) -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.requested_device = device
        self._lock = threading.Lock()
        self._pipeline = None
        self._pose_checker: CpuPoseChecker | None = None
        self._loaded_lora_file: Path | None = None
        self._loaded_lora_rank: int | None = None
        self._loaded_lora_patch_mixer: bool | None = None
        self._lora_active: bool = False
        self._lora_meta: dict[str, object] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def get_device_summary(self) -> str:
        import torch

        if self._pipeline is not None:
            dev = str(self._pipeline.device)
            dt = str(self._pipeline.inference_dtype).replace("torch.", "")
            if self._pipeline.device.type == "cuda":
                name = torch.cuda.get_device_name(self._pipeline.device)
                return f"{name} ({dt})"
            return f"{dev} ({dt})"
        if torch.cuda.is_available():
            bf16 = "bfloat16" if torch.cuda.is_bf16_supported() else "float32"
            return f"{torch.cuda.get_device_name(0)} ({bf16})"
        return "CPU (float32)"

    def ensure_pose_checker(self) -> CpuPoseChecker:
        if self._pose_checker is None or self._pose_checker.weights_dir != self.weights_dir:
            self._pose_checker = CpuPoseChecker(self.weights_dir)
        return self._pose_checker

    def check_person(
        self,
        person_rgb: Image.Image,
        category: str,
        *,
        require_single_person: bool = True,
    ) -> PoseCheckReport:
        checker = self.ensure_pose_checker()
        return checker.check_pil(person_rgb, category, require_single_person=require_single_person)

    def ensure_pipeline_loaded(self, status_cb: Callable[[str], None] | None = None) -> None:
        if self._pipeline is not None:
            return
        if not is_valid_weights_dir(self.weights_dir):
            raise FileNotFoundError(
                f"Thư mục trọng số chưa đủ tệp (`model.safetensors`, `dwpose/*.onnx`): {self.weights_dir}"
            )
        if status_cb:
            status_cb("Đang nạp mô hình FASHN VTON 1.5 (BF16)...")
        import fashn_vton
        import torch
        from fashn_vton.dwpose import DWposeDetector
        from fashn_vton.tryon_mmdit import TryOnModel
        from safetensors.torch import load_file as st_load_file

        # 1. Nạp model.safetensors qua CPU trước rồi mới chuyển sang GPU ở BF16:
        #    - Tránh lỗi `safetensors` mmap trực tiếp lên CUDA trên Windows + torch 2.11.
        #    - Giảm đỉnh VRAM khi nạp từ ~3.9 GB xuống ~1.95 GB (rất quan trọng trên RTX 3060 6 GB).
        # 2. Giữ DWPose ONNX trên CPU để dành trọn VRAM cho TryOnModel và tránh lỗi EP khi đóng gói .exe.
        class _CpuPoseTryOnPipeline(fashn_vton.TryOnPipeline):
            def _setup_tryon_model(self):
                model_path = str(Path(self.weights_dir) / "model.safetensors")
                self.logger.info(f"Loading TryOnModel (CPU-staged -> {self.device}) from {model_path}")
                self.tryon_model = TryOnModel()
                state_dict = st_load_file(model_path, device="cpu")
                self.tryon_model.load_state_dict(state_dict, assign=True)
                del state_dict
                self.tryon_model.to(self.device, dtype=self.inference_dtype).eval()
                self.logger.info("TryOnModel loaded")

            def _setup_pose_model(self):
                dwpose_dir = str(Path(self.weights_dir) / "dwpose")
                self.logger.info(f"Loading DWPose (CPU) from {dwpose_dir}")
                self.pose_model = DWposeDetector(checkpoints_dir=dwpose_dir, device="cpu")
                self.logger.info("DWPose (CPU) loaded")

        pipeline = _CpuPoseTryOnPipeline(
            weights_dir=str(self.weights_dir),
            device=self.requested_device,
            allow_human_parser=False,
        )
        enable_rope_pe_cache(pipeline.tryon_model)
        if pipeline.device.type == "cuda":
            torch.cuda.empty_cache()

        self._pipeline = pipeline
        self._loaded_lora_file = None
        self._loaded_lora_rank = None
        self._loaded_lora_patch_mixer = None
        self._lora_active = False
        self._lora_meta = None
        if status_cb:
            status_cb(f"Đã sẵn sàng trên {self.get_device_summary()}.")

    def _reload_base_pipeline(self, status_cb: Callable[[str], None] | None = None) -> None:
        import torch

        self._pipeline = None
        self._loaded_lora_file = None
        self._loaded_lora_rank = None
        self._loaded_lora_patch_mixer = None
        self._lora_active = False
        self._lora_meta = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.ensure_pipeline_loaded(status_cb=status_cb)

    def _configure_lora(
        self,
        lora_path: str | Path | None,
        *,
        use_lora: bool,
        status_cb: Callable[[str], None] | None = None,
    ) -> str:
        assert self._pipeline is not None
        model = self._pipeline.tryon_model

        if not use_lora or not lora_path:
            if self._loaded_lora_file is not None:
                set_lora_enabled(model, False)
            self._lora_active = False
            return "Base FASHN 1.5"

        weights_file, _ = resolve_lora_weights_file(lora_path, weights_mode="ema")
        if self._loaded_lora_file == weights_file:
            set_lora_enabled(model, True)
            self._lora_active = True
            return f"LoRA ({weights_file.parent.name if weights_file.name.endswith('weights.safetensors') else weights_file.stem})"

        # Đã có LoRA native gắn sẵn? Kiểm tra xem có thể nạp ghi đè tại chỗ không.
        has_native_lora = any(isinstance(m, LoRALinear) for m in model.modules())
        if has_native_lora:
            if status_cb:
                status_cb(f"Đang nạp LoRA mới: {weights_file.name}...")
            try:
                load_lora_weights(model, weights_file)
                set_lora_enabled(model, True)
                self._loaded_lora_file = weights_file
                self._lora_active = True
                return f"LoRA ({weights_file.stem})"
            except RuntimeError:
                # Khác rank hoặc train_patch_mixer -> nạp lại base sạch rồi gắn LoRA mới
                self._reload_base_pipeline(status_cb=status_cb)
                assert self._pipeline is not None
                model = self._pipeline.tryon_model

        if status_cb:
            status_cb(f"Đang gắn LoRA adapter ({weights_file.name})...")
        import torch

        infer_dtype = self._pipeline.inference_dtype if isinstance(self._pipeline.inference_dtype, torch.dtype) else None
        meta = load_lora_checkpoint_into_model(
            model,
            weights_file,
            weights_mode="ema",
            device=self._pipeline.device,
            dtype=infer_dtype,
            backend="native",  # Native LoRALinear: không cần peft, bật/tắt 0ms
        )
        self._loaded_lora_file = weights_file
        self._loaded_lora_rank = int(meta["rank"])
        self._loaded_lora_patch_mixer = bool(meta["train_patch_mixer"])
        self._lora_meta = meta
        self._lora_active = True
        if self._pipeline.device.type == "cuda":
            torch.cuda.empty_cache()

        step_tag = f"step {meta['global_step']}" if meta.get("global_step") is not None else weights_file.stem
        return f"LoRA ({step_tag}, r={meta['rank']})"

    def run_tryon(
        self,
        *,
        person_image: Image.Image,
        garment_image: Image.Image | str | Path,
        category: Literal["tops", "bottoms", "one-pieces"] = "tops",
        num_timesteps: int = 15,
        guidance_scale: float = 1.5,
        seed: int = 42,
        use_lora: bool = False,
        lora_path: str | Path | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> TryOnRunResult:
        if category not in VALID_CATEGORIES:
            raise ValueError(f"Danh mục không hợp lệ: {category!r}")
        if num_timesteps < 1:
            raise ValueError(f"num_timesteps phải >= 1, nhận {num_timesteps}")

        person_rgb = normalize_pil_to_rgb(person_image)
        garment_rgb = (
            load_rgb_image(garment_image)
            if isinstance(garment_image, (str, Path))
            else normalize_pil_to_rgb(garment_image)
        )

        with self._lock:
            self.ensure_pipeline_loaded(status_cb=status_cb)
            assert self._pipeline is not None
            mode_label = self._configure_lora(lora_path, use_lora=use_lora, status_cb=status_cb)

            import torch

            if self._pipeline.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(self._pipeline.device)

            step_counter = [0]

            def _step_hook(_module, _inputs, _output):
                step_counter[0] += 1
                if progress_cb is not None:
                    progress_cb(min(step_counter[0], num_timesteps), num_timesteps)

            hook_target = getattr(self._pipeline.tryon_model, "final_layer", self._pipeline.tryon_model)
            handle = hook_target.register_forward_hook(_step_hook)
            if status_cb:
                status_cb(f"Đang thử đồ ({mode_label}, {num_timesteps} bước)...")
            t0 = time.perf_counter()
            try:
                output = self._pipeline(
                    person_image=person_rgb,
                    garment_image=garment_rgb,
                    category=category,
                    garment_photo_type="flat-lay",
                    num_samples=1,
                    num_timesteps=num_timesteps,
                    guidance_scale=guidance_scale,
                    seed=seed,
                    segmentation_free=True,
                )
            finally:
                handle.remove()

            elapsed = round(time.perf_counter() - t0, 2)
            peak_vram_mb: float | None = None
            if self._pipeline.device.type == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated(self._pipeline.device) / (1024**2), 1)
                torch.cuda.empty_cache()

            return TryOnRunResult(
                image=output.images[0],
                elapsed_seconds=elapsed,
                device=str(self._pipeline.device),
                dtype=str(self._pipeline.inference_dtype).replace("torch.", ""),
                mode_label=mode_label,
                peak_vram_mb=peak_vram_mb,
                num_timesteps=num_timesteps,
                guidance_scale=guidance_scale,
                seed=seed,
                category=category,
            )
