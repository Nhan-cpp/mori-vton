#!/usr/bin/env python3
"""Đóng gói ứng dụng thử đồ Camera MORI VTON thành gói Windows `.exe` (--onedir).

Thiết kế tối ưu cho Windows GPU (RTX 3060 6 GB BF16):
- Dùng `--onedir` để mở app tức thì, không giải nén vài GB ra %TEMP% mỗi lần chạy.
- Loại trừ rõ ràng các gói nặng không liên quan khỏi site-packages (tensorflow, paddle, scipy,
  matplotlib, selenium, easyocr...) để thư mục đóng gói sạch và gọn tối đa.
- Đặt sẵn `garments/`, `lora/`, `config.json` (trỏ tới `%USERPROFILE%/mori-weights` để không nhân đôi
  2.3 GB trọng số trên đĩa) và `HUONG_DAN_CHAY.txt` bên cạnh `MoriVtonDemo.exe`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPT = REPO_ROOT / "apps" / "mori_vton_camera_app.py"

EXCLUDED_MODULES = [
    "tensorflow",
    "tensorboard",
    "keras",
    "paddle",
    "paddlepaddle",
    "paddleocr",
    "paddlex",
    "easyocr",
    "scipy",
    "sklearn",
    "scikit-image",
    "skimage",
    "pandas",
    "pyarrow",
    "selenium",
    "pygame",
    "fitz",
    "pymupdf",
    "pdfplumber",
    "pdfminer",
    "fastapi",
    "uvicorn",
    "starlette",
    "jupyter_core",
    "nbformat",
    "jupytext",
    "pytest",
    "kaggle",
    "kagglesdk",
    "peft",
    "accelerate",
    "torchmetrics",
    "lpips",
    "transformers",
    "tokenizers",
    "modelscope",
    "aistudio_sdk",
    "pytesseract",
    "docx",
    "pptx",
    "openpyxl",
    "xlsxwriter",
    "yt_dlp",
    "lxml",
    "bs4",
    "cryptography",
    "grpc",
    "h5py",
    "IPython",
]


def _default_weights_dir() -> Path:
    return Path.home() / "mori-weights"


def _write_readme(bundle_dir: Path, weights_dir: Path) -> None:
    text = f"""MORI VTON — Camera Try-On Studio (Bản thử nghiệm Windows GPU)
================================================================

1. CÁCH CHẠY
   - Nhấp đúp `MoriVtonDemo.exe`.
   - App tự động đọc trọng số FASHN VTON 1.5 tại:
     {weights_dir}
   - Nếu copy thư mục `MoriVtonDemo/` sang máy khác có GPU NVIDIA:
     Copy kèm thư mục `mori-weights` vào cùng thư mục với `MoriVtonDemo.exe` và đổi tên thành `weights`,
     hoặc bấm nút "Chọn thư mục weights..." ở góc trên bên phải của app.

2. THỬ ĐỒ BẰNG CAMERA
   - **Xem trước trực tiếp 3D thời gian thực (Live Filter 3D - ModernGL GPU):**
     Bật công tắc "Mặc thử trực tiếp 3D (Live Filter)" ở cột 1 -> có thể tích "Hiện lưới 3D (Debug Wireframe)"
     để kiểm tra độ ôm khối 3D trên vai/ngực/cổ, và chỉnh nhanh Độ rộng / Độ dài / Vị trí dọc / Phồng ngực.
     Chế độ này dùng MediaPipe Pose 3D (Apache-2.0) + lưới 3D LBS + render GPU ModernGL (MIT), tự ước lượng
     thân dưới khi ngồi gần webcam và dùng Z-buffer che cổ/cằm.
     Nên chọn ảnh áo trải phẳng (flat-lay), ví dụ `01_mori_flatlay_tee.png` có sẵn hoặc ảnh sản phẩm của MORI.
   - **Thử đồ ảnh tĩnh chất lượng cao (FASHN VTON 1.5 HD):**
     Bật "Cắt dọc 2:3", đứng cách camera khoảng 1.5 - 2m để thấy rõ vai và hông -> bấm "Đếm ngược 3s"
     hoặc "Chụp ngay" (hệ thống tự lấy ảnh gốc sạch không dính lớp Live Filter) -> bấm "THỬ ĐỒ NGAY".
   - Ảnh kết quả được tự lưu trong thư mục `saved_tryons/`.

3. GẮN THÊM LoRA MỚI (KHÔNG CẦN BUILD LẠI .EXE)
   - Chỉ cần chép file `.safetensors` mới (ví dụ LoRA huấn luyện trên ảnh MORI) vào thư mục `lora/`
     bên cạnh `MoriVtonDemo.exe`, mở lại app và chọn ở chế độ "LoRA Adapter".

4. LƯU Ý BẢN QUYỀN
   - Chế độ mặc định "Base FASHN 1.5" (parser-free) dùng 100% thành phần Apache-2.0.
   - Mọi file LoRA gắn nhãn `[Test]` / `viton` chỉ dùng kiểm thử kỹ thuật nội bộ, không dùng thương mại.
"""
    (bundle_dir / "HUONG_DAN_CHAY.txt").write_text(text, encoding="utf-8")


def _generate_demo_flatlay_tee(out_path: Path) -> None:
    """Create a clean, commercial-safe synthetic flat-lay MORI T-shirt PNG (RGBA) for instant Live Filter testing."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    w, h = 560, 660
    mask = np.zeros((h, w), dtype=np.uint8)
    # Dáng áo thun cổ tròn trải phẳng có tay ngắn cân đối
    outline = np.array(
        [
            [205, 42],   # Đỉnh vai-cổ trái
            [125, 76],   # Đầu vai trái
            [36, 178],   # Mép trên tay trái
            [92, 250],   # Mép dưới cổ tay trái
            [142, 224],  # Nách trái
            [134, 430],  # Eo trái
            [126, 612],  # Gấu trái
            [434, 612],  # Gấu phải
            [426, 430],  # Eo phải
            [418, 224],  # Nách phải
            [468, 250],  # Mép dưới cổ tay phải
            [524, 178],  # Mép trên tay phải
            [435, 76],   # Đầu vai phải
            [355, 42],   # Đỉnh vai-cổ phải
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [outline], 255)
    # Khoét cổ tròn mềm phía trước
    cv2.ellipse(mask, (280, 44), (74, 48), 0, 0, 180, 0, -1)
    mask = cv2.GaussianBlur(mask, (5, 5), sigmaX=1.0)

    # Nền vải cotton than chì với đổ bóng khối nhẹ ở 2 bên thân và nếp gấu
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x_norm = (xx - 280.0) / 220.0
    shade = 1.0 - 0.14 * np.clip(x_norm * x_norm, 0.0, 1.2) + 0.04 * np.sin(yy / 28.0)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 32.0 * shade
    rgb[:, :, 1] = 36.0 * shade
    rgb[:, :, 2] = 44.0 * shade
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    # Viền cổ bo gân tinh tế
    cv2.ellipse(rgb_u8, (280, 44), (78, 52), 0, 10, 170, (48, 54, 66), 6, lineType=cv2.LINE_AA)
    # Đường may gấu áo & cổ tay
    cv2.line(rgb_u8, (132, 594), (428, 594), (48, 54, 66), 2, lineType=cv2.LINE_AA)

    # In chữ MORI sắc nét trên ngực áo
    cv2.putText(rgb_u8, "MORI", (198, 232), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (240, 244, 250), 5, cv2.LINE_AA)
    cv2.putText(rgb_u8, "STUDIO", (228, 266), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (165, 195, 230), 2, cv2.LINE_AA)

    rgba = np.dstack([rgb_u8, mask])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_path)


def stage_external_assets(
    bundle_dir: Path,
    *,
    weights_dir: Path,
    include_test_lora: bool = True,
) -> None:
    garments_dir = bundle_dir / "garments"
    garments_dir.mkdir(parents=True, exist_ok=True)
    _generate_demo_flatlay_tee(garments_dir / "01_mori_flatlay_tee.png")
    for sample_name in ("garment.webp", "model.webp"):
        src = REPO_ROOT / "data" / "mau" / sample_name
        if src.is_file():
            shutil.copy2(src, garments_dir / sample_name)

    # Đóng gói sẵn model MediaPipe PoseLandmarker Lite (~5.8 MB, Apache-2.0) để Live Filter chạy offline 100%
    live_model_src = weights_dir / "live" / "pose_landmarker_lite.task"
    if not live_model_src.is_file():
        live_model_src = Path.home() / "mori-weights" / "live" / "pose_landmarker_lite.task"
    if live_model_src.is_file():
        live_models_dir = bundle_dir / "live_models"
        live_models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(live_model_src, live_models_dir / "pose_landmarker_lite.task")

    lora_dir = bundle_dir / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    (lora_dir / "README.txt").write_text(
        "Chép file LoRA (.safetensors) vào thư mục này để dùng trong app mà không cần build lại .exe.\n",
        encoding="utf-8",
    )
    copied_lora_path = ""
    if include_test_lora:
        test_lora_src = (
            REPO_ROOT
            / "outputs"
            / "kaggle-resume-eval"
            / "outputs"
            / "lora-viton-t4"
            / "checkpoint-000300"
            / "ema_weights.safetensors"
        )
        if test_lora_src.is_file():
            dst = lora_dir / "viton_test_step300_noncommercial_ema.safetensors"
            shutil.copy2(test_lora_src, dst)
            copied_lora_path = str(dst.resolve())

    cfg = {
        "weights_dir": str(weights_dir.resolve()) if weights_dir.exists() else "",
        "lora_path": copied_lora_path,
        "use_lora": False,
        "camera_index": 0,
        "mirror_preview": True,
        "crop_portrait": True,
        "category": "tops",
        "num_timesteps": 15,
        "guidance_scale": 1.5,
        "seed": 42,
        "random_seed": False,
        "bypass_pose_check": False,
        "live_filter_enabled": False,
        "live_width_scale": 1.0,
        "live_length_scale": 1.0,
        "live_offset_y": 0.0,
        "live_chest_depth": 1.0,
        "live_show_wireframe": False,
    }
    (bundle_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / "saved_tryons").mkdir(parents=True, exist_ok=True)
    _write_readme(bundle_dir, weights_dir)


def build_exe(
    *,
    python_exe: str,
    name: str = "MoriVtonDemo",
    dist_dir: Path = REPO_ROOT / "dist",
    work_dir: Path = REPO_ROOT / "build" / "pyinstaller",
    console: bool = False,
    weights_dir: Path | None = None,
    include_test_lora: bool = True,
    clean_build_dir: bool = True,
) -> Path:
    if not ENTRY_SCRIPT.is_file():
        raise FileNotFoundError(f"Không tìm thấy entry script: {ENTRY_SCRIPT}")

    # Xác định đường dẫn customtkinter & fashn_vton trong chính Python được dùng để build
    probe_code = (
        "import json, pathlib, customtkinter, fashn_vton; "
        "print(json.dumps({"
        "'ctk': str(pathlib.Path(customtkinter.__file__).resolve().parent), "
        "'fashn': str(pathlib.Path(fashn_vton.__file__).resolve().parent)"
        "}))"
    )
    probe = subprocess.run([python_exe, "-c", probe_code], capture_output=True, text=True, check=True)
    pkg_paths = json.loads(probe.stdout.strip())

    cmd = [
        python_exe,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(REPO_ROOT / "src"),
        "--add-data",
        f"{pkg_paths['ctk']};customtkinter",
        "--add-data",
        f"{pkg_paths['fashn']};fashn_vton",
        "--collect-submodules",
        "fashn_vton",
        "--collect-submodules",
        "mori_vton",
        "--collect-submodules",
        "einops",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "safetensors",
        "--collect-all",
        "mediapipe",
        "--collect-all",
        "moderngl",
        "--collect-all",
        "glcontext",
        "--hidden-import",
        "PIL._tkinter_finder",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "matplotlib",
    ]
    if not console:
        cmd.append("--windowed")
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ENTRY_SCRIPT))

    print("Đang chạy PyInstaller...")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    bundle_dir = dist_dir / name
    exe_path = bundle_dir / f"{name}.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Không tìm thấy tệp thực thi sau build: {exe_path}")

    stage_external_assets(
        bundle_dir,
        weights_dir=weights_dir or _default_weights_dir(),
        include_test_lora=include_test_lora,
    )

    if clean_build_dir and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
        if work_dir.parent.name == "build" and not any(work_dir.parent.iterdir()):
            work_dir.parent.rmdir()

    return exe_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default=sys.executable, help="Python executable trong venv CUDA (mặc định: sys.executable)")
    ap.add_argument("--name", default="MoriVtonDemo", help="Tên file .exe và thư mục dist")
    ap.add_argument("--dist-dir", type=Path, default=REPO_ROOT / "dist")
    ap.add_argument("--weights-dir", type=Path, default=_default_weights_dir())
    ap.add_argument("--console", action="store_true", help="Giữ cửa sổ console (dùng để debug)")
    ap.add_argument("--no-test-lora", action="store_true", help="Không copy file LoRA test VITON-HD vào gói")
    ap.add_argument("--keep-build-dir", action="store_true", help="Giữ thư mục build/ tạm sau khi đóng gói")
    args = ap.parse_args(argv)

    exe_path = build_exe(
        python_exe=args.python,
        name=args.name,
        dist_dir=args.dist_dir,
        console=args.console,
        weights_dir=args.weights_dir,
        include_test_lora=not args.no_test_lora,
        clean_build_dir=not args.keep_build_dir,
    )
    print(f"Đóng gói thành công: {exe_path}")
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        if _s is not None and hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8")
    sys.exit(main())
