# MORI VTON — Real-Time 3D Camera Try-On & FASHN VTON 1.5 LoRA Pipeline

Hệ thống thử đồ ảo (Virtual Try-On) thương mại-an toàn cho **MORI**, kết hợp 2 chế độ bổ trợ lẫn nhau:

1. **Camera Live 3D Virtual Try-On (30–40 FPS, GPU ModernGL):**
   - MediaPipe PoseLandmarker Lite (`world_landmarks` 3D, Apache-2.0) + bộ lọc **One-Euro 3D**.
   - Lưới **3D Garment Topology Mesh** (900 đỉnh / 1.600 tam giác thuần NumPy, **không dùng SMPL/SMPL-X**) với 6-bone Linear Blend Skinning (LBS), lỗ cổ 3D hở, ngoại suy thân dưới khi ngồi gần webcam và tự động ánh xạ **UV Texture Atlas** từ ảnh áo trải phẳng (`flat-lay`).
   - Render offscreen trên GPU bằng **ModernGL** (OpenGL 3.3 Core, MIT): Z-buffer che cổ/cằm, đổ bóng khối thích nghi ánh sáng camera và chế độ **Debug Wireframe 3D**.
2. **HD Static Try-On & LoRA Rectified Flow Fine-Tuning (FASHN VTON 1.5, Parser-Free):**
   - Suy luận ảnh tĩnh chất lượng cao `576×864` ở `bfloat16` (~2.8 GB VRAM trên RTX 3060 6 GB) với bản vá bỏ hẳn human parser phi thương mại cho chế độ `flat-lay`.
   - Pipeline huấn luyện **LoRA Rectified Flow** hoàn chỉnh (`accelerate`, gradient checkpointing, EMA, RoPE PE cache, chống rò rỉ dữ liệu & chống Identity-Copy qua pseudo-triplets), kèm notebook khép kín cho **Kaggle T4 x2** và đánh giá định lượng (`SSIM`, `LPIPS`, `FID`, `KID`).

---

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
| --- | --- |
| `apps/mori_vton_camera_app.py` | Ứng dụng Desktop **Camera Try-On Studio** (CustomTkinter + OpenCV + 3D ModernGL + FASHN 1.5 HD) |
| `src/mori_vton/live_tryon/` | Module thử đồ live 3D thời gian thực (`garment_mesh.py`, `uv_mapper.py`, `gl_renderer.py`, `pose_tracker.py`, `smoothing.py`, `camera_worker.py`) |
| `src/mori_vton/demo_engine.py` | Runtime engine nạp FASHN 1.5 BF16 (CPU-staged safetensors), kiểm tra tư thế DWPose và bật/tắt LoRA tức thì |
| `src/mori_vton/dataset.py`, `lora_model.py`, `image_io.py` | Dataset triplet + pose cache, LoRA wrapper + gradient checkpointing + RoPE cache, chuẩn hóa ảnh EXIF/RGBA |
| `scripts/train_lora.py`, `sanity_check_train.py` | Vòng huấn luyện LoRA Rectified Flow (DDP/EMA/checkpoint resume) và kiểm tra Step-0 parity / overfit 1 batch |
| `scripts/build_pseudo_triplets.py`, `split_dataset.py`, `precompute_pose_cache.py` | Chuẩn bị dữ liệu chống Identity-Copy (hỗ trợ sharding 2 GPU), tách train/val zero-leakage và cache DWPose offline |
| `scripts/run_tryon.py`, `check_person.py`, `eval_metrics.py` | Suy luận batch CSV (`--resume`, `--lora-checkpoint`), kiểm tra chất lượng ảnh người và đo SSIM/LPIPS/FID/KID |
| `scripts/build_exe.py` | Đóng gói ứng dụng thành bản Windows độc lập `dist/MoriVtonDemo/MoriVtonDemo.exe` (`--onedir`) |
| `notebooks/kaggle_t4_train.ipynb` | Notebook huấn luyện & đánh giá khép kín cho Kaggle GPU T4 x2 |
| `patches/fashn-vton-parser-free.patch` | Bản vá tách bỏ `fashn-human-parser` cho chế độ `flat-lay` an toàn thương mại |
| `configs/` | Cấu hình huấn luyện LoRA (`train_lora.yaml` cho BF16, `train_lora_kaggle_t4.yaml` cho T4 x2 FP32) |
| `tests/` | Bộ kiểm thử tự động (92 unit test bao phủ data, LoRA, metrics, demo app và 3D live try-on) |
| `docs/` | Tài liệu nghiên cứu, kế hoạch phát triển, đánh giá giấy phép và [nhật ký làm việc & bàn giao](docs/nhat-ky-lam-viec.md) |

---

## Cài đặt & Chạy nhanh

### 1. Chạy ứng dụng Camera Try-On Studio (Windows GPU NVIDIA)

Yêu cầu Python 3.12+ và PyTorch CUDA. Trọng số FASHN VTON 1.5 (parser-free) đặt mặc định tại `%USERPROFILE%\mori-weights` (gồm `model.safetensors`, `dwpose/yolox_l.onnx`, `dwpose/dw-ll_ucoco_384.onnx`).

```powershell
# Cài package dự án + thư viện cho Live 3D & Desktop UI
pip install -e . --no-deps
pip install customtkinter opencv-python pillow mediapipe moderngl einops safetensors onnxruntime

# Chạy ứng dụng Camera Try-On Studio
python apps/mori_vton_camera_app.py

# Kiểm thử giao diện & đo FPS 3D ModernGL
python apps/mori_vton_camera_app.py --smoke-test
python apps/mori_vton_camera_app.py --benchmark-live --live-frames 50
```

Đóng gói thành file `.exe` độc lập (`--onedir`):

```powershell
python scripts/build_exe.py --weights-dir "$env:USERPROFILE\mori-weights"
```

### 2. Chạy suy luận batch `flat-lay` không dùng Human Parser

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1 -ParserFree
$python = Join-Path $env:USERPROFILE '.venvs\mori-vton-flat-lay\Scripts\python.exe'
& $python scripts/run_tryon.py --pairs data/pairs.example.csv --parser-free --validate-only
& $python scripts/run_tryon.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs.example.csv --parser-free --out outputs/flat-lay --resume
```

### 3. Huấn luyện LoRA Rectified Flow (Linux GPU CUDA)

```bash
bash scripts/setup_gpu.sh --weights-dir ~/mori-weights
python scripts/sanity_check_train.py --mode parity --weights-dir ~/mori-weights
accelerate launch --mixed_precision=bf16 scripts/train_lora.py --config configs/train_lora.yaml
```

### 4. Chạy bộ kiểm thử tự động

```powershell
python -m unittest discover -s tests -v
```

---

## Cảnh báo bản quyền & Thương mại hóa

- **An toàn thương mại (Apache-2.0 / MIT):** FASHN VTON 1.5 (chế độ `--parser-free` + `flat-lay`), DWPose ONNX, MediaPipe PoseLandmarker Lite, ModernGL, CustomTkinter, OpenCV và toàn bộ lưới 3D procedural trong `src/mori_vton/live_tryon/`.
- **KHÔNG dùng cho bản phát hành thương mại:** `fashn-human-parser` (kế thừa giấy phép NVIDIA SegFormer phi thương mại), các tập dữ liệu học thuật như VITON-HD / Dress Code / SHHQ-1.0, và mọi checkpoint LoRA huấn luyện thử nghiệm trên các tập dữ liệu học thuật đó. Dữ liệu huấn luyện bản thương mại phải là ảnh thuộc quyền sở hữu của MORI.
- Chi tiết xem tại [docs/nghien-cuu.md](docs/nghien-cuu.md).
