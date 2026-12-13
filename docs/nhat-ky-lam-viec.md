# Nhật Ký Làm Việc & Bàn Giao Kỹ Thuật — MORI VTON

- **Kho mã nguồn:** https://github.com/Cleady/mori-vton (nhánh `main`, Public)
- **Ngày tổng kết:** 13/12/2026
- **Trạng thái khi bàn giao:** Toàn bộ mã nguồn sạch (61 tệp), **92/92 unit test pass**, đã kiểm chứng chạy thực tế trên **Kaggle GPU T4 x2** (huấn luyện LoRA) và **Windows RTX 3060 Laptop 6 GB** (3D ModernGL Live Try-On + FASHN 1.5 BF16 HD + đóng gói `.exe`).

---

## 1. Tóm tắt các giai đoạn đã hoàn thành

### Giai đoạn 1 — Kiểm toán kỹ thuật toàn diện (Pre-Training Audit)
- Rà soát toàn bộ pipeline gốc FASHN VTON 1.5 và codebase `mori-vton`, chốt và xử lý các lỗi nền tảng:
  1. **Ảnh EXIF & kênh Alpha:** Chuẩn hóa thống nhất qua `src/mori_vton/image_io.py` (`load_rgb_image`: `ImageOps.exif_transpose` + ghép nền trắng cho `RGBA`/`LA`/`P`).
  2. **Sai lệch đo Paired SSIM/LPIPS:** Bỏ `ResizePad` gây viền đệm ảo khi so sánh paired trong `scripts/eval_metrics.py`; resize `target` khớp kích thước `generated` (chặn lệch tỉ lệ > 2%), giữ `ResizePad((576, 864))` đồng nhất cho FID/KID và tự động điều chỉnh `subset_size` an toàn khi tập validation nhỏ.
  3. **Bẫy Identity-Copy ở `segmentation_free=True`:** Bổ sung cảnh báo/chặn cứng khi `ca_image == target_image` trong `src/mori_vton/dataset.py`, và xây dựng quy trình sinh ảnh người mặc áo donor A (`scripts/build_pseudo_triplets.py`).
  4. **Ổn định số học FP16:** Chặn `mixed_precision="fp16"` trong `scripts/train_lora.py` do `LayerNorm(eps=1e-6)` dễ gây `NaN`, chỉ cho phép `bf16` (GPU Ampere+) hoặc `no`/FP32 (GPU Turing như Tesla T4).
  5. **Bản quyền thương mại:** Tách và ghim cứng commit upstream FASHN `7c0f10af3f91ad4048fe9729c470a13ef905d25a` cùng bản vá `patches/fashn-vton-parser-free.patch` loại bỏ hoàn toàn `fashn-human-parser` cho chế độ `flat-lay`.

### Giai đoạn 2 — Pipeline Dữ liệu & Huấn luyện LoRA Rectified Flow (Pha A – C)
- **Chuẩn bị dữ liệu:**
  - `scripts/split_dataset.py`: tách train/val zero-leakage theo cả `person_id` lẫn `garment_id`.
  - `scripts/build_pseudo_triplets.py`: sinh pseudo-triplet chống Identity-Copy, hỗ trợ chia shard song song 2 GPU (`--shard-index`, `--num-shards`, `--merge-shards`) và `--resume` atomic write.
  - `scripts/precompute_pose_cache.py`: trích xuất và cache bản đồ DWPose `uint8` offline (tuyệt đối không chạy ONNX trong vòng lặp training).
- **Mô hình & Training Loop:**
  - `src/mori_vton/lora_model.py`: đóng băng toàn bộ trọng số gốc `TryOnModel`, gắn LoRA (`rank=16`, `alpha=16`, zero-init `lora_B`) vào `double_blocks` và `single_blocks`, tích hợp **gradient checkpointing**, **RoPE PE cache**, và backend `LoRALinear` nội bộ (tự fallback khi `peft` xung đột môi trường).
  - `src/mori_vton/rectified_flow.py` & `scripts/train_lora.py`: khóa cứng công thức Rectified Flow khớp upstream (`t ∈ [0, 1]`, `x_t = (1 - t)*eps + t*x_1`, `v_target = x_1 - eps`, MSE loss ở FP32, CFG dropout `0.1`, EMA weights, resume đầy đủ state).
  - `scripts/sanity_check_train.py`: kiểm chứng `--mode parity` (Step-0 zero-init khớp model gốc) và `--mode overfit` (overfit 1 batch).

### Giai đoạn 3 — Thử nghiệm huấn luyện & đánh giá trên Kaggle GPU T4 x2
- Đóng gói & chạy khép kín qua `notebooks/kaggle_t4_train.ipynb` và `scripts/package_kaggle.py` trên 100 cặp mẫu VITON-HD (chỉ dùng kiểm thử kỹ thuật, **phi thương mại**).
- Xác nhận chạy thành công DDP 2× T4 FP32 (Version 3: step 0 → 200; Version 4 `cleadythomas/mori-vton-resume-eval-t4`: resume xuyên phiên step 200 → 300 với `batch_size=2`, `grad_accum=4`, `eff_batch=16`, tổng thời gian 5h52m).
- **Kết quả định lượng trên 15 ảnh `val.csv` (cùng seed, `eval_metrics.py` GPU):**

| Mô hình | SSIM (↑) | LPIPS (↓) | FID (↓) |
| :--- | :---: | :---: | :---: |
| Base FASHN VTON 1.5 (parser-free) | `0.8402` | `0.1648` | `73.97` |
| **LoRA EMA `checkpoint-000300`** | **`0.8454`** | **`0.1575`** | **`68.75`** |

- **Kết luận:** Pipeline LoRA Rectified Flow cải thiện đồng đều cả 3 chỉ số và đã sẵn sàng chuyển sang huấn luyện trên bộ ảnh bản quyền của MORI.

### Giai đoạn 4 — Ứng dụng Desktop Camera Try-On Studio & Đóng gói `.exe`
- Xây dựng `src/mori_vton/demo_engine.py` và `apps/mori_vton_camera_app.py` (CustomTkinter + OpenCV):
  - Nạp trọng số `safetensors` qua CPU staging (`assign=True` rồi `.to(cuda, bfloat16)`) để khắc phục crash CUDA mmap trên Windows và giữ peak VRAM ở **~2.77 GB** trên RTX 3060 6 GB (**~28.2s** cho ảnh HD 15 bước).
  - Tự động kiểm tra tư thế DWPose (CPU), chuyển tức thì giữa Base FASHN 1.5 và LoRA `.safetensors`.
  - Tạo script `scripts/build_exe.py` đóng gói bản Windows `--onedir` (`MoriVtonDemo.exe`) kèm áo mẫu flat-lay sạch `01_mori_flatlay_tee.png` và model MediaPipe offline.

### Giai đoạn 5 — Nâng cấp Camera Live Try-On lên 3D Topology Mesh + ModernGL GPU
- **Chẩn đoán & xử lý nút thắt 7.5 FPS / 120 ms:**
  - Nguyên nhân gốc: `cv2.CAP_DSHOW` ép webcam laptop sang `YUY2` không nén bị khóa cứng ở `133.3 ms` (`7.5 FPS`) và vòng lặp cũ chạy tuần tự 1 luồng.
  - Khắc phục: chuyển sang **`cv2.CAP_MSMF`** kèm `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` (mở cam trong `0.43–0.72s`), tách kiến trúc **2 luồng pipelined** (`MoriCamCapture` + `MoriCamRender3D`), khởi tạo MediaPipe bất đồng bộ (hiện khung hình trong `~1.2s`).
- **Kiến trúc 3D thương mại-an toàn (100% MIT / Apache-2.0, không dùng SMPL/SMPL-X):**
  - `src/mori_vton/live_tryon/garment_mesh.py`: lưới 3D **900 đỉnh / 1.600 tam giác** thuần NumPy (lồng ngực ellipsoid phồng khối, cầu vai bo cong, lỗ cổ áo hở, 2 ống tay 3D), **Linear Blend Skinning 6 xương**, hỗ trợ xoay `yaw/roll` từ `world_landmarks` 3D và **ngoại suy thân dưới thông minh khi ngồi gần webcam** (hông nằm ngoài khung hình).
  - `src/mori_vton/live_tryon/uv_mapper.py`: tách nền 1 lần, chiếu orthographic thân trước + logo và 2 tay áo lên UV Atlas `768×768 RGBA`, tự trích màu vải chủ đạo + vân cotton mịn cho mặt sau và mặt trong cổ áo.
  - `src/mori_vton/live_tryon/gl_renderer.py`: render 3 pass trên GPU bằng **ModernGL** (OpenGL 3.3 Core): (1) Depth-only Z-buffer occluder cổ/cằm xoay theo yaw, (2) Shader vải wrap-diffuse + side-AO + Fresnel + mặt trong tối màu + thích nghi ánh sáng camera, (3) Debug Wireframe 3D (xanh ngọc + khung cổ vàng hổ phách).
  - Cập nhật UI: thêm công tắc **"Mặc thử trực tiếp 3D (Live Filter)"**, ô tích **"Hiện lưới 3D (Debug Wireframe)"**, và thanh trượt **"Phồng ngực"** (`0.60x – 1.50x`).
- **Hiệu năng thực đo trên NVIDIA GeForce RTX 3060 Laptop GPU:**
  - `640×480`: **38.2 – 40.4 FPS** (`24.7 – 26.2 ms/frame`, riêng ModernGL GPU `~3.1 – 3.4 ms`)
  - `1280×720`: **31.8 – 35.0 FPS** (`28.5 – 31.5 ms/frame`, riêng ModernGL GPU `~5.0 – 6.2 ms`)
  - Đã kiểm chứng chạy trực tiếp trong bản đóng gói `MoriVtonDemo.exe` (`smoke_test: ok`, `3D-GL` 35–38 FPS) và **92/92 unit tests pass**.

---

## 2. Lưu ý quan trọng trước khi xóa thư mục cục bộ

| Thành phần | Vị trí | Trạng thái khi xóa thư mục `mori-vton-main` |
| :--- | :--- | :--- |
| **Toàn bộ mã nguồn, scripts, tests, docs, notebook** | GitHub `https://github.com/Cleady/mori-vton` | **An toàn 100%** trên GitHub (`main`) |
| **Trọng số FASHN 1.5 + DWPose + MediaPipe** | `%USERPROFILE%\mori-weights\` | **Không bị xóa** (nằm ngoài thư mục dự án) |
| **Môi trường ảo Python CUDA** | `%USERPROFILE%\.venvs\mori-vton-cuda\` | **Không bị xóa** (nằm ngoài thư mục dự án) |
| **Artifacts & checkpoint test Kaggle (VITON-HD)** | Kaggle (`cleadythomas/mori-vton-v3-artifacts` & `mori-vton-resume-eval-t4`) | **Vẫn lưu trên Kaggle** (chỉ dùng tham khảo kỹ thuật, phi thương mại) |
| **Bản đóng gói `dist/MoriVtonDemo/MoriVtonDemo.exe`** | Trong thư mục `dist/` (bị gitignore do nặng 4.5 GB) | Sẽ bị xóa cùng thư mục; có thể build lại bất cứ lúc nào bằng `scripts/build_exe.py` (nếu muốn giữ dùng ngay, hãy copy thư mục `dist/MoriVtonDemo` ra chỗ khác trước khi xóa) |

---

## 3. Hướng dẫn khôi phục nhanh & Việc cần làm tiếp theo

### Khôi phục dự án trên máy bất kỳ
```powershell
git clone https://github.com/Cleady/mori-vton.git
cd mori-vton

# Nếu chạy lại trên chính máy cũ (đã có sẵn venv CUDA & %USERPROFILE%\mori-weights):
& "$env:USERPROFILE\.venvs\mori-vton-cuda\Scripts\python.exe" -m pip install -e . --no-deps
& "$env:USERPROFILE\.venvs\mori-vton-cuda\Scripts\python.exe" apps\mori_vton_camera_app.py

# Chạy toàn bộ 92 unit test:
& "$env:USERPROFILE\.venvs\mori-vton-cuda\Scripts\python.exe" -m unittest discover -s tests -v

# Đóng gói lại file .exe khi cần:
& "$env:USERPROFILE\.venvs\mori-vton-cuda\Scripts\python.exe" scripts\build_exe.py --python "$env:USERPROFILE\.venvs\mori-vton-cuda\Scripts\python.exe" --weights-dir "$env:USERPROFILE\mori-weights"
```

### Lộ trình tiếp theo để thương mại hóa MORI
1. Thu thập bộ ảnh **bản quyền của MORI** (ảnh người mẫu mặc đồ MORI + ảnh áo trải phẳng `flat-lay` sạch nền, tối ưu từ 200–500 cặp cho vòng LoRA đầu tiên).
2. Chạy `scripts/build_pseudo_triplets.py` → `scripts/split_dataset.py` → `scripts/precompute_pose_cache.py` trên bộ ảnh MORI.
3. Huấn luyện LoRA thương mại (`scripts/train_lora.py --config configs/train_lora.yaml` trên GPU BF16 hoặc `notebooks/kaggle_t4_train.ipynb`) và chép file `ema_weights.safetensors` vào thư mục `lora/` cạnh `MoriVtonDemo.exe`.
4. Tinh chỉnh thêm góc cổ áo / chất liệu vải 3D trong `src/mori_vton/live_tryon/` theo phản hồi thực tế khi khách hàng đứng thử trước gương/camera.
