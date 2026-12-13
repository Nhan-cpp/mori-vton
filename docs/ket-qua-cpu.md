# Chạy thử FASHN VTON 1.5 trên CPU

Ngày bắt đầu 04/12/2026. Máy chạy Windows 11, PowerShell 5.1, RAM 16 GB, đồ họa Intel UHD. Python `3.12.10` lấy từ `py -3.12`.

## Thiết lập

Chạy lệnh sau từ thư mục gốc của MORI.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1
```

1. Tạo môi trường tại `%USERPROFILE%\.venvs\mori-vton`. Cài `torch 2.7.1+cpu` và `torchvision 0.22.1+cpu` từ chỉ mục CPU của PyTorch.
2. Clone nông repo FASHN vào `fashn-src` trong venv. Lượt chạy dùng commit `7c0f10af3f91ad4048fe9729c470a13ef905d25a`. Cài gói từ checkout này qua pip, với phụ thuộc từ PyPI.
3. Dùng `scripts/download_weights.py` từ cùng checkout để đưa trọng số thử áo và DWPose vào `%USERPROFILE%\mori-weights`. Trình tải lưu trọng số human parser trong cache Hugging Face để pipeline dùng lại.
4. Chạy DWPose trên `data/mau/model.webp`. Script kiểm tra cả hai phiên ONNX dùng `CPUExecutionProvider` và có kết quả điểm khớp.

### Phiên bản và dung lượng

| Gói | Phiên bản |
| --- | --- |
| torch | 2.7.1+cpu |
| torchvision | 0.22.1+cpu |
| fashn-vton | 1.5.0 |
| fashn-human-parser | 0.1.1 |
| onnxruntime-gpu | 1.32.0 |
| transformers | 5.26.0 |
| huggingface-hub | 2.6.0 |
| safetensors | 0.8.0 |
| numpy | 2.5.4 |
| opencv-python | 5.1.0.95 |
| pillow | 13.0.0 |

`pip check` báo không có phụ thuộc bị lỗi. Cả hai phiên DWPose chạy thành công với `CPUExecutionProvider` từ wheel `onnxruntime-gpu`. Giữ wheel này theo khai báo của FASHN. Script có nhánh thay bằng `onnxruntime` nếu phép thử CPU thất bại với wheel GPU.

| Tệp đã tải | Byte |
| --- | ---: |
| TryOnModel `model.safetensors` | 1.943.668.048 |
| DWPose `yolox_l.onnx` | 216.746.733 |
| DWPose `dw-ll_ucoco_384.onnx` | 134.399.116 |
| Human parser `model.safetensors` và `config.json` | 256.148.006 |
| **Tổng tệp mô hình và cấu hình** | **2.550.961.903** |

Pip báo khoảng 460,7 MB wheel tải mới, gồm 217,7 MB cho torch và torchvision. Con số này bỏ qua wheel lấy lại từ cache. Cộng kích thước tệp mô hình và Git pack khoảng 0,22 MB, tổng ước tính khoảng **3,01 GB theo đơn vị thập phân**. Ước tính dựa trên kích thước tệp và log pip, không đo lưu lượng mạng.

## Lệnh chạy thử

```powershell
$python = Join-Path $env:USERPROFILE '.venvs\mori-vton\Scripts\python.exe'
& $python scripts/run_tryon.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs.example.csv --num-timesteps 20 --device cpu --out outputs/cpu-smoke
```

CSV có một cặp `mau-01` với hai ảnh WebP có sẵn trong repo. Lượt đo gọi cùng entry point và tham số qua `runpy` để lấy `PeakWorkingSetSize` từ Windows ngay trước khi tiến trình thoát. Dùng `HF_HUB_OFFLINE=1` để đọc toàn bộ trọng số từ đĩa.

## Kết quả ngày 05/12/2026

| Phép đo | Kết quả |
| --- | ---: |
| Nạp TryOnModel, DWPose và human parser | 10,86 giây |
| Xử lý ảnh `mau-01`, gồm tiền xử lý và 20 bước lấy mẫu | 2.735,08 giây (45 phút 35,08 giây) |
| Toàn bộ lượt chạy có đo RAM | 2.754,76 giây |
| RAM đỉnh của tiến trình Python (working set) | 7.018.676.224 byte (6,54 GiB) |

Lệnh thoát với mã 0. Đã mở và giải mã `outputs/cpu-smoke/mau-01.png` bằng Pillow, xác nhận ảnh RGB 576 × 864. `outputs/cpu-smoke/run.json` ghi đúng thiết bị CPU, 20 bước và một ảnh kết quả.

## Lỗi đã gặp

- Sandbox trả về `WinError 5` khi tạo `%USERPROFILE%\.venvs`. Chạy lại với quyền ghi ngoài repo để tạo được venv.
- PowerShell 5.1 sinh `NativeCommandError` khi kiểm tra import trong venv mới. Script giờ dùng mã thoát cho các phép kiểm tra có thể thất bại và dừng khi lệnh cài đặt hoặc kiểm tra bắt buộc trả về lỗi.
- Lệnh chạy thử ban đầu bằng Python hệ thống đọc qua CSV rồi dừng tại `ModuleNotFoundError: No module named 'fashn_vton'`. Lệnh chạy thử chính dùng Python trong venv.
- Hugging Face báo tải ẩn danh và cache Windows không dùng được symlink. Các tệp vẫn tải vào cache và pipeline đọc được khi chạy ngoại tuyến.
- Lần kiểm tra chạy lại bị sandbox chặn ghi tệp khóa Hugging Face. Script giờ kiểm tra trực tiếp ba tệp trọng số và nạp thử human parser từ cache ngoại tuyến trước khi quyết định có gọi trình tải hay không.

Sau khi sửa, chạy lại với `HF_HUB_OFFLINE=1` thoát mã 0, bỏ qua cài đặt và tải lại trọng số, rồi chạy thành công phép thử DWPose.

## Kiểm chứng đường chạy `flat-lay` ngày 07/12/2026

`setup_env.ps1 -ParserFree` cài gói `fashn-vton` phiên bản `1.5.0+mori.1` trong venv Python 3.12 riêng. `fashn_human_parser` không có trong venv. Hai phiên DWPose chạy với `CPUExecutionProvider` của ONNX Runtime 1.32.0 trên ảnh mẫu.

Một lượt suy luận bằng mã nguồn đã áp dụng bản vá, với import parser bị chặn, đã vượt qua kiểm tra tư thế và sinh ảnh PNG RGB 576 × 864. Đầu vào là ảnh người mẫu FASHN và hình áo trải phẳng tổng hợp. Dùng CPU `float32`, một bước suy luận và seed 42. Thời gian nạp mô hình là 21,54 giây và thời gian xử lý cặp là 190,84 giây. Lượt thử chứng minh pipeline chạy đến bước ghi ảnh. Đánh giá chất lượng cần ảnh MORI và cấu hình baseline ở [quy trình đánh giá](danh-gia.md).
