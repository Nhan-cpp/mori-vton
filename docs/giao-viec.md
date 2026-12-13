# Giao việc cho agent trong Parallel AI Console

Mỗi mục là một task trong console: workspace là repo này, bật **Tạo Git worktree riêng cho mỗi phiên**. Các task độc lập, không sửa chung file, nên chạy song song được. Bạn xem diff trong tab **Thay đổi** rồi tự merge. Console không tự commit hay push.

Hiện máy chỉ có Codex CLI. Chọn chế độ chạy `on-request` để duyệt từng lệnh, hoặc `workspace-write` nếu tin tưởng task.

Phần chung, dán vào đầu mỗi prompt:

> Bạn làm việc trong repo `mori-vton` (thử áo ảo cho MORI, dựa trên FASHN VTON 1.5). Đọc `README.md`, `docs/nghien-cuu.md`, `docs/danh-gia.md` trước. Máy không có GPU NVIDIA, chỉ CPU và 16 GB RAM. Không tải hoặc dùng Dress Code hay VITON-HD. Không đưa mật khẩu, token hay khóa API vào mã. Chỉ sửa các file nêu trong task. Kết thúc bằng một đoạn tóm tắt: đã làm gì, đã kiểm tra gì, còn gì chưa xong.

## Task 1 – Môi trường và chạy thử trên CPU (vai trò: implementer)
> Tạo `scripts/setup_env.ps1`: tạo venv ở `%USERPROFILE%\.venvs\mori-vton` (ngoài repo, tránh giới hạn đường dẫn Windows), cài `fashn-vton` từ https://github.com/fashn-AI/fashn-vton-1.5 và PyTorch bản CPU, tải trọng số vào `%USERPROFILE%\mori-weights` bằng `scripts/download_weights.py` của FASHN. Kiểm tra `onnxruntime-gpu` có chạy được trên CPU không; nếu không, ghi cách thay bằng `onnxruntime`. Sau đó chạy `scripts/run_tryon.py --pairs data/pairs.example.csv --num-timesteps 20 --device cpu --out outputs/cpu-smoke` và ghi thời gian nạp mô hình, thời gian mỗi ảnh, RAM tối đa vào `docs/ket-qua-cpu.md`. Chỉ sửa `scripts/setup_env.ps1` và `docs/ket-qua-cpu.md`.

## Task 2 – Script đo chỉ số (vai trò: implementer)
> Viết `scripts/eval_metrics.py` theo `docs/danh-gia.md`: đọc `run.json` của một lần chạy và file cặp có cột `target`; paired tính SSIM và LPIPS; unpaired tính FID và KID (dùng `torchmetrics`); đưa mọi ảnh về 576×864 trước khi đo; in bảng theo category và ghi `metrics.json`. Viết test nhỏ `tests/test_eval_metrics.py` dùng ảnh tổng hợp (không cần mô hình FASHN). Chỉ sửa hai file đó và `requirements-eval.txt`.

## Task 3 – Thay bộ tách người (vai trò: planner, chỉ nghiên cứu)
> Pipeline FASHN luôn gọi `FashnHumanParser` (giấy phép NVIDIA SegFormer, phi thương mại). Tìm các mô hình human parsing có giấy phép cho phép thương mại (ghi rõ giấy phép của cả mã lẫn trọng số, kèm URL), so với bộ 18 nhãn của FASHN, và đề xuất cách thay trong `pipeline.py` (những hàm nào cần đổi, ánh xạ nhãn). Không sửa mã. Ghi kết quả vào `docs/thay-human-parser.md`.

## Task 4 – Rà soát (vai trò: reviewer, chạy sau khi task 1–3 xong)
> Rà soát diff của các nhánh `pac/...` của task 1–3: lỗi, giả định sai về API FASHN, đường dẫn Windows, giấy phép. Không sửa mã. Ghi nhận xét vào `docs/ra-soat.md`.
