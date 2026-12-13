# Kế hoạch phát triển thử áo ảo MORI

Cập nhật ngày 07/12/2026 từ bản rà soát dựa trên `02ddce5`.

**Ưu tiên:** P0 chặn các việc khác · P1 cần cho MVP · P2 cần trước khi ra mắt · P3 sau ra mắt.
**Người làm:** Dev (lập trình, có thể giao Codex qua Parallel AI Console) · MORI (vận hành, dữ liệu, quyết định) · Luật sư.

## Tổng quan

| Giai đoạn | Mục tiêu | Số hạng mục | Đã xong |
| --- | --- | ---: | ---: |
| 0. Nền tảng | Chạy được FASHN, có công cụ đo và kiểm tra | 6 | 6 |
| 1. MVP kỹ thuật | Baseline đo được trên ảnh MORI, gỡ rủi ro giấy phép | 12 | 2 |
| 2. Sẵn sàng ra mắt | Dịch vụ cho khách dùng thật, đúng luật | 12 | 0 |
| 3. Nâng cao | Chất lượng và tính năng sau ra mắt | 8 | 0 |

## Giai đoạn 0. Nền tảng (đã xong)

| # | Hạng mục | Kết quả | Tài liệu |
| --- | --- | --- | --- |
| 0.1 | Nghiên cứu FASHN VTON 1.5, giấy phép, dữ liệu | Apache-2.0 cho mô hình; bộ tách người, Dress Code, VITON-HD phi thương mại | `docs/nghien-cuu.md` |
| 0.2 | Cài môi trường và trọng số | `setup_env.ps1` chạy lại được, khoảng 3 GB | `docs/ket-qua-cpu.md` |
| 0.3 | Chạy thử 1 ảnh trên CPU | Đúng, nhưng 45,6 phút/ảnh, RAM 6,5 GiB | `docs/ket-qua-cpu.md` |
| 0.4 | Script đo chỉ số | SSIM, LPIPS, FID, KID theo category | `docs/danh-gia.md` |
| 0.5 | Nghiên cứu thay bộ tách người | Không cần bộ tách người khi `segmentation_free` + `flat-lay` | `docs/thay-human-parser.md` |
| 0.6 | Kiểm tra ảnh người | Từ chối ảnh không người, nhiều người, người nhỏ, thiếu khớp; vài giây trên CPU | `README.md` |

## Giai đoạn 1. MVP kỹ thuật (cần làm ngay)

| # | Hạng mục | Xong khi | Ưu tiên | Phụ thuộc | Người làm |
| --- | --- | --- | --- | --- | --- |
| 1.1 | **Bộ ảnh đánh giá MORI** | 100–300 cặp người–áo có giấy đồng ý của người mẫu, chia đủ 3 category và 2 loại ảnh áo; có ảnh `target` cho phần paired | P0 | 1.12 | MORI |
| 1.2 | **Thuê GPU** | Chọn nhà cung cấp, chạy `run_tryon.py` trên GPU ≥ 8 GB VRAM ở bf16, ghi thời gian và chi phí/ảnh | P0 | — | Dev + MORI duyệt chi phí |
| 1.3 | Hiệu chỉnh ngưỡng kiểm tra ảnh người | Nhánh `flat-lay` không parser đã từ chối khi phát hiện nhiều người. Trên bộ 1.1, đo tỷ lệ từ chối nhầm, cho qua nhầm và chọn sai người | P1 | 1.1 | Dev |
| 1.4 | **Đã kiểm chứng cài gói đo chỉ số** | `requirements-eval.txt` cài được trong venv Python 3.12 và test SSIM chạy đạt | P1 | — | Dev |
| 1.5 | **Đo baseline** | `metrics.json` + bảng theo category ở mốc mặc định 30 bước. Đo hai biến thể riêng là bật masking ở 30 bước và tắt masking ở 50 bước. Giữ cùng tập ID, ảnh tham chiếu theo danh mục và báo độ bao phủ | P1 | 1.1, 1.2, 1.4 | Dev |
| 1.6 | Đánh giá bằng người | Chấm A/B mù và checklist lỗi trên ít nhất 50 ảnh baseline | P1 | 1.5 | MORI |
| 1.7 | **Đã triển khai đường chạy `flat-lay` không parser** | Bản vá FASHN và trình cài đặt riêng. Kiểm thử xác nhận 0 lần gọi khi tắt masking cho `flat-lay`. Chất lượng và điều kiện ra mắt theo 1.8, 1.12 | P1 | — | Dev |
| 1.8 | So sánh chất lượng khi bỏ bộ tách người | Đo lại 1.5 chỉ với ảnh `flat-lay`; quyết định có chấp nhận chỉ hỗ trợ ảnh áo trải phẳng không | P1 | 1.5, 1.7 | Dev + MORI |
| 1.9 | Kiểm tra ảnh áo, đã có bước cơ bản | CLI từ chối ảnh không giải mã được và cảnh báo ảnh nhỏ. Còn cần gắn nhãn ảnh catalogue để kiểm tra ảnh sai loại, nhiều món hoặc nền rối | P1 | 1.1 cho phần hiệu chỉnh | Dev |
| 1.10 | Kiểm tra ảnh mờ, người bị che | Cảnh báo ảnh mờ và người bị che khuất; ngưỡng hiệu chỉnh trên 1.1 | P2 | 1.1 | Dev |
| 1.11 | Dọn kỹ thuật | Chuyển repo sang đường dẫn ngắn để dùng Git worktree; đặt tên tác giả commit thật; quyết định giữ hay bỏ thay đổi `allowScripts` trong parallelconsole | P2 | — | Dev |
| 1.12 | **Rà soát pháp lý lần 1** | Luật sư xác nhận giấy phép (FASHN, DWPose, YOLOX, bộ tách người), mẫu giấy đồng ý cho người mẫu | P0 | — | Luật sư + MORI |

## Giai đoạn 2. Sẵn sàng ra mắt (sẽ phát sinh)

| # | Hạng mục | Xong khi | Ưu tiên | Phụ thuộc | Người làm |
| --- | --- | --- | --- | --- | --- |
| 2.1 | API thử áo | Dịch vụ nhận ảnh, chạy kiểm tra ảnh, xếp hàng job, trả kết quả; có giới hạn thời gian và mã lỗi rõ ràng | P1 | 1.5, 1.7 | Dev |
| 2.2 | Hàng đợi và hạ tầng GPU | Tự tăng giảm số GPU theo tải; đo độ trễ p50/p95 và chi phí/ảnh | P1 | 1.2, 2.1 | Dev |
| 2.3 | Giao diện cho khách | Tải ảnh, xem kết quả, chọn áo từ catalogue MORI | P1 | 2.1 | Dev + MORI |
| 2.4 | Hướng dẫn chụp ảnh | Thông báo từ chối của bước kiểm tra được viết lại cho khách, kèm ảnh minh họa cách chụp đúng | P1 | 1.3, 2.3 | MORI + Dev |
| 2.5 | Chuẩn hóa ảnh catalogue | Mọi sản phẩm có ảnh áo đạt kiểm tra 1.9, ưu tiên ảnh `flat-lay` nếu chọn hướng 1.8 | P1 | 1.8, 1.9 | MORI |
| 2.6 | **Bảo vệ dữ liệu cá nhân** | Ảnh khách (có khuôn mặt) có chính sách thu thập, đồng ý, thời hạn lưu, xóa theo yêu cầu; luật sư xác nhận theo quy định Việt Nam hiện hành | P0 | 1.12 | Luật sư + Dev |
| 2.7 | Lưu trữ và xóa ảnh | Ảnh mã hóa khi lưu, tự xóa sau thời hạn ở 2.6, có nhật ký truy cập | P1 | 2.6 | Dev |
| 2.8 | Kiểm duyệt nội dung | Kiểm tra ảnh vi phạm chính sách với quy trình xem xét trường hợp không chắc chắn. Thu xác nhận quyền sử dụng ảnh và tiếp nhận yêu cầu gỡ ảnh | P1 | 2.1, 2.6 | Dev + Luật sư |
| 2.9 | Ghi chú ảnh do AI tạo | Ảnh kết quả có nhãn hoặc watermark "ảnh minh họa do AI tạo" | P2 | 2.1 | Dev + MORI |
| 2.10 | Giám sát và phản hồi | Theo dõi lỗi, thời gian chạy, tỉ lệ từ chối; khách đánh giá được ảnh kết quả | P2 | 2.1 | Dev |
| 2.11 | Thử nghiệm với khách thật | Chạy thử với nhóm nhỏ sau khi duyệt điều khoản và kiểm chứng xóa ảnh, thu phản hồi và tỉ lệ dùng | P2 | 2.1–2.10, 2.12 | MORI |
| 2.12 | Rà soát pháp lý lần 2 | Điều khoản sử dụng, chính sách quyền riêng tư, nhãn AI được duyệt trước khi ra mắt | P0 | 2.6–2.9 | Luật sư |

## Giai đoạn 3. Nâng cao (tương lai)

| # | Hạng mục | Mô tả | Ưu tiên | Phụ thuộc |
| --- | --- | --- | --- | --- |
| 3.1 | Fine-tune trên dữ liệu MORI | Tự viết vòng huấn luyện (FASHN chưa phát hành); dữ liệu có quyền sử dụng, tách khỏi bộ đánh giá; chỉ nhận khi hơn baseline cả chỉ số lẫn chấm người | P3 | 1.5, 1.6 |
| 3.2 | Bộ tách người thương mại riêng | Huấn luyện bộ tách 18 nhãn trên ảnh MORI, để hỗ trợ cả ảnh áo đang mặc | P3 | 1.8 |
| 3.3 | Tăng độ phân giải | Mô hình xử lý nội bộ ở khung 576×864 rồi `unpad()` về tỉ lệ ảnh người gốc (cạnh dài tối đa 864 px); thử phóng to ảnh bằng mô hình có giấy phép thương mại | P3 | 1.5 |
| 3.4 | Thử nhiều món cùng lúc | Áo + quần trong một lần, phụ kiện | P3 | 2.1 |
| 3.5 | Gợi ý size | Ước lượng số đo từ ảnh để gợi ý size; độ chính xác từ một ảnh còn thấp, cần nghiên cứu riêng | P3 | 1.3 |
| 3.6 | Theo dõi FASHN | Khi FASHN ra bài báo, mã huấn luyện hoặc bản mới: đọc lại giấy phép, đo lại baseline | P3 | — |
| 3.7 | Giảm chi phí suy luận | Giảm số bước, lượng tử hóa, cache ảnh áo đã xử lý | P3 | 2.2 |
| 3.8 | Chọn người trong ảnh nhiều người | Cho khách chọn người cần thử thay vì từ chối ảnh | P3 | 2.3 |

## Đường găng

```
1.12 Pháp lý ─┐
1.1 Ảnh MORI ─┼─► 1.3 Ngưỡng ─────────────────────────────┐
1.2 GPU ──────┼─► 1.5 Baseline ─► 1.6 Chấm người ─► 1.8 Chọn hướng ─► 2.1 API ─► 2.3 Giao diện ─┐
1.4 Gói đo ───┘                                    ▲
1.7 Bỏ bộ tách người ──────────────────────────────┘
2.6 Dữ liệu cá nhân ─► 2.7 Lưu trữ ─► 2.12 Pháp lý lần 2 ────────────────────────────────────────┴─► 2.11 Thử nghiệm ─► Ra mắt
```

Ba việc cần ưu tiên là **1.12 rà soát pháp lý và mẫu đồng ý**, **1.1 lập bộ ảnh MORI có quyền sử dụng**, **1.2 đo GPU sau khi duyệt chi phí**. Khi có bộ ảnh và kết quả GPU, dùng [quy trình đánh giá](danh-gia.md) để hiệu chỉnh bộ kiểm tra ảnh người và chọn cấu hình MVP trước khi mở API.

## Phương án cho các hạng mục đang mở

| Hạng mục | Cách làm | Cách xác nhận |
| --- | --- | --- |
| Ngưỡng ảnh người, ảnh mờ và che khuất | Gắn nhãn ảnh đạt và các lỗi ánh sáng, mất nét, cắt khung, che vai hoặc hông. Dùng điểm chất lượng và độ tin cậy khớp để đề xuất cảnh báo. Thử cùng tiền xử lý ảnh và quy tắc chọn người ở cả bước kiểm tra và suy luận | Báo tỷ lệ từ chối nhầm, cho qua nhầm và chọn sai người trên bộ kiểm tra cố định, gồm cả ảnh có người nhỏ ở nền |
| Kiểm tra ảnh áo theo nội dung | Duyệt catalogue ban đầu theo quy tắc một món, nền đơn giản, thấy đủ viền. Gắn nhãn ảnh sai loại, nhiều món và nền rối rồi mới chọn phương pháp tự động | Báo tỷ lệ lỗi theo SKU và loại ảnh, kiểm tra thủ công nhóm dự đoán thiếu chắc chắn |
| Batch dài và benchmark GPU | Lưu kết quả theo từng cặp và kiểm tra sự trùng khớp cấu hình trước khi tiếp tục batch bị gián đoạn. Đo trên GPU với batch 1, ghi VRAM đỉnh, p50/p95, tỷ lệ lỗi và chi phí trên mỗi ảnh thành công | Dừng một lượt thử, chạy tiếp và đối chiếu đủ ID. So cấu hình trên cùng cặp ảnh và seed |
| API, hàng đợi và quyền riêng tư | Chốt cấu hình đạt chất lượng rồi tách worker GPU khỏi API. Định nghĩa hạn xử lý, thời gian giữ ảnh, luồng đồng ý và xóa ảnh trước khi thử với khách | Thử job hết hạn, yêu cầu lặp lại, xóa ảnh nguồn lẫn kết quả và rà soát nhật ký truy cập |

## Rủi ro

| Rủi ro | Ảnh hưởng | Cách giảm |
| --- | --- | --- |
| Bộ tách người phi thương mại nằm trong đường chạy | Không được dùng thương mại | 1.7, 1.8, 3.2 |
| Chỉ chạy được trên GPU | Chi phí vận hành | 1.2, 2.2, 3.7 |
| Ảnh ra 576×864 | Có thể không đủ nét cho trang sản phẩm | 3.3 |
| Ảnh khách chứa khuôn mặt | Nghĩa vụ bảo vệ dữ liệu cá nhân | 2.6, 2.7, 2.12 |
| Chưa có ảnh MORI | Mọi ngưỡng và chỉ số chưa đáng tin | 1.1 |
| FASHN chưa có mã huấn luyện | Fine-tune tốn công tự viết | 3.1, 3.6 |
| Dress Code, VITON-HD cấm thương mại | Không dùng để huấn luyện mô hình sản phẩm | Chỉ dùng dữ liệu MORI |
