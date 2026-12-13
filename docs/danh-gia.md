# Quy trình đánh giá baseline và fine-tune

FASHN không công bố chỉ số, nên MORI tự đo. Không có script chuẩn chính thức. Phần dưới đây theo quy ước chung của các bài báo, ví dụ LaDI-VTON (https://arxiv.org/pdf/2305.13501).

## Bộ ảnh kiểm tra MORI (`data/eval/`)
- Ảnh của MORI, có giấy đồng ý của người mẫu. Không trộn Dress Code hay VITON-HD vào bộ dùng cho quyết định sản phẩm.
- Chia theo `category` (`tops`, `bottoms`, `one-pieces`) và theo `garment_photo_type` (`model`, `flat-lay`).
- Ghi trong `data/eval/pairs.csv`, cùng định dạng với `data/pairs.example.csv`, thêm cột `target` cho phần paired.
- Cố định bộ này. Mọi lần so sánh dùng đúng bộ này.

## Hai chế độ
| Chế độ | Cách lập cặp | Chỉ số |
| --- | --- | --- |
| Paired | Người mặc lại đúng chiếc áo đang mặc trong ảnh `target` (ảnh áo chụp riêng) | SSIM, LPIPS, cộng FID/KID |
| Unpaired | Người mặc áo khác, không có ảnh thật | FID, KID |

Đưa mọi ảnh (ảnh sinh và ảnh thật) về cùng 576×864 trước khi đo. Ghi rõ cách resize và cắt ảnh trong báo cáo.
SSIM dùng `float64` để giảm sai số trên vùng màu phẳng. LPIPS dùng `float32`.

## Đánh giá bằng người
FID/KID không phải lúc nào cũng khớp với mắt người (https://arxiv.org/pdf/2603.13057). Thêm:
- So sánh A/B: người chấm chọn ảnh tốt hơn giữa hai phiên bản, không biết ảnh nào của phiên bản nào.
- Checklist lỗi cho từng ảnh: mặt hoặc tay biến dạng, áo cũ còn sót, sai hoa văn hoặc logo, sai độ dài áo, nền bị đổi.

## Baseline
Chạy FASHN VTON 1.5 với mốc mặc định `num_timesteps=30`, `guidance_scale=1.5`, `seed=42`, `segmentation_free=True`. Chạy hai biến thể độc lập để đo độ nhạy: bật masking ở 30 bước, rồi tăng lên 50 bước ở chế độ tắt masking. Giữ seed, thiết bị và bộ ảnh cố định. Ghi lại:
- Các chỉ số trên, chia theo category.
- Thời gian mỗi ảnh và phần cứng dùng.
- Phiên bản commit của `fashn-vton-1.5` và mã băm của trọng số.

Để so sánh MVP `flat-lay` với cấu hình có parser, lập một CSV gốc chỉ chứa ảnh áo `flat-lay`. Chạy cả hai cấu hình trên CSV gốc để báo độ bao phủ riêng. Sau đó cố định CSV cho phép so chất lượng, gồm những cặp có người đạt điều kiện nghiêm ngặt. Dùng `check_person.py --require-single-person --pairs <CSV-gốc> --weights-dir <trọng-số> --json <báo-cáo>` để xác định các ID có `ok: true`. Đặt CSV đã lọc cùng thư mục với CSV gốc để giữ đúng đường dẫn tương đối.

Trên CSV đã lọc, chạy 30 bước với `--parser-free` trong môi trường riêng và 30 bước với `--no-segmentation-free` trong môi trường nghiên cứu. Hai lượt này thay đổi việc che ảnh **người**. Nếu cần kiểm tra bản vá tương đương pipeline gốc, đối chiếu thêm FASHN gốc cùng commit, cùng cấu hình tắt masking và cùng seed. Mỗi lượt chạy dùng một thư mục đầu ra mới. Chỉ so điểm trên các lượt suy luận thoát thành công để tránh trộn ảnh từ một lượt bị gián đoạn.

Với mỗi cấu hình, dùng `coverage` và `coverage_by_group` trong `metrics.json` để theo dõi số cặp dự kiến và có ảnh sinh. Đối chiếu `skipped` trong `run.json` để biết số cặp bị bước kiểm tra ảnh người từ chối. Ghi p50/p95, mẫu GPU, VRAM đỉnh và chi phí thực tế trên mỗi ảnh thành công. Tính độ trễ suy luận và thời gian nạp mô hình riêng. Chấm A/B mù ít nhất 50 cặp đã định trước và ghi cả tỷ lệ hòa. Chốt trước mức bao phủ tối thiểu và lỗi nghiêm trọng khiến cấu hình bị loại.

### Chạy phép đo dùng cho so sánh

Đặt ảnh thật trong các thư mục `data/eval/real/tops`, `data/eval/real/bottoms` và `data/eval/real/one-pieces` ứng với các danh mục đã sinh ảnh. Giữ cố định CSV, ảnh nguồn và bộ ảnh tham chiếu giữa hai lượt chạy. Dùng một CSV chỉ chứa `flat-lay` nếu đó là cấu hình đang đánh giá.

```powershell
& $python scripts/eval_metrics.py --run-dir outputs/flat-lay-free --compare-run-dir outputs/flat-lay-masked --pairs data/eval/flat-lay.csv --real-dir data/eval/real --real-by-category
```

`--compare-run-dir` xác nhận hai thư mục có cùng tập ID đã sinh ảnh và ảnh kết quả tương ứng. Với nhật ký có thông tin danh mục và loại ảnh áo, script đối chiếu các giá trị này với CSV. Lệnh ghi điểm cho `--run-dir`. Đảo hai thư mục và giữ nguyên các tham số khác để lấy điểm phía còn lại. Nếu tập kết quả lệch, kiểm tra nhật ký để phân biệt lỗi suy luận và ảnh bị từ chối. Lượt có 0 ảnh vẫn báo độ bao phủ khi đo riêng. Lưu bản CSV cố định và mã băm ảnh nếu cần chứng minh nội dung đầu vào giống nhau giữa các lượt.

Trong chế độ `--real-by-category`, thiếu thư mục ảnh thật cho một danh mục đã sinh ảnh sẽ dừng phép đo. Lệnh cũ chỉ dùng `--real-dir` vẫn đọc một tập ảnh chung và cảnh báo khi có nhiều category. Bản báo cáo ghi kiểu bố trí và số ảnh tham chiếu từng nhóm. Hai ảnh sinh và hai ảnh thật là ngưỡng để chạy phép tính. Khi tập nhỏ, ưu tiên SSIM/LPIPS và đánh giá bằng người, đồng thời báo số mẫu. [Ảnh hưởng của số mẫu đến FID](https://arxiv.org/abs/1911.07023)

## Fine-tune
FASHN chưa phát hành mã huấn luyện. Trước khi fine-tune cần:
1. Viết vòng lặp huấn luyện dựa trên `tryon_mmdit.py` và `utils/sampling.py` của repo FASHN.
2. Dùng dữ liệu MORI có quyền sử dụng. Tách hẳn khỏi bộ đánh giá: cùng một người mẫu hoặc cùng một áo không được nằm ở cả hai bên.
3. So sánh với baseline trên cùng bộ đánh giá, cùng seed, cùng phần cứng.

Chỉ chấp nhận bản fine-tune khi nó tốt hơn baseline ở cả chỉ số và đánh giá bằng người, và không làm hỏng một category nào.
