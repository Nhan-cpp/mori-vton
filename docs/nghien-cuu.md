# Nghiên cứu FASHN VTON 1.5 cho MORI

Cập nhật: 2026-12-04. Không phải tư vấn pháp lý.

## Nguồn chính thức
- Mã nguồn: https://github.com/fashn-AI/fashn-vton-1.5
- Trọng số: https://huggingface.co/fashn-ai/fashn-vton-1.5
- Trang nghiên cứu: https://fashn.ai/research/vton-1-5
- Thông báo phát hành (27/01/2026): https://fashn.ai/blog/fashn-vton-1-5-open-source-release
- Bài báo khoa học: chưa có ("Paper coming soon").

## Mô hình
- MMDiT, khoảng 972 triệu tham số, sinh ảnh trực tiếp trên pixel RGB (không VAE).
- Huấn luyện từ đầu: 18 triệu cặp có mặt nạ, sau đó trộn thêm 4 triệu bộ ba tổng hợp. Không nêu tên nguồn dữ liệu.
- Độ phân giải xử lý nội bộ cố định 576×864 (`ResizePad`), sau đó `TryOnPipeline` gọi `unpad()` để cắt bỏ viền đệm và trả về ảnh đúng tỉ lệ khung hình gốc của ảnh người (chỉ bằng đúng 576×864 khi ảnh người có tỉ lệ 2:3; ví dụ ảnh 3:4 sẽ ra 576×768).
- Không có chỉ số định lượng công bố (FID, KID, SSIM, LPIPS). Chỉ có so sánh định tính với v1.

## Đầu vào (theo `examples/basic_inference.py`)
| Tham số | Giá trị |
| --- | --- |
| `person_image` | ảnh RGB người. Không có yêu cầu chính thức về độ phân giải hay tư thế |
| `garment_image` | ảnh áo |
| `category` | `tops`, `bottoms`, `one-pieces` (bắt buộc) |
| `garment_photo_type` | `model` (áo đang mặc, mặc định) hoặc `flat-lay` (ảnh trải phẳng) |
| `num_timesteps` | 30 (20 nhanh, 50 chất lượng) |
| `guidance_scale` | 1.5 |
| `num_samples` | 1–4 |
| `seed` | 42 |
| `segmentation_free` | True (không che vùng áo cũ trên ảnh người) |

Phần cứng: khoảng 8 GB VRAM, khoảng 5 giây/ảnh trên H100, bf16 trên GPU Ampere trở lên.

Hạn chế FASHN tự nêu: cơ thể chưa được giữ nguyên hoàn hảo. Áo cũ có thể còn sót khi đổi từ áo dài sang ngắn, hoặc từ rộng sang ôm.

## Giấy phép
| Thành phần | Giấy phép | Thương mại |
| --- | --- | --- |
| FASHN VTON 1.5 (mã, trọng số) | Apache-2.0 | Được |
| DWPose, YOLOX | Apache-2.0 | Được |
| FASHN Human Parser (SegFormer-B4 từ `nvidia/mit-b4`) | NVIDIA Source Code License for SegFormer | **Không** |
| Dress Code | Giấy phép riêng Yoox Net-a-Porter | **Không** |
| VITON-HD | CC BY-NC 4.0 | **Không** |

### Bộ tách người – rủi ro chính
- https://github.com/fashn-AI/fashn-human-parser ghi model "inherits the NVIDIA Source Code License for SegFormer".
- Mục 3.3 của https://github.com/NVlabs/SegFormer/blob/master/LICENSE: chỉ dùng "non-commercially", tức là nghiên cứu hoặc đánh giá.
- Đã kiểm tra mã: `TryOnPipeline` luôn nạp `FashnHumanParser` và luôn gọi `hp_model.predict` cho ảnh người và ảnh áo, **kể cả khi `segmentation_free=True`**. Kết quả tách được dùng để cắt áo khỏi ảnh áo (trừ `flat-lay`) và để tạo ảnh người không áo.
- Bản vá MORI tách parser khỏi đường chạy `flat-lay` khi tắt masking. Để giữ tính năng tạo mask cho ảnh áo đang mặc, phương án dài hạn là tìm backend có quyền sử dụng phù hợp và kiểm tra chất lượng mask trên ảnh MORI. [Chi tiết bản vá](thay-human-parser.md)

Nhãn 18 lớp: background, face, hair, top, dress, skirt, pants, belt, bag, hat, scarf, glasses, arms, hands, legs, feet, torso, jewelry.

## Dữ liệu học thuật
**Dress Code** – https://github.com/aimagelab/dress-code
- Khoảng 54 nghìn áo, hơn 107 nghìn ảnh, 1024×768. Ba nhóm: áo, quần/váy, váy liền. Có OpenPose, DensePose, bản đồ nhãn.
- Giấy phép: https://github.com/aimagelab/dress-code/blob/main/LICENCE. Chỉ nghiên cứu học thuật phi thương mại. Cấm dùng thương mại cả các sản phẩm tạo ra từ dữ liệu.
- Xin qua form https://forms.gle/72Bpeh48P7zQimin7, cần chữ ký tay và email tổ chức. **Không cấp cho công ty tư nhân.**

**VITON-HD** – https://github.com/shadow2496/VITON-HD
- 11.647 cặp huấn luyện, 2.032 cặp kiểm tra, 1024×768. Người mẫu nữ, chụp thẳng, áo phần trên.
- CC BY-NC 4.0, "research purposes only". Bản tải lại trên Hugging Face không thay đổi giấy phép gốc.

## Kết luận cho MORI
- Có thể dùng FASHN VTON 1.5 để nghiên cứu và đánh giá ngay.
- Trước khi ra sản phẩm: thay bộ tách người, và tự xây bộ dữ liệu đánh giá và fine-tune từ ảnh của MORI có sự đồng ý của người mẫu.
- Không dùng Dress Code hay VITON-HD để huấn luyện mô hình đưa vào sản phẩm.
