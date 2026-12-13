# Thay bộ tách người cho MORI

Chưa xác minh được checkpoint nào vừa có giấy phép thương mại rõ ràng vừa thay trực tiếp đủ 18 lớp của FASHN. Bản vá MORI cho `segmentation_free=True` với ảnh `flat-lay` bỏ cả hai lần suy luận parser. Cách chạy và kiểm thử ở [README](../README.md). Với ảnh áo đang mặc, có thể dùng MediaPipe làm mốc tốc độ và thử Grounding DINO Tiny + SAM ViT-B khi cần chọn đúng món theo danh mục. Fashionpedia đáng xem xét nếu xác nhận được giấy phép của checkpoint cụ thể.

## Pipeline upstream

`TryOnPipeline.__init__()` gọi `_setup_hp_model()` để tạo `FashnHumanParser`. Trong `__call__()`, hai lần `predict()` chạy trên hai ảnh RGB sau `pre_resize`, trước khi tạo ảnh điều kiện rồi resize/pad. `segmentation_free` chỉ vô hiệu hóa che ảnh người. `flat-lay` chỉ vô hiệu hóa che ảnh áo và dùng pose giả cho ảnh áo. Hai cờ hiện đều được xét sau khi đã gọi parser. Parser gốc dùng đầu vào 384 × 576 (rộng × cao), trả bản đồ ID cùng kích thước ảnh đưa vào, và công bố kế thừa giấy phép NVIDIA SegFormer có giới hạn phi thương mại ở mục 3.3. [Pipeline](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/pipeline.py) · [Parser](https://github.com/fashn-AI/fashn-human-parser) · [Giấy phép NVIDIA](https://github.com/NVlabs/SegFormer/blob/master/LICENSE#L342)

| `category` | Vùng | Nhãn được giữ trên ảnh áo `model` | Phần cơ thể bổ sung vào vùng che trên ảnh người khi bật masking |
| --- | --- | --- | --- |
| `tops` | `upper` | `top`, `dress`, `scarf` | `arms`, `torso` |
| `bottoms` | `lower` | `skirt`, `pants`, `belt` | `legs` |
| `one-pieces` | `full` | `top`, `dress`, `scarf`, `skirt`, `pants`, `belt` | `arms`, `torso`, `legs` |

`create_garment_image()` tô xám 127 ngoài vùng nhãn được chọn. `create_clothing_agnostic_image()` mở rộng mask và giữ vùng nhận dạng gồm `face`, `hair`, `jewelry`, `bag`, `glasses`, `hat`. Nó cũng bảo vệ `legs` với `upper`, `arms` với `lower`, `hands` với `upper/full` và `feet` với `lower/full` trong phần mask mở rộng. Mask đệm vẫn được hợp vào kết quả cuối và có thể đè lên vùng cần giữ. [Định nghĩa vùng và nhãn](https://raw.githubusercontent.com/fashn-AI/fashn-human-parser/main/src/fashn_human_parser/labels.py) · [Xử lý mask](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/preprocessing/agnostic.py)

## Ứng viên và giấy phép

### MediaPipe SelfieMulticlass 256 × 256

- **Mã và trọng số** đều Apache-2.0. Model card của Google ghi giấy phép ngay trong phần thông tin mô hình. [LICENSE của MediaPipe](https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/LICENSE) · [Model card của Google](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)
- **Dữ liệu huấn luyện** được mô tả là hàng nghìn mẫu với nhiều người và điều kiện khác nhau. Tên bộ dữ liệu và giấy phép dữ liệu chưa xác minh. [Model card của Google](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)
- **Nhãn và tốc độ.** Đầu vào RGB 256 × 256, float32. Sáu lớp theo thứ tự ID là `background`, `hair`, `body-skin`, `face-skin`, `clothes`, `others` (phụ kiện). Google đo trung bình **217,76 ms** cho toàn bộ tác vụ Image Segmenter trên CPU Pixel 6. Chưa có số đo Windows trên máy MORI. [Thông số và benchmark của Google](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter#task-benchmarks)
- **Phạm vi phù hợp.** Mask `clothes` có thể dùng để thử ảnh chỉ có một món quần áo cần tách. Khi người mẫu mặc cả áo và quần, lớp gộp có thể giữ nhầm cả hai. `body-skin` cũng gộp những vùng mà FASHN cần che và cần giữ riêng.

### Grounding DINO Tiny + SAM ViT-B

- **Mã và trọng số.** Cả hai công bố Apache-2.0 cho mã và checkpoint được nêu. DINO nhận cụm từ và trả hộp, SAM dùng hộp hoặc điểm để trả mask theo đối tượng. Hai bước ghép lại có thể tách một món quần áo theo tên, với độ chính xác cần kiểm chứng trên ảnh MORI. [LICENSE DINO](https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/LICENSE) · [Model card DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/raw/main/README.md) · [LICENSE SAM](https://raw.githubusercontent.com/facebookresearch/segment-anything/main/LICENSE) · [Model card SAM ViT-B](https://huggingface.co/facebook/sam-vit-base)
- **Dữ liệu DINO Tiny.** Bài báo ghi Swin-T dùng Objects365, GoldG và Cap4M ở cấu hình tương ứng. Trang Objects365 giới hạn bộ dữ liệu cho mục đích học thuật, cấp CC BY 4.0 cho chú giải và website, và nêu điều kiện riêng đối với ảnh. Chưa xác minh đầy đủ quyền sử dụng ảnh, GoldG và Cap4M. [Bài báo DINO, bảng 2](https://arxiv.org/html/2303.05499) · [Điều khoản Objects365](https://www.objects365.org/download.html)
- **Dữ liệu SAM.** SA-1B có mask không phân lớp và ảnh Meta được cấp quyền từ một nhà cung cấp. Bản dữ liệu công khai áp dụng giấy phép riêng có giới hạn cho nghiên cứu. Quyền dùng bộ dữ liệu và giấy phép checkpoint là hai phạm vi khác nhau. [Giấy phép và mô tả SA-1B](https://ai.meta.com/datasets/segment-anything/)
- **Nhãn, độ phân giải và tốc độ.** Từ vựng DINO theo prompt, SAM không tự gán nhãn ngữ nghĩa. DINO resize theo tỉ lệ, cạnh ngắn mục tiêu 800 và cạnh dài tối đa 1333. SAM resize cạnh dài về 1024 rồi pad thành 1024 × 1024. DINO có chế độ CPU. Chưa xác minh benchmark CPU cho từng checkpoint hoặc cho hai bước tách áo chạy liền nhau. [Cấu hình DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/main/preprocessor_config.json) · [Chế độ CPU](https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/README.md) · [Cấu hình SAM](https://huggingface.co/facebook/sam-vit-base/raw/main/preprocessor_config.json)

### Fashionpedia Attribute-Mask R-CNN R50-FPN 3×

- **Mã.** Repo TensorFlow TPU phát hành dưới Apache-2.0. README của checkpoint ghi mã huấn luyện và suy luận riêng sẽ được phát hành sau. Khả năng chạy checkpoint này trên Windows CPU với runtime hiện có chưa xác minh. [LICENSE TensorFlow TPU](https://raw.githubusercontent.com/tensorflow/tpu/master/LICENSE) · [Bảng checkpoint](https://raw.githubusercontent.com/tensorflow/tpu/master/models/official/detection/projects/fashionpedia/README.md)
- **Trọng số.** Trang cũ trong repo của nhóm tác giả ghi CC BY 4.0 cho mô hình đã huấn luyện. Trang tải hiện dẫn tới checkpoint TensorFlow, còn trang điều khoản hiện chỉ nêu CC BY 4.0 rõ ràng cho chú giải, ontology và website. Cần xác nhận văn bản áp dụng cho đúng checkpoint R50-FPN 3× trước khi đưa vào sản phẩm. [Tuyên bố giấy phép mô hình trên trang cũ](https://github.com/Fashionpedia/home-private/blob/master/Fashionpedia_license.html) · [Trang tải](https://fashionpedia.github.io/home/Fashionpedia_download.html) · [Điều khoản hiện tại](https://fashionpedia.github.io/home/data_license.html)
- **Dữ liệu, nhãn và tốc độ.** Fashionpedia cấp CC BY 4.0 cho chú giải và ontology. Quyền sử dụng ảnh theo từng nguồn. Mô hình tách từng món quần áo hoặc phụ kiện theo ontology, gồm 27 loại chính và 19 bộ phận trang phục, với 294 thuộc tính. Đầu vào 1024 × 1024 theo cấu hình checkpoint, 46,4 triệu tham số và 296,7 tỷ FLOP theo tác giả. Chưa xác minh benchmark CPU. [Điều khoản dữ liệu](https://fashionpedia.github.io/home/data_license.html) · [Từ vựng](https://raw.githubusercontent.com/KMnP/fashionpedia-api/master/data/demo/category_attributes_descriptions.json) · [Thông số mô hình](https://raw.githubusercontent.com/tensorflow/tpu/master/models/official/detection/projects/fashionpedia/README.md) · [Cấu hình R50-FPN](https://raw.githubusercontent.com/tensorflow/tpu/master/models/official/detection/projects/fashionpedia/configs/yaml/r50fpn_amrcnn.yaml)

Hai lựa chọn dễ nhầm về giấy phép: model card `mattmdjaga/segformer_b2_clothes` dẫn thẳng tới giấy phép NVIDIA phi thương mại dù bộ 18 nhãn ATR khá gần FASHN. Bản B0 của cùng tác giả gắn thẻ MIT và ghi fine-tune trên ATR, nhưng quyền từ checkpoint nền và giấy phép ảnh ATR chưa xác minh. Mã CLIPSeg dùng MIT và file LICENSE loại trừ trọng số một cách rõ ràng. Chưa xác minh quyền thương mại của trọng số từ tác giả. [Model card B2](https://huggingface.co/mattmdjaga/segformer_b2_clothes#license) · [Model card B0](https://huggingface.co/mattmdjaga/segformer_b0_clothes/raw/main/README.md) · [Nguồn ATR](https://github.com/lemondan/HumanParsing-Dataset) · [LICENSE CLIPSeg](https://raw.githubusercontent.com/timojl/clipseg/master/LICENSE)

## Ánh xạ đủ 18 nhãn

Dấu `—` biểu thị thiếu lớp tương ứng. Mỗi cụm từ ở cột DINO + SAM chỉ là prompt thử nghiệm. Điểm phát hiện hoặc mask trùng nhau cần được xử lý trước khi xuất ID. ID FASHN lấy từ config công bố. [ID FASHN](https://huggingface.co/fashn-ai/fashn-human-parser/raw/main/config.json) · [Lớp MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter#multi-class-selfie-segmentation-model) · [Ontology Fashionpedia](https://raw.githubusercontent.com/KMnP/fashionpedia-api/master/data/demo/category_attributes_descriptions.json)

| ID FASHN | Nhãn | MediaPipe | DINO + SAM, prompt dự kiến | Fashionpedia, ánh xạ dự kiến |
| --- | --- | --- | --- | --- |
| 0 | `background` | 0 `background` | Ngoài mask người nếu có. Pixel chưa gán nhãn cần theo dõi riêng | Ngoài mask trang phục có thể vẫn là da hoặc tóc |
| 1 | `face` | 3 `face-skin`, gần đúng | `face` | — |
| 2 | `hair` | 1 `hair` | `hair` | — |
| 3 | `top` | 4 `clothes`, gộp | `shirt`, `blouse`, `jacket` | `shirt, blouse`, `top, t-shirt, sweatshirt`, `sweater`, `cardigan`, `jacket`, `vest` |
| 4 | `dress` | 4 `clothes`, gộp | `dress`, `jumpsuit` | `dress`, `jumpsuit` |
| 5 | `skirt` | 4 `clothes`, gộp | `skirt` | `skirt` |
| 6 | `pants` | 4 `clothes`, gộp | `pants`, `shorts` | `pants`, `shorts` |
| 7 | `belt` | — | `belt` | `belt` |
| 8 | `bag` | — | `handbag`, `backpack` | `bag, wallet` |
| 9 | `hat` | — | `hat`, `cap` | `hat` |
| 10 | `scarf` | — | `scarf` | `scarf` |
| 11 | `glasses` | — | `eyeglasses`, `sunglasses` | `glasses` |
| 12 | `arms` | 2 `body-skin`, gộp | `bare arm` | — |
| 13 | `hands` | 2 `body-skin`, gộp | `hand` | — |
| 14 | `legs` | 2 `body-skin`, gộp | `bare leg` | — |
| 15 | `feet` | 2 `body-skin`, gộp | `foot` | Giày hoặc tất chỉ là tín hiệu phụ, thiếu chân trần |
| 16 | `torso` | 2 `body-skin`, gộp | `bare torso` | — |
| 17 | `jewelry` | — | `necklace`, `earring`, `bracelet`, `ring` | `watch` chỉ bao phủ một phần nếu quy ước MORI gộp vào trang sức |

MediaPipe có lớp 5 `others` để nhận diện phụ kiện gộp. Không có căn cứ để tách lớp này thành `belt`, `scarf` hay từng phụ kiện cần bảo vệ. Với ảnh áo chỉ có một món đã được xác nhận, `clothes` có thể tạo mask nhị phân trực tiếp. Chỉ gán ID khi biết đúng món, ví dụ `skirt` hoặc `pants` từ nhãn sản phẩm. `category=bottoms` một mình chưa phân biệt được hai lớp đó. Fashionpedia còn những lớp như `coat` hoặc `cape` cần quy ước riêng theo loại sản phẩm và dữ liệu MORI.

## Kế hoạch thay trong pipeline

1. **Tách phụ thuộc parser cũ.** Trong bản fork tương lai, đổi import ở `pipeline.py` và `_setup_hp_model()` để nhận backend mới hoặc mask đã duyệt từ bên gọi. Có thể cấp backend qua `__init__` và khởi tạo khi gặp nhánh cần mask. `preprocessing/agnostic.py` cũng import bảng ID, nhóm vùng và danh sách bảo vệ từ `fashn_human_parser`. Chuyển hợp đồng dữ liệu sang phần tiền xử lý của fork, cập nhật `pyproject.toml` để gỡ gói cũ và rà soát mọi import hay đường tải ngầm của parser. Chỉ kiểm tra đường dẫn trọng số cục bộ khi nhánh tương ứng yêu cầu backend. [Pipeline](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/pipeline.py) · [Import trong tiền xử lý](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/preprocessing/agnostic.py) · [Khai báo phụ thuộc](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/pyproject.toml)
2. **Đã đưa điều kiện lên trước `predict()` trong bản vá MORI.** Chỉ cần phân tích ảnh người khi `segmentation_free=False` và ảnh áo khi `garment_photo_type='model'`. Kiểm thử bao phủ cả bốn tổ hợp cờ và ảnh cần parse. Commit FASHN được ghim trong trình cài đặt, parser là gói tùy chọn của bản vá và `-ParserFree` bỏ tải trọng số parser. [Bản vá](../patches/fashn-vton-parser-free.patch) · [Kiểm thử](../tests/test_fashn_patch.py)
3. **Tích hợp nhánh ảnh áo trước.** `create_garment_image()` có thể nhận bản đồ ID nguyên `H×W` với các lớp đã ánh xạ, hoặc dùng mask nhị phân của đúng món ngay tại `__call__()` và giữ quy ước tô xám 127. Hoàn tác resize/pad của backend về đúng hệ tọa độ ảnh RGB sau `pre_resize`. Resize mask rời rạc bằng nearest-neighbor. Nếu dùng điểm tin cậy, chiếu điểm về ảnh đích trước khi quyết định lớp. Với DINO + SAM, chọn hộp theo danh mục và người mẫu mục tiêu, tách theo hộp, kiểm tra mask rỗng hoặc bao cả người rồi mới đưa vào VTON. Khi không có mask đáng tin, trả lỗi rõ ràng hoặc yêu cầu mask đã duyệt. Tránh truyền ảnh xám toàn phần hay âm thầm lấy cả bộ đồ.
4. **Chỉ bật nhánh che ảnh người sau khi có mask bảo vệ phù hợp.** Giữ hợp đồng ID 0–17 nếu tái sử dụng `create_clothing_agnostic_image()`. Nếu backend chỉ có lớp gộp, ưu tiên `segmentation_free=True` cho đến khi có nguồn mask riêng cho tay, bàn tay, chân, bàn chân và thân mình, cùng các vùng cần bảo vệ. Với mask chồng nhau, áp dụng quy tắc nhất quán và kiểm tra trực tiếp phần mask đệm quanh mặt, tóc, bàn tay và giày. Khi mọi ứng viên thiếu chi tiết cần thiết, hướng dài hạn là huấn luyện parser nhẹ theo 18 nhãn từ ảnh MORI có quyền sử dụng, với mô hình nền có nguồn gốc và giấy phép đã xác minh.
5. **Đo trên ảnh MORI trước khi chọn backend.** Dùng bộ ảnh trong `danh-gia.md`, chia theo ba danh mục và hai loại ảnh áo. Chạy phần parser riêng trước, batch 1 trên Windows CPU. Ghi thời gian nạp và lần chạy đầu, p50/p95 sau làm nóng, RAM đỉnh, runtime và số luồng. So mask với chú giải tay bằng IoU theo món, đo tỉ lệ mask rỗng và vùng cắt lẫn tay hoặc món đồ khác. Chỉ thử toàn pipeline trên một nhóm nhỏ khi RAM cho phép, giữ seed và thông số cố định. Kiểm tra áo tay dài sang tay ngắn, váy che chân, phụ kiện đè lên áo, nhiều người, ảnh dọc/ngang và ảnh crop mất đầu. Khi đủ tài nguyên, dùng bộ paired/unpaired và chấm A/B theo quy trình repo để xem chất lượng từng danh mục. [Quy trình đánh giá MORI](danh-gia.md)

Rủi ro chính là sai món khi dùng lớp gộp hoặc hộp chồng nhau, mất viền mảnh ở độ phân giải thấp, và mất vùng bảo vệ khi thiếu nhãn cơ thể. Độ trễ hai mô hình và RAM đồng thời với FASHN chưa đo trên máy 16 GB. Lưu phiên bản, mã băm và thông báo giấy phép của từng checkpoint khi chọn backend, đồng thời giữ hồ sơ nguồn dữ liệu riêng với giấy phép phân phối trọng số.

Trước khi chọn backend thay thế cho ảnh áo đang mặc, cần xác nhận quyền với checkpoint cụ thể, làm rõ các nguồn dữ liệu chưa xác minh và đo chất lượng mask, độ trễ cùng RAM trên ảnh MORI.
