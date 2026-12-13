#!/usr/bin/env python3
"""Kiểm tra ảnh người trước khi thử áo.

Dùng lại YOLOX (tìm người) và DWPose (khớp cơ thể) đi kèm FASHN VTON 1.5,
cả hai Apache-2.0. Không nạp torch, không nạp FashnHumanParser (giấy phép
NVIDIA phi thương mại), nên chạy vài giây trên CPU.

Ví dụ:
    python scripts/check_person.py --weights-dir %USERPROFILE%/mori-weights --pairs data/pairs.example.csv
    python scripts/check_person.py --weights-dir %USERPROFILE%/mori-weights --image anh.jpg --category tops

Mã thoát 1 nếu có ảnh bị từ chối.
"""

import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

if __package__:
    from .pair_manifest import record_pair_id
else:
    from pair_manifest import record_pair_id

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import MODEL_HEIGHT, MODEL_WIDTH, load_rgb_image, pre_resize_pil

# Kích thước ảnh FASHN đưa vào mô hình (rộng × cao).
MODEL_W, MODEL_H = MODEL_WIDTH, MODEL_HEIGHT

# 17 khớp thân đầu tiên của COCO-WholeBody (DWPose trả 133 khớp, thứ tự này ở đầu).
KP = {
    "mũi": 0, "mắt trái": 1, "mắt phải": 2, "tai trái": 3, "tai phải": 4,
    "vai trái": 5, "vai phải": 6, "khuỷu trái": 7, "khuỷu phải": 8,
    "cổ tay trái": 9, "cổ tay phải": 10, "hông trái": 11, "hông phải": 12,
    "gối trái": 13, "gối phải": 14, "cổ chân trái": 15, "cổ chân phải": 16,
}
SHOULDERS = ("vai trái", "vai phải")
HIPS = ("hông trái", "hông phải")
KNEES = ("gối trái", "gối phải")
ELBOWS = ("khuỷu trái", "khuỷu phải")
ANKLES = ("cổ chân trái", "cổ chân phải")
FACE = ("mũi", "mắt trái", "mắt phải")

# Khớp bắt buộc (thiếu là từ chối) và khớp nên có (thiếu là cảnh báo) theo category.
REQUIRED = {
    "tops": SHOULDERS + HIPS,
    "bottoms": HIPS + KNEES,
    "one-pieces": SHOULDERS + HIPS + KNEES,
}
RECOMMENDED = {
    "tops": ELBOWS,
    "bottoms": ANKLES,
    "one-pieces": ANKLES,
}


@dataclass
class Limits:
    keypoint_score: float = 0.3       # cùng ngưỡng hiển thị khớp của FASHN
    min_person_height: float = 0.45   # chiều cao người / 864 sau khi FASHN co về 576×864: dưới mức này là từ chối
    warn_person_height: float = 0.65  # dưới mức này là cảnh báo
    other_person_area: float = 0.25   # người thứ hai lớn hơn 25% người chính: từ chối vì FASHN có thể chọn nhầm
    min_short_side: int = 512         # cạnh ngắn của ảnh gốc nhỏ hơn: cảnh báo
    edge_margin: float = 0.01         # khung người cách mép ảnh dưới 1%: coi là chạm mép
    require_single_person: bool = False


@dataclass
class Person:
    box: tuple          # (x0, y0, x1, y1) theo pixel ảnh gốc
    keypoints: np.ndarray  # (K, 2) pixel ảnh gốc, K >= 17
    scores: np.ndarray     # (K,)

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


@dataclass
class CheckResult:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def evaluate(width: int, height: int, people: list, category: str, limits: Limits = Limits()) -> CheckResult:
    """Áp luật kiểm tra lên kết quả phát hiện. Không cần mô hình, dễ kiểm thử."""
    if category not in REQUIRED:
        raise ValueError(f"category không hợp lệ: {category!r}")
    errors, warnings = [], []
    metrics = {"image_size": [width, height], "people": len(people)}

    if min(width, height) < limits.min_short_side:
        warnings.append(f"Ảnh nhỏ ({width}×{height}); nên dùng ảnh có cạnh ngắn từ {limits.min_short_side} px.")
    if width > height:
        warnings.append("Ảnh nằm ngang: FASHN sẽ thêm viền trên dưới, người bị thu nhỏ trong khung 576×864.")

    if not people:
        errors.append("Không tìm thấy người trong ảnh.")
        return CheckResult(False, errors, warnings, metrics)

    people = sorted(people, key=lambda p: p.area, reverse=True)
    main = people[0]
    if len(people) > 1:
        ratio = people[1].area / main.area if main.area else 1.0
        metrics["second_person_area_ratio"] = round(ratio, 3)
        if limits.require_single_person:
            errors.append(f"Phát hiện {len(people)} người. Hãy cắt ảnh chỉ còn một người.")
        elif ratio >= limits.other_person_area:
            errors.append(
                f"Có {len(people)} người, người thứ hai lớn bằng {ratio:.0%} người chính. "
                "FASHN tự chọn một người nên có thể mặc áo nhầm người; hãy cắt ảnh chỉ còn một người."
            )
        else:
            warnings.append(f"Có {len(people)} người. Bộ kiểm tra dùng người lớn nhất, FASHN có thể chọn khác.")

    x0, y0, x1, y1 = main.box
    metrics["person_box"] = [round(float(v), 1) for v in main.box]

    # Tỉ lệ chiều cao người trong khung 576×864 sau khi FASHN co ảnh giữ tỉ lệ rồi thêm viền.
    scale = min(MODEL_W / width, MODEL_H / height)
    person_height = (y1 - y0) * scale / MODEL_H
    metrics["person_height_in_model_frame"] = round(person_height, 3)
    if person_height < limits.min_person_height:
        errors.append(
            f"Người chỉ cao {person_height:.0%} khung 576×864 (tối thiểu {limits.min_person_height:.0%}); "
            "hãy cắt sát người hoặc chụp gần hơn."
        )
    elif person_height < limits.warn_person_height:
        warnings.append(f"Người chỉ cao {person_height:.0%} khung 576×864; chất lượng có thể giảm.")

    # DWPose vẫn đoán khớp nằm ngoài ảnh (ví dụ mặt ở y < 0 khi ảnh cắt mất đầu) với điểm ~0,3,
    # nên một khớp chỉ được tính là thấy khi đủ điểm VÀ nằm trong ảnh.
    def is_visible(i: int) -> bool:
        x, y = main.keypoints[i]
        return bool(main.scores[i] >= limits.keypoint_score and 0 <= x < width and 0 <= y < height)

    visible = {name: is_visible(i) for name, i in KP.items()}
    metrics["visible_keypoints"] = sorted(name for name, ok in visible.items() if ok)

    missing = [name for name in REQUIRED[category] if not visible[name]]
    if missing:
        errors.append(f"Không thấy rõ {', '.join(missing)}, cần cho category {category}.")
    soft_missing = [name for name in RECOMMENDED[category] if not visible[name]]
    if soft_missing:
        warnings.append(f"Không thấy rõ {', '.join(soft_missing)}; áo hoặc quần có thể sai độ dài.")

    face_visible = any(visible[name] for name in FACE)
    margin_y = limits.edge_margin * height
    if not face_visible:
        if y0 <= margin_y:
            warnings.append("Không thấy mặt và người chạm mép trên: ảnh có thể bị cắt mất đầu.")
        else:
            warnings.append("Không thấy mặt: có thể chụp từ sau lưng hoặc mặt bị che.")

    # Người nhìn thẳng vào máy ảnh thì vai trái nằm bên phải ảnh.
    if visible["vai trái"] and visible["vai phải"]:
        lx = main.keypoints[KP["vai trái"]][0]
        rx = main.keypoints[KP["vai phải"]][0]
        metrics["shoulder_width_px"] = round(float(abs(lx - rx)), 1)
        if lx < rx and not face_visible:
            warnings.append("Thứ tự vai bị đảo và không thấy mặt: nhiều khả năng ảnh chụp từ sau lưng.")
        elif abs(lx - rx) < 0.15 * (x1 - x0):
            warnings.append("Hai vai gần trùng nhau: người đứng nghiêng, áo có thể bị méo.")

    if category in ("bottoms", "one-pieces") and y1 >= height - margin_y and not any(visible[n] for n in ANKLES):
        warnings.append("Người chạm mép dưới và không thấy cổ chân: ảnh có thể bị cắt mất chân.")

    return CheckResult(not errors, errors, warnings, metrics)


def _load_dwpose_modules():
    """Nạp onnxdet.py và onnxpose.py của FASHN theo đường dẫn tệp.

    Không `import fashn_vton` vì gói đó nạp pipeline, torch và FashnHumanParser.
    """
    spec = importlib.util.find_spec("fashn_vton")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Chưa cài fashn-vton; chạy scripts/setup_env.ps1 hoặc dùng Python trong venv mori-vton.")
    base = Path(next(iter(spec.submodule_search_locations))) / "dwpose"
    modules = []
    for name in ("onnxdet", "onnxpose"):
        module_spec = importlib.util.spec_from_file_location(f"_mori_dwpose_{name}", base / f"{name}.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        modules.append(module)
    return modules


class PersonDetector:
    def __init__(self, weights_dir: str):
        import onnxruntime as ort

        self._det, self._pose = _load_dwpose_modules()
        dwpose = Path(weights_dir) / "dwpose"
        paths = [dwpose / "yolox_l.onnx", dwpose / "dw-ll_ucoco_384.onnx"]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Không thấy trọng số {path}")
        providers = ["CPUExecutionProvider"]
        self.session_det = ort.InferenceSession(str(paths[0]), providers=providers)
        self.session_pose = ort.InferenceSession(str(paths[1]), providers=providers)

    def __call__(self, rgb: np.ndarray) -> list:
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        boxes = self._det.inference_detector(self.session_det, bgr)
        if len(boxes) == 0:
            # Không gọi DWPose: hàm của FASHN sẽ lấy cả ảnh làm khung người.
            return []
        keypoints, scores = self._pose.inference_pose(self.session_pose, boxes, bgr)
        return [Person(tuple(map(float, box)), kps, sc) for box, kps, sc in zip(boxes, keypoints, scores)]


def _rescale_people(people: list[Person], scale_x: float, scale_y: float) -> list[Person]:
    if scale_x == 1.0 and scale_y == 1.0:
        return people
    rescaled = []
    for person in people:
        x0, y0, x1, y1 = person.box
        kps = person.keypoints.astype(np.float32, copy=True)
        kps[..., 0] *= scale_x
        kps[..., 1] *= scale_y
        rescaled.append(
            Person(
                (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y),
                kps,
                person.scores,
            )
        )
    return rescaled


def detect_people_from_path(detector: PersonDetector, path: Path) -> tuple[int, int, list[Person]]:
    """Load image identically to TryOnPipeline (EXIF + alpha + pre_resize 864px) and run detector."""
    rgb_pil = load_rgb_image(path)
    orig_width, orig_height = rgb_pil.size
    resized_pil = pre_resize_pil(rgb_pil, max_dim=max(MODEL_W, MODEL_H))
    resized_width, resized_height = resized_pil.size
    resized_rgb = np.array(resized_pil)
    people = detector(resized_rgb)
    scale_x = orig_width / resized_width
    scale_y = orig_height / resized_height
    return orig_width, orig_height, _rescale_people(people, scale_x, scale_y)


def check_image(detector: PersonDetector, path: Path, category: str, limits: Limits = Limits()) -> CheckResult:
    width, height, people = detect_people_from_path(detector, path)
    return evaluate(width, height, people, category, limits)


def check_rows(rows: list, weights_dir: str, limits: Limits = Limits()) -> dict:
    """Kiểm tra từng dòng CSV đã đọc (cần khóa id, person, category). Trả về {id: CheckResult}.

    Cache kết quả detector theo đường dẫn ảnh và kết quả evaluate theo (person_path, category).
    """
    detector = PersonDetector(weights_dir)
    detection_cache: dict[Path, tuple[int, int, list[Person]]] = {}
    result_cache: dict[tuple[Path, str], CheckResult] = {}
    results = {}
    for row in rows:
        person_path = Path(row["person"]).resolve()
        category = row["category"]
        cache_key = (person_path, category)
        if cache_key not in result_cache:
            if person_path not in detection_cache:
                detection_cache[person_path] = detect_people_from_path(detector, person_path)
            width, height, people = detection_cache[person_path]
            result_cache[cache_key] = evaluate(width, height, people, category, limits)
        results[row["id"]] = result_cache[cache_key]
    return results


def print_result(pair_id: str, result: CheckResult) -> None:
    status = "ĐẠT" if result.ok else "TỪ CHỐI"
    print(f"{pair_id}: {status} (người: {result.metrics.get('people')}, "
          f"cao {result.metrics.get('person_height_in_model_frame', '—')} khung)")
    for message in result.errors:
        print(f"  ✗ {message}")
    for message in result.warnings:
        print(f"  ! {message}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path, help="CSV có cột id, person, category")
    source.add_argument("--image", type=Path, help="một ảnh người")
    ap.add_argument("--category", choices=sorted(REQUIRED), help="bắt buộc khi dùng --image")
    ap.add_argument("--json", type=Path, help="ghi báo cáo JSON")
    ap.add_argument("--require-single-person", action="store_true", help="từ chối ảnh có nhiều người được phát hiện")
    args = ap.parse_args(argv)

    if args.image:
        if not args.category:
            ap.error("--image cần --category")
        rows = [{"id": args.image.stem, "person": args.image, "category": args.category}]
    else:
        rows, seen_ids = [], set()
        try:
            with args.pairs.open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file, strict=True)
                if missing := {"id", "person", "category"} - set(reader.fieldnames or []):
                    raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
                for row in reader:
                    pair_id = record_pair_id(row["id"], seen_ids, reader.line_num)
                    if not row["person"] or not row["person"].strip():
                        raise ValueError(f"CSV dòng {reader.line_num}: thiếu đường dẫn person")
                    if row["category"] not in REQUIRED:
                        raise ValueError(f"CSV dòng {reader.line_num}: category không hợp lệ: {row['category']!r}")
                    path = (args.pairs.parent / row["person"]).resolve()
                    rows.append({"id": pair_id, "person": path, "category": row["category"]})
            if not rows:
                raise ValueError("CSV không có cặp ảnh")
        except (OSError, ValueError, csv.Error) as exc:
            ap.error(str(exc))

    results = check_rows(rows, args.weights_dir, Limits(require_single_person=args.require_single_person))
    for pair_id, result in results.items():
        print_result(pair_id, result)
    if args.json:
        args.json.write_text(
            json.dumps({k: asdict(v) for k, v in results.items()}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    rejected = sum(not r.ok for r in results.values())
    print(f"{len(results) - rejected}/{len(results)} ảnh đạt.")
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
