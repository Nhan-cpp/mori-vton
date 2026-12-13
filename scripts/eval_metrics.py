#!/usr/bin/env python3
"""Đo chỉ số ảnh từ run_tryon.py (CPU hoặc CUDA) và ghi metrics.json.

Ví dụ:
    python scripts/eval_metrics.py --run-dir outputs/baseline --pairs data/eval/pairs.csv --real-dir data/eval/real --real-by-category

Quy chuẩn hình học:
- Paired SSIM/LPIPS: giữ nguyên ảnh sinh (đã unpad), kiểm tra lệch tỉ lệ khung hình
  giữa ảnh sinh và target (từ chối nếu vượt 2%), resize target về đúng kích thước ảnh sinh
  bằng bicubic (không thêm viền đệm).
- FID/KID: chuẩn hóa đồng nhất bằng ResizePad((576, 864)) bảo toàn tỉ lệ cho cả ảnh sinh và ảnh thật.
Mọi ảnh đều đi qua load_rgb_image (EXIF transpose + alpha composite nền trắng).
TorchMetrics có thể cần tải trọng số Inception và AlexNet ở lần đo đầu.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id
else:
    from pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import MODEL_HEIGHT, MODEL_WIDTH, atomic_write_json, load_rgb_image, resize_pad_pil

WIDTH, HEIGHT = MODEL_WIDTH, MODEL_HEIGHT
ASPECT_RATIO_TOLERANCE = 0.02
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
KID_SUBSETS = 100
KID_SEED = 42


def read_pairs(path: Path) -> dict:
    pairs = {}
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        headers = reader.fieldnames or []
        missing = PAIR_COLUMNS - set(headers)
        if missing:
            raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("CSV có tên cột trùng")
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"CSV dòng {line}: có nhiều giá trị hơn số cột")
            pair_id = record_pair_id(row["id"], seen_ids, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = row.get("garment_photo_type") or "model"
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            row["garment_photo_type"] = photo_type
            target = (row.get("target") or "").strip()
            row["target"] = (path.parent / target).resolve() if target else None
            pairs[pair_id] = row
    if not pairs:
        raise ValueError("CSV không có cặp ảnh")
    return pairs


def read_run_outputs(run_dir: Path, pairs: dict) -> dict[str, Path]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if not isinstance(run, dict) or not isinstance(run.get("results"), list):
        raise ValueError(f"{run_dir / 'run.json'} phải có danh sách results")

    outputs = {}
    for result in run["results"]:
        pair_id = result.get("id") if isinstance(result, dict) else None
        if not isinstance(pair_id, str) or pair_id not in pairs:
            raise ValueError(f"id trong run.json không có trong CSV: {pair_id!r}")
        if pair_id in outputs:
            raise ValueError(f"id trùng trong run.json: {pair_id!r}")

        row = pairs[pair_id]
        for key in ("category", "garment_photo_type"):
            if result.get(key, row[key]) != row[key]:
                raise ValueError(f"{key} của {pair_id!r} khác nhau giữa CSV và {run_dir / 'run.json'}")
        generated = run_dir / f"{pair_id}.png"
        if not generated.is_file():
            raise FileNotFoundError(f"Không thấy ảnh sinh: {generated}")
        outputs[pair_id] = generated
    return outputs


def group_key(row: dict) -> tuple[str, str]:
    return row["category"], "paired" if row["target"] is not None else "unpaired"


def group_results(outputs: dict[str, Path], pairs: dict) -> dict:
    groups = {}
    for pair_id, generated in sorted(outputs.items()):
        row = pairs[pair_id]
        target = row["target"]
        if target is not None and not target.is_file():
            raise FileNotFoundError(f"Không thấy ảnh target: {target}")
        groups.setdefault(group_key(row), []).append((generated, target))
    return groups


def read_real_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục ảnh thật: {directory}")
    paths = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"Không thấy ảnh thật trong {directory}")
    return paths


def load_distribution_image(path: Path) -> np.ndarray:
    """Load RGB (EXIF + alpha) and aspect-preserving ResizePad((576, 864)) for FID/KID."""
    rgb = load_rgb_image(path)
    padded, _ = resize_pad_pil(rgb, target_size=(WIDTH, HEIGHT), fill=0, resample=Image.Resampling.BICUBIC)
    return np.array(padded, dtype=np.uint8)


# Giữ tên hàm tương thích cho gọi bên ngoài/test cũ (chuẩn hóa phân bố FID/KID).
load_image = load_distribution_image


def load_paired_images(
    generated_path: Path,
    target_path: Path,
    aspect_ratio_tolerance: float = ASPECT_RATIO_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load paired (generated, target) for SSIM/LPIPS without padding.

    Giữ nguyên kích thước ảnh sinh (đã unpad), kiểm tra lệch tỉ lệ khung hình
    không vượt quá aspect_ratio_tolerance (mặc định 2%), rồi resize target về đúng
    kích thước ảnh sinh bằng bicubic.
    """
    generated = load_rgb_image(generated_path)
    target = load_rgb_image(target_path)
    gen_w, gen_h = generated.size
    tgt_w, tgt_h = target.size
    gen_ar = gen_w / gen_h
    tgt_ar = tgt_w / tgt_h
    rel_diff = abs(gen_ar - tgt_ar) / tgt_ar
    if rel_diff > aspect_ratio_tolerance:
        raise ValueError(
            f"Lệch tỉ lệ khung hình giữa ảnh sinh {generated_path.name} ({gen_w}×{gen_h}, AR={gen_ar:.4f}) "
            f"và target {target_path.name} ({tgt_w}×{tgt_h}, AR={tgt_ar:.4f}): "
            f"{rel_diff:.2%} > {aspect_ratio_tolerance:.0%}."
        )
    if target.size != generated.size:
        target = target.resize(generated.size, Image.Resampling.BICUBIC)
    return np.array(generated, dtype=np.uint8), np.array(target, dtype=np.uint8)


SMALL_DISTRIBUTION_SAMPLE_WARN = 20


def kid_subset_size(requested: int, generated_count: int, real_count: int) -> int | None:
    """Tính subset_size an toàn cho KernelInceptionDistance.

    TorchMetrics KID yêu cầu subset_size >= 2 và nhỏ hơn hẳn số mẫu thực tế
    (subset_size <= min(gen, real) - 1) để tránh lỗi hoặc phương sai suy biến bằng 0
    trên tập validation nhỏ (ví dụ n = 15 -> subset_size = 14).
    """
    min_samples = min(generated_count, real_count)
    if min_samples < 3:
        return None
    size = min(requested, min_samples - 1)
    return size if size >= 2 else None


def resolve_device(requested: str | None) -> str:
    if requested is not None:
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def measure_groups(
    groups: dict,
    real_by_category: dict[str, list[Path]],
    requested_subset_size: int,
    device: str | None = None,
) -> list[dict]:
    try:
        import torch
        from torchmetrics.functional.image import structural_similarity_index_measure
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        if any(len(samples) >= 2 and len(real_by_category[category]) >= 2
               for (category, _), samples in groups.items()):
            import torch_fidelity  # noqa: F401 – kiểm tra phụ thuộc của FID/KID
    except ImportError as exc:
        raise RuntimeError(
            f"Thiếu hoặc không nạp được gói đo chỉ số ({exc}). "
            "Xem requirements-eval.txt để biết các gói cần có."
        ) from exc

    torch_device = torch.device(resolve_device(device))

    def array_to_tensor(pixels: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous().to(torch_device)

    results = []
    lpips_model = None
    # Cache trạng thái đặc trưng real của FID/KID theo bộ ảnh thật để không chạy lặp InceptionV3
    real_fid_cache: dict[tuple[Path, ...], FrechetInceptionDistance] = {}
    real_kid_cache: dict[tuple[Path, ...], KernelInceptionDistance] = {}

    with torch.inference_mode():
        for (category, mode), samples in sorted(groups.items()):
            real_paths = real_by_category[category]
            min_dist_samples = min(len(samples), len(real_paths))
            can_compute_fid = min_dist_samples >= 2
            subset = kid_subset_size(requested_subset_size, len(samples), len(real_paths))
            fid = kid = None
            notes: list[str] = []
            result = {
                "category": category,
                "mode": mode,
                "generated_count": len(samples),
                "real_count": len(real_paths),
                "ssim": None,
                "lpips": None,
                "fid": None,
                "kid_mean": None,
                "kid_std": None,
                "kid_subset_size": subset,
                "distribution_note": None,
            }
            if not can_compute_fid:
                notes.append("FID/KID cần ít nhất 2 ảnh sinh và 2 ảnh thật.")
            else:
                real_key = tuple(real_paths)
                if real_key not in real_fid_cache:
                    fid_m = (
                        FrechetInceptionDistance(feature=2048, reset_real_features=False)
                        .to(torch_device)
                        .eval()
                        .set_dtype(torch.float64)
                    )
                    for real_path in real_paths:
                        real = array_to_tensor(load_distribution_image(real_path))
                        fid_m.update(real, real=True)
                    real_fid_cache[real_key] = fid_m
                fid = real_fid_cache[real_key]
                fid.reset()

                if subset is None:
                    notes.append("KID cần ít nhất 3 ảnh sinh và 3 ảnh thật để chọn tập con hợp lệ (subset_size >= 2).")
                else:
                    if real_key not in real_kid_cache:
                        kid_m = (
                            KernelInceptionDistance(
                                subsets=KID_SUBSETS,
                                subset_size=subset,
                                reset_real_features=False,
                            )
                            .to(torch_device)
                            .eval()
                        )
                        for real_path in real_paths:
                            real = array_to_tensor(load_distribution_image(real_path))
                            kid_m.update(real, real=True)
                        real_kid_cache[real_key] = kid_m
                    kid = real_kid_cache[real_key]
                    kid.reset()
                    kid.subset_size = subset
                    if min_dist_samples < SMALL_DISTRIBUTION_SAMPLE_WARN:
                        notes.append(
                            f"Tập mẫu nhỏ (n={min_dist_samples} < {SMALL_DISTRIBUTION_SAMPLE_WARN}): "
                            f"đã tự hạ kid_subset_size={subset}; FID/KID chỉ mang tính tham khảo."
                        )

            ssim_sum = lpips_sum = 0.0
            for generated_path, target_path in samples:
                if fid is not None or kid is not None:
                    generated_dist = array_to_tensor(load_distribution_image(generated_path))
                    if fid is not None:
                        fid.update(generated_dist, real=False)
                    if kid is not None:
                        kid.update(generated_dist, real=False)
                if target_path is not None:
                    if lpips_model is None:
                        lpips_model = (
                            LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
                            .to(torch_device)
                            .eval()
                        )
                    gen_np, tgt_np = load_paired_images(generated_path, target_path)
                    generated = array_to_tensor(gen_np)
                    target = array_to_tensor(tgt_np)
                    # SSIM trừ các giá trị gần nhau khi tính phương sai. Float32 làm sai điểm trên vùng màu phẳng.
                    ssim_sum += structural_similarity_index_measure(
                        generated.double() / 255, target.double() / 255, data_range=1.0,
                    ).item()
                    lpips_sum += lpips_model(generated.float() / 255, target.float() / 255).item()
                    lpips_model.reset()

            if mode == "paired":
                result["ssim"] = ssim_sum / len(samples)
                result["lpips"] = lpips_sum / len(samples)
            if fid is not None:
                try:
                    fid_val = float(fid.compute().item())
                    if math.isfinite(fid_val):
                        result["fid"] = fid_val
                    else:
                        notes.append(f"FID không hữu hạn ({fid_val}), ghi null.")
                except (ValueError, RuntimeError) as exc:
                    notes.append(f"Không thể tính FID ({exc}), ghi null.")
            if kid is not None:
                try:
                    fork_devices = [torch_device.index or 0] if torch_device.type == "cuda" else []
                    with torch.random.fork_rng(devices=fork_devices):
                        torch.manual_seed(KID_SEED)
                        if torch_device.type == "cuda":
                            torch.cuda.manual_seed_all(KID_SEED)
                        kid_mean, kid_std = kid.compute()
                    km = float(kid_mean.item())
                    ks = float(kid_std.item())
                    if math.isfinite(km) and math.isfinite(ks):
                        result["kid_mean"] = km
                        result["kid_std"] = ks
                    else:
                        notes.append(f"KID không hữu hạn (mean={km}, std={ks}), ghi null.")
                except (ValueError, RuntimeError) as exc:
                    notes.append(f"Không thể tính KID trên tập nhỏ (n={min_dist_samples}, subset={subset}): {exc}")
            if notes:
                result["distribution_note"] = " ".join(notes)
            results.append(result)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run-dir", required=True, type=Path, help="Thư mục chứa run.json")
    parser.add_argument("--pairs", required=True, type=Path, help="CSV cặp ảnh")
    parser.add_argument("--real-dir", required=True, type=Path, help="Thư mục ảnh thật cho FID/KID")
    parser.add_argument("--real-by-category", action="store_true", help="đọc ảnh thật từ thư mục con theo category")
    parser.add_argument("--compare-run-dir", type=Path, help="chỉ đo nếu lượt đối chiếu có cùng tập ID đã sinh ảnh")
    parser.add_argument("--kid-subset-size", type=int, default=100, help="Kích thước tập con tối đa")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None, help="thiết bị đo (mặc định tự chọn)")
    args = parser.parse_args(argv)
    if args.kid_subset_size < 2:
        parser.error("--kid-subset-size phải từ 2 trở lên")

    try:
        pairs = read_pairs(args.pairs)
        outputs = read_run_outputs(args.run_dir, pairs)
        if args.compare_run_dir is not None:
            other = read_run_outputs(args.compare_run_dir, pairs)
            if outputs.keys() != other.keys():
                left = sorted(outputs.keys() - other.keys())
                right = sorted(other.keys() - outputs.keys())
                raise ValueError(
                    "Hai lượt chạy có tập ID khác nhau. "
                    f"Chỉ có ở lượt đang đo: {', '.join(left[:5]) or '—'} ({len(left)} ID). "
                    f"Chỉ có ở lượt đối chiếu: {', '.join(right[:5]) or '—'} ({len(right)} ID)."
                )
        groups = group_results(outputs, pairs)
        categories = sorted({category for category, _ in groups})
        if not categories:
            real_by_category, real_count = {}, 0
        elif args.real_by_category:
            real_by_category = {category: read_real_images(args.real_dir / category) for category in categories}
            real_count = sum(len(paths) for paths in real_by_category.values())
        else:
            shared_paths = read_real_images(args.real_dir)
            real_by_category = dict.fromkeys(categories, shared_paths)
            real_count = len(shared_paths)
            if len(categories) > 1:
                print("FID/KID đang dùng chung ảnh thật cho nhiều category. Dùng --real-by-category để đo riêng.",
                      file=sys.stderr)

        results = measure_groups(groups, real_by_category, args.kid_subset_size, device=args.device) if groups else []
        expected_groups = Counter(group_key(row) for row in pairs.values())
        report = {
            "device": args.device or "auto",
            "resize": {
                "width": WIDTH, "height": HEIGHT, "color": "RGB",
                "resample": "bicubic", "preserve_aspect_ratio": True,
                "crop": False, "pad": True,
            },
            "paired_alignment": {
                "mode": "generated_unpadded_size",
                "target_resample": "bicubic",
                "pad": False,
                "aspect_ratio_tolerance": ASPECT_RATIO_TOLERANCE,
            },
            "real_dir": str(args.real_dir.resolve()),
            "real_count": real_count,
            "real_layout": "by-category" if args.real_by_category else "shared",
            "real_count_by_category": {category: len(paths) for category, paths in real_by_category.items()},
            "compare_run_dir": str(args.compare_run_dir.resolve()) if args.compare_run_dir else None,
            "coverage": {"expected": len(pairs), "generated": len(outputs), "missing": len(pairs) - len(outputs)},
            "coverage_by_group": [
                {"category": category, "mode": mode, "expected": count,
                 "generated": len(groups.get((category, mode), []))}
                for (category, mode), count in sorted(expected_groups.items())
            ],
            "kid": {"subsets": KID_SUBSETS, "seed": KID_SEED},
            "groups": results,
        }
        output = atomic_write_json(args.run_dir / "metrics.json", report, allow_nan=False)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Lỗi đánh giá: {exc}\n")

    print(f"{'Category':<14} {'Chế độ':<10} {'Số ảnh':>6} "
          f"{'SSIM':>12} {'LPIPS':>12} {'FID':>12} {'KID mean':>12} {'KID std':>12}")
    for result in results:
        scores = (result.get(key) for key in ("ssim", "lpips", "fid", "kid_mean", "kid_std"))
        cells = [f"{score:12.6g}" if score is not None else f"{'—':>12}" for score in scores]
        print(f"{result['category']:<14} {result['mode']:<10} {result['generated_count']:>6} "
              + " ".join(cells))
    for result in results:
        if result.get("distribution_note"):
            print(f"Ghi chú ({result['category']}/{result['mode']}): {result['distribution_note']}")
    print(f"Đã ghi {output} ({len(outputs)}/{len(pairs)} cặp có ảnh sinh).")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
