#!/usr/bin/env python3
"""Tiền tính toán (precompute) DWPose offline cho tập train/val.

Chạy đúng chuỗi tiền xử lý của upstream TryOnPipeline:
    load_rgb_image (EXIF + alpha) -> pre_resize (cạnh dài tối đa 864 px) -> DWPose -> draw_pose(..., grayscale=True)

Lưu bản đồ pose uint8 2D (PNG chế độ 'L') và chỉ mục pose_index.json ra đĩa
để vòng lặp huấn luyện PyTorch tuyệt đối không phải chạy ONNX Runtime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import PRE_RESIZE_MAX_DIM, atomic_write_json, load_rgb_image, pre_resize_pil


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_images_needing_pose(manifest_paths: list[Path]) -> list[Path]:
    """Thu thập danh sách duy nhất các ảnh cần chạy DWPose (ca_image và garment_image dạng 'model')."""
    unique: dict[Path, None] = {}
    for manifest in manifest_paths:
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            headers = set(reader.fieldnames or [])
            if "ca_image" not in headers and "person" not in headers:
                raise ValueError(f"{manifest}: cần cột 'ca_image' (hoặc 'person')")
            for row in reader:
                if None in row:
                    raise ValueError(f"{manifest} dòng {reader.line_num}: thừa cột")
                person_col = "ca_image" if "ca_image" in headers else "person"
                person_raw = (row.get(person_col) or "").strip()
                if person_raw:
                    p = (manifest.parent / person_raw).resolve()
                    if not p.is_file():
                        raise FileNotFoundError(f"{manifest} dòng {reader.line_num}: không thấy {p}")
                    unique[p] = None
                photo_type = (row.get("garment_photo_type") or "flat-lay").strip()
                garment_col = "garment_image" if "garment_image" in headers else "garment"
                if photo_type == "model" and garment_col in headers:
                    garment_raw = (row.get(garment_col) or "").strip()
                    if garment_raw:
                        g = (manifest.parent / garment_raw).resolve()
                        if not g.is_file():
                            raise FileNotFoundError(f"{manifest} dòng {reader.line_num}: không thấy {g}")
                        unique[g] = None
    return list(unique.keys())


def build_pose_extractor(weights_dir: str, device: str | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """Khởi tạo hàm bgr_np -> pose_gray_uint8_2d dùng đúng DWPoseDetector và draw_pose của upstream."""
    import torch
    from fashn_vton.dwpose import DWposeDetector, draw_pose

    if device is None:
        dwpose_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        dwpose_device = "cuda:0"
    else:
        dwpose_device = device

    dwpose_dir = Path(weights_dir) / "dwpose"
    detector = DWposeDetector(checkpoints_dir=str(dwpose_dir), device=dwpose_device)

    def extract(rgb_np: np.ndarray) -> np.ndarray:
        pose = detector(rgb_np[..., ::-1])
        gray = draw_pose(pose, rgb_np.shape[0], rgb_np.shape[1], grayscale=True)
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise RuntimeError(f"draw_pose(grayscale=True) phải trả uint8 2D, nhận {gray.shape} {gray.dtype}")
        return gray

    return extract


def precompute_poses(
    image_paths: list[Path],
    cache_dir: Path,
    pose_extractor: Callable[[np.ndarray], np.ndarray],
    *,
    overwrite: bool = False,
) -> dict:
    """Chạy DWPose đúng 1 lần cho mỗi ảnh duy nhất và ghi pose PNG (uint8 2D) + pose_index.json."""
    cache_dir = Path(cache_dir).resolve()
    poses_dir = cache_dir / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "pose_index.json"

    if index_path.is_file() and not overwrite:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        entries = index.setdefault("entries", {})
    else:
        index = {"version": 1, "pre_resize_max_dim": PRE_RESIZE_MAX_DIM, "entries": {}}
        entries = index["entries"]

    computed = 0
    reused = 0
    for path in image_paths:
        resolved = path.resolve()
        key = str(resolved)
        sha = file_sha256(resolved)
        pose_rel = f"poses/{sha[:24]}.png"
        pose_abs = cache_dir / pose_rel

        existing = entries.get(key)
        if (
            not overwrite
            and existing
            and existing.get("sha256") == sha
            and pose_abs.is_file()
            and pose_abs.stat().st_size > 0
        ):
            reused += 1
            continue

        rgb_pil = load_rgb_image(resolved)
        orig_w, orig_h = rgb_pil.size
        resized_pil = pre_resize_pil(rgb_pil, max_dim=PRE_RESIZE_MAX_DIM)
        res_w, res_h = resized_pil.size

        if not overwrite and pose_abs.is_file() and pose_abs.stat().st_size > 0:
            reused += 1
        else:
            pose_gray = pose_extractor(np.array(resized_pil))
            if pose_gray.shape != (res_h, res_w):
                raise RuntimeError(f"Kích thước pose {pose_gray.shape} không khớp ảnh {(res_h, res_w)}")
            Image.fromarray(pose_gray, mode="L").save(pose_abs)
            computed += 1

        entries[key] = {
            "pose_file": pose_rel,
            "sha256": sha,
            "orig_size": [orig_w, orig_h],
            "resized_size": [res_w, res_h],
        }
        atomic_write_json(index_path, index)

    atomic_write_json(index_path, index)
    return {"total": len(image_paths), "computed": computed, "reused": reused, "index_path": str(index_path)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--manifest",
        required=True,
        nargs="+",
        type=Path,
        help="Một hoặc nhiều file CSV triplet (train.csv val.csv)",
    )
    parser.add_argument("--weights-dir", required=True, type=str, help="Thư mục trọng số chứa dwpose/")
    parser.add_argument("--cache-dir", required=True, type=Path, help="Thư mục lưu poses/ và pose_index.json")
    parser.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định tự chọn)")
    parser.add_argument("--overwrite", action="store_true", help="tính lại toàn bộ pose kể cả đã có cache")
    args = parser.parse_args(argv)

    try:
        image_paths = collect_images_needing_pose(args.manifest)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    t0 = time.perf_counter()
    extractor = build_pose_extractor(args.weights_dir, device=args.device)
    stats = precompute_poses(image_paths, args.cache_dir, extractor, overwrite=args.overwrite)
    elapsed = time.perf_counter() - t0
    print(
        f"Pose cache xong trong {elapsed:.1f}s: tổng={stats['total']}, "
        f"tính mới={stats['computed']}, dùng lại={stats['reused']} -> {stats['index_path']}"
    )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
