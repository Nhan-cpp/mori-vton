"""PyTorch Dataset for MORI FASHN VTON 1.5 LoRA triplet training.

Guarantees 100% train-inference preprocessing parity with upstream TryOnPipeline:
- Shared load_rgb_image (EXIF transpose + white alpha composite)
- pre_resize_pil (max_dim=864, PIL Lanczos, allow_upsampling=False)
- Offline precomputed DWPose 2D uint8 grayscale maps (no ONNX in training loop)
- Zero canvas (uint8 0) garment_pose for flat-lay garments
- Uniform ResizePad((576, 864)) (OpenCV INTER_AREA/INTER_LANCZOS4 for RGB, INTER_NEAREST_EXACT for poses)
- Normalization x / 127.5 - 1.0 -> [-1, 1] for all 5 spatial inputs
- Explicit .unsqueeze(0) on 2D pose maps -> (1, 864, 576) for clean DataLoader batching to (B, 1, 864, 576)
- Horizontal flip disabled by default (protects asymmetric DWPose grayscale limb IDs & garment logos/text)
- Identity-Copy guard blocking ca_image == target_image when segmentation_free=True
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .image_io import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    PRE_RESIZE_MAX_DIM,
    load_rgb_image,
    pre_resize_pil,
    resize_pad_np,
)

CATEGORY_TO_LABEL = {"tops": 1, "bottoms": 2, "one-pieces": 3}
PHOTO_TYPES = {"model", "flat-lay"}
REQUIRED_MANIFEST_COLUMNS = {
    "pair_id",
    "person_id",
    "garment_id",
    "ca_image",
    "garment_image",
    "target_image",
    "category",
    "garment_photo_type",
}


def normalize_uint8_to_neg1_1(tensor: torch.Tensor) -> torch.Tensor:
    """Exact parity with upstream fashn_vton.utils.tensor.normalize_uint8_to_neg1_1."""
    return tensor.to(dtype=torch.float32) / 127.5 - 1.0


def _rgb_np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) uint8 RGB array to normalized (3, H, W) float32 tensor in [-1, 1]."""
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Ảnh RGB phải có shape (H, W, 3), nhận {arr.shape}")
    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
    return normalize_uint8_to_neg1_1(t)


def _pose_np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert (H, W) uint8 2D pose map to normalized (1, H, W) float32 tensor in [-1, 1]."""
    if arr.ndim != 2:
        raise ValueError(f"Pose map phải là mảng 2D (H, W), nhận {arr.shape}")
    t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
    return normalize_uint8_to_neg1_1(t)


class TripletVTONDataset(Dataset):
    """Dataset đọc manifest triplet và pose cache offline cho huấn luyện LoRA FASHN VTON 1.5."""

    def __init__(
        self,
        manifest_path: str | Path,
        pose_cache_dir: str | Path,
        *,
        segmentation_free: bool = True,
        allow_paired_debug: bool = False,
        horizontal_flip: bool = False,
        allowed_qa_statuses: Iterable[str] | None = ("approved",),
        target_size: tuple[int, int] = (MODEL_WIDTH, MODEL_HEIGHT),
    ) -> None:
        if horizontal_flip:
            raise ValueError(
                "Cấm bật horizontal_flip trực tiếp trên dataset: bản đồ pose xám của DWPose "
                "(draw_bodypose_gray) mã hóa cường độ khác nhau cho chi trái/phải và lật ngang "
                "làm ngược chữ/logo sản phẩm MORI."
            )

        self.manifest_path = Path(manifest_path).resolve()
        self.pose_cache_dir = Path(pose_cache_dir).resolve()
        self.segmentation_free = segmentation_free
        self.allow_paired_debug = allow_paired_debug
        self.target_size = target_size
        self.pre_resize_max_dim = max(target_size)
        self.allowed_qa_statuses = set(allowed_qa_statuses) if allowed_qa_statuses is not None else None

        index_path = self.pose_cache_dir / "pose_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Không thấy pose cache index: {index_path}. "
                "Hãy chạy scripts/precompute_pose_cache.py trước khi train."
            )
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        self.pose_entries: dict[str, dict] = index_data.get("entries", {})
        self.rows = self._load_manifest()

    def _resolve_pose_path(self, image_path: Path) -> Path:
        entry = self.pose_entries.get(str(image_path.resolve()))
        if entry is None:
            raise KeyError(
                f"Không tìm thấy pose cache cho ảnh {image_path}. "
                "Hãy chạy lại scripts/precompute_pose_cache.py cho manifest này."
            )
        pose_path = self.pose_cache_dir / entry["pose_file"]
        if not pose_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp pose PNG trong cache: {pose_path}")
        return pose_path

    def _load_manifest(self) -> list[dict]:
        rows: list[dict] = []
        base_dir = self.manifest_path.parent
        with self.manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            headers = reader.fieldnames or []
            if missing := REQUIRED_MANIFEST_COLUMNS - set(headers):
                raise ValueError(f"Manifest thiếu cột: {', '.join(sorted(missing))}")
            if len(headers) != len(set(headers)):
                raise ValueError("Manifest có tên cột trùng")

            for row in reader:
                line = reader.line_num
                if None in row:
                    raise ValueError(f"Manifest dòng {line}: thừa cột")

                qa_status = (row.get("qa_status") or "approved").strip().lower()
                if self.allowed_qa_statuses is not None and qa_status not in self.allowed_qa_statuses:
                    continue

                category = (row["category"] or "").strip()
                if category not in CATEGORY_TO_LABEL:
                    raise ValueError(f"Manifest dòng {line}: category không hợp lệ: {category!r}")

                photo_type = (row["garment_photo_type"] or "").strip()
                if photo_type not in PHOTO_TYPES:
                    raise ValueError(f"Manifest dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")

                ca_path = (base_dir / row["ca_image"].strip()).resolve()
                garment_path = (base_dir / row["garment_image"].strip()).resolve()
                target_path = (base_dir / row["target_image"].strip()).resolve()

                for name, p in (("ca_image", ca_path), ("garment_image", garment_path), ("target_image", target_path)):
                    if not p.is_file():
                        raise FileNotFoundError(f"Manifest dòng {line}: không thấy {name}: {p}")

                # Chặn Identity-Copy collapse ở chế độ segmentation_free=True
                if self.segmentation_free and not self.allow_paired_debug and ca_path == target_path:
                    raise ValueError(
                        f"Identity-Copy bị chặn ở dòng {line} (pair_id={row['pair_id']!r}): "
                        f"ca_image và target_image trỏ tới cùng tệp ({ca_path}) trong chế độ "
                        "segmentation_free=True. Mô hình sẽ học sao chép đồng nhất và bỏ qua áo! "
                        "Hãy dùng dữ liệu triplet (scripts/build_pseudo_triplets.py) hoặc bật "
                        "allow_paired_debug=True chỉ để debug."
                    )

                person_pose_path = self._resolve_pose_path(ca_path)
                garment_pose_path = self._resolve_pose_path(garment_path) if photo_type == "model" else None

                rows.append(
                    {
                        "pair_id": row["pair_id"].strip(),
                        "person_id": row["person_id"].strip(),
                        "garment_id": row["garment_id"].strip(),
                        "ca_path": ca_path,
                        "garment_path": garment_path,
                        "target_path": target_path,
                        "person_pose_path": person_pose_path,
                        "garment_pose_path": garment_pose_path,
                        "category": category,
                        "category_label": CATEGORY_TO_LABEL[category],
                        "garment_photo_type": photo_type,
                    }
                )

        if not rows:
            raise ValueError(
                f"Không còn mẫu hợp lệ nào trong {self.manifest_path} "
                f"(allowed_qa_statuses={sorted(self.allowed_qa_statuses) if self.allowed_qa_statuses else None})."
            )
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def _load_pose_2d(self, pose_path: Path, expected_hw: tuple[int, int]) -> np.ndarray:
        with Image.open(pose_path) as pose_img:
            pose_arr = np.array(pose_img.convert("L"), dtype=np.uint8)
        if pose_arr.shape != expected_hw:
            pose_arr = cv2.resize(
                pose_arr,
                (expected_hw[1], expected_hw[0]),
                interpolation=cv2.INTER_NEAREST_EXACT,
            )
        return pose_arr

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]

        ca_pil = pre_resize_pil(load_rgb_image(row["ca_path"]), max_dim=self.pre_resize_max_dim)
        target_pil = pre_resize_pil(load_rgb_image(row["target_path"]), max_dim=self.pre_resize_max_dim)
        garment_pil = pre_resize_pil(load_rgb_image(row["garment_path"]), max_dim=self.pre_resize_max_dim)

        ca_np = np.array(ca_pil, dtype=np.uint8)
        target_np = np.array(target_pil, dtype=np.uint8)
        garment_np = np.array(garment_pil, dtype=np.uint8)

        person_pose_raw = self._load_pose_2d(row["person_pose_path"], ca_np.shape[:2])
        if row["garment_photo_type"] == "flat-lay":
            # Khớp tuyệt đối draw_pose(get_dummy_dw_keypoints(), H, W, grayscale=True) -> toàn 0
            garment_pose_raw = np.zeros(garment_np.shape[:2], dtype=np.uint8)
        else:
            garment_pose_raw = self._load_pose_2d(row["garment_pose_path"], garment_np.shape[:2])

        ca_padded, ca_padding = resize_pad_np(ca_np, target_size=self.target_size, fill_value=0)
        target_padded, _ = resize_pad_np(target_np, target_size=self.target_size, fill_value=0)
        garment_padded, _ = resize_pad_np(garment_np, target_size=self.target_size, fill_value=0)
        person_pose_padded, _ = resize_pad_np(
            person_pose_raw,
            target_size=self.target_size,
            fill_value=0,
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
        garment_pose_padded, _ = resize_pad_np(
            garment_pose_raw,
            target_size=self.target_size,
            fill_value=0,
            interpolation=cv2.INTER_NEAREST_EXACT,
        )

        return {
            "target_images": _rgb_np_to_tensor(target_padded),
            "ca_images": _rgb_np_to_tensor(ca_padded),
            "garment_images": _rgb_np_to_tensor(garment_padded),
            "person_poses": _pose_np_to_tensor(person_pose_padded),
            "garment_poses": _pose_np_to_tensor(garment_pose_padded),
            "garment_categories": torch.tensor(row["category_label"], dtype=torch.long),
            "padding": torch.tensor(ca_padding, dtype=torch.long),
            "pair_id": row["pair_id"],
            "category": row["category"],
            "garment_photo_type": row["garment_photo_type"],
        }
