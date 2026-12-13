#!/usr/bin/env python3
"""Đóng gói mã nguồn sạch, bộ artifacts Version 3 cho Kaggle Dataset và sinh metadata CLI cho Kaggle Kernel.

Đầu ra trong dist/:
- dist/mori-vton-code.zip                                   (zip mã nguồn sạch)
- dist/kaggle-dataset/mori-vton-code.zip                    (bản sao sẵn sàng cho `kaggle datasets create/version`)
- dist/kaggle-dataset/dataset-metadata.json                 (metadata Code Dataset)
- dist/kaggle-v3-artifacts/mori-vton-v3-artifacts.zip       (khi truyền --v3-artifacts-dir: 100 triplets + splits + checkpoints)
- dist/kaggle-v3-artifacts/dataset-metadata.json            (metadata Artifacts Dataset)
- dist/kaggle-kernel/kaggle_t4_train.ipynb                  (notebook chạy 1-click trên T4 x2)
- dist/kaggle-kernel/kernel-metadata.json                   (metadata Kernel cho `kaggle kernels push`)

Ví dụ:
    python scripts/package_kaggle.py --username cleadythomas --kernel-slug mori-vton-lora-training-kaggle-t4-x2
    python scripts/package_kaggle.py --username cleadythomas --kernel-slug mori-vton-lora-training-kaggle-t4-x2 --v3-artifacts-dir outputs/kaggle-v3
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    ".ipynb_checkpoints",
    "dist",
    "outputs",
    "weights",
    ".parallel-ai-console",
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".tmp", ".log"}


def should_include_file(rel_path: Path) -> bool:
    """Kiểm tra file có thuộc danh sách mã nguồn sạch cần đóng gói hay không."""
    parts = rel_path.parts
    for part in parts[:-1]:
        if part in EXCLUDED_DIRS or part.endswith(".egg-info"):
            return False
    name = rel_path.name
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if name.startswith(".") and name not in {".gitattributes", ".gitignore"}:
        return False
    # Không đóng gói dữ liệu lớn người dùng tự đặt trong data/ (chỉ giữ data/pairs.example.csv và data/mau/)
    if len(parts) >= 2 and parts[0] == "data":
        if parts[1] not in {"pairs.example.csv", "mau"}:
            return False
    return True


def collect_clean_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if should_include_file(rel):
            files.append(rel)
    return files


def build_clean_zip(repo_root: Path, zip_path: Path) -> list[str]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    rel_files = collect_clean_files(repo_root)
    archived: list[str] = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_files:
            arcname = rel.as_posix()
            zf.write(repo_root / rel, arcname=arcname)
            archived.append(arcname)
    return archived


def collect_v3_artifact_files(v3_dir: Path) -> list[tuple[Path, str]]:
    """Thu thập dữ liệu triplets + splits và LoRA checkpoints từ thư mục output Kaggle v3.

    Giữ nguyên cấu trúc tương đối:
    - data/triplets/ca_images/*.png
    - data/triplets/triplets.csv
    - data/splits/{train.csv,val.csv,split_summary.json}
    - outputs/lora-viton-t4/{checkpoint-*/*,latest_checkpoint.txt,resolved_config.json,train_log.jsonl}
    để khi mount read-only tại `/kaggle/input/...`, mọi đường dẫn tương đối `../triplets/ca_images/...`
    và `outputs/lora-viton-t4/latest` hoạt động nguyên vẹn.
    """
    v3_dir = v3_dir.resolve()
    if not v3_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục artifacts v3: {v3_dir}")

    required = [
        v3_dir / "data" / "splits" / "train.csv",
        v3_dir / "data" / "splits" / "val.csv",
        v3_dir / "data" / "triplets" / "triplets.csv",
    ]
    for req in required:
        if not req.is_file():
            raise FileNotFoundError(f"Thiếu tệp bắt buộc trong artifacts v3: {req}")

    ca_dir = v3_dir / "data" / "triplets" / "ca_images"
    ca_images = sorted(p for p in ca_dir.glob("*.png") if p.is_file()) if ca_dir.is_dir() else []
    if not ca_images:
        raise FileNotFoundError(f"Không có ảnh ca_images/*.png trong: {ca_dir}")

    run_dir = v3_dir / "outputs" / "lora-viton-t4"
    ckpts = sorted(p for p in run_dir.glob("checkpoint-*") if p.is_dir()) if run_dir.is_dir() else []
    if not ckpts:
        raise FileNotFoundError(f"Không tìm thấy thư mục checkpoint-* trong: {run_dir}")

    entries: list[tuple[Path, str]] = []
    seen_arc: set[str] = set()

    def add_file(path: Path) -> None:
        if not path.is_file():
            return
        arc = path.relative_to(v3_dir).as_posix()
        if arc not in seen_arc:
            seen_arc.add(arc)
            entries.append((path, arc))

    # 1. Data: splits, triplets.csv, ca_images, optional manifests
    for rel in (
        "data/splits/train.csv",
        "data/splits/val.csv",
        "data/splits/split_summary.json",
        "data/triplets/triplets.csv",
        "data/viton_targets.csv",
        "data/viton_donors.csv",
    ):
        add_file(v3_dir / rel)
    for img in ca_images:
        add_file(img)

    # 2. Checkpoints & metadata trong outputs/lora-viton-t4/
    for ckpt in ckpts:
        for file_path in sorted(ckpt.iterdir()):
            if file_path.is_file():
                add_file(file_path)
    for meta_name in ("latest_checkpoint.txt", "resolved_config.json", "train_log.jsonl"):
        add_file(run_dir / meta_name)

    return entries


def package_v3_artifacts_bundle(
    v3_dir: Path,
    dist_dir: Path,
    *,
    username: str = "<KAGGLE_USERNAME>",
    artifacts_slug: str = "mori-vton-v3-artifacts",
) -> dict:
    """Đóng gói outputs/kaggle-v3 (triplets + splits + checkpoints) thành Kaggle Dataset riêng."""
    entries = collect_v3_artifact_files(v3_dir)
    artifacts_dir = dist_dir.resolve() / "kaggle-v3-artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    zip_path = artifacts_dir / f"{artifacts_slug}.zip"

    # compresslevel=1 giúp nén ~250 MB PNG/safetensors nhanh trong vài giây thay vì tốn hàng chục giây
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for src, arcname in entries:
            zf.write(src, arcname=arcname)

    dataset_meta = {
        "title": "MORI VTON v3 Artifacts (Triplets & Checkpoints)",
        "id": f"{username}/{artifacts_slug}",
        "licenses": [{"name": "other"}],
    }
    meta_path = atomic_write_json(artifacts_dir / "dataset-metadata.json", dataset_meta)
    return {
        "artifacts_dir": str(artifacts_dir),
        "zip_path": str(zip_path),
        "file_count": len(entries),
        "archived_files": [arc for _, arc in entries],
        "dataset_metadata": str(meta_path),
        "dataset_id": dataset_meta["id"],
    }


def package_kaggle_bundle(
    repo_root: Path,
    dist_dir: Path,
    *,
    username: str = "<KAGGLE_USERNAME>",
    dataset_slug: str = "mori-vton-code",
    kernel_slug: str = "mori-vton-t4-train",
    viton_dataset_ref: str = "marquis03/high-resolution-viton-zalando-dataset",
    v3_artifacts_dir: Path | None = None,
    artifacts_slug: str = "mori-vton-v3-artifacts",
    include_artifacts_source: bool = False,
) -> dict:
    repo_root = repo_root.resolve()
    dist_dir = dist_dir.resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)

    # 1. Đóng gói mã nguồn sạch dist/mori-vton-code.zip
    zip_path = dist_dir / f"{dataset_slug}.zip"
    archived = build_clean_zip(repo_root, zip_path)

    # 2. Thư mục Kaggle Dataset (dist/kaggle-dataset/)
    dataset_dir = dist_dir / "kaggle-dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_zip = dataset_dir / zip_path.name
    shutil.copy2(zip_path, dataset_zip)
    dataset_meta = {
        "title": "MORI VTON Codebase",
        "id": f"{username}/{dataset_slug}",
        "licenses": [{"name": "apache-2.0"}],
    }
    dataset_meta_path = atomic_write_json(dataset_dir / "dataset-metadata.json", dataset_meta)

    # 2b. (Tùy chọn) Đóng gói dataset artifacts v3 (100 triplets + splits + checkpoint-100/200)
    artifacts_result = None
    if v3_artifacts_dir is not None:
        artifacts_result = package_v3_artifacts_bundle(
            v3_artifacts_dir,
            dist_dir,
            username=username,
            artifacts_slug=artifacts_slug,
        )

    dataset_sources = [
        f"{username}/{dataset_slug}",
        viton_dataset_ref,
    ]
    if v3_artifacts_dir is not None or include_artifacts_source:
        dataset_sources.append(f"{username}/{artifacts_slug}")

    # 3. Thư mục Kaggle Kernel (dist/kaggle-kernel/)
    notebook_src = repo_root / "notebooks" / "kaggle_t4_train.ipynb"
    if not notebook_src.is_file():
        raise FileNotFoundError(f"Không tìm thấy Kaggle Notebook: {notebook_src}")
    kernel_dir = dist_dir / "kaggle-kernel"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel_nb = kernel_dir / notebook_src.name
    shutil.copy2(notebook_src, kernel_nb)
    kernel_meta = {
        "id": f"{username}/{kernel_slug}",
        "title": "MORI VTON LoRA Training (Kaggle T4 x2)",
        "code_file": notebook_src.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    kernel_meta_path = atomic_write_json(kernel_dir / "kernel-metadata.json", kernel_meta)

    result = {
        "zip_path": str(zip_path),
        "file_count": len(archived),
        "archived_files": archived,
        "dataset_metadata": str(dataset_meta_path),
        "kernel_metadata": str(kernel_meta_path),
        "kernel_notebook": str(kernel_nb),
        "dataset_sources": dataset_sources,
    }
    if artifacts_result is not None:
        result["v3_artifacts"] = artifacts_result
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Thư mục gốc repo mori-vton")
    parser.add_argument("--dist-dir", type=Path, default=REPO_ROOT / "dist", help="Thư mục xuất gói đóng gói")
    parser.add_argument("--username", default="<KAGGLE_USERNAME>", help="Tên tài khoản Kaggle cho metadata CLI")
    parser.add_argument("--dataset-slug", default="mori-vton-code")
    parser.add_argument("--kernel-slug", default="mori-vton-t4-train")
    parser.add_argument(
        "--v3-artifacts-dir",
        type=Path,
        default=None,
        help="Thư mục output Kaggle v3 (ví dụ outputs/kaggle-v3) để đóng gói thành dist/kaggle-v3-artifacts/",
    )
    parser.add_argument("--artifacts-slug", default="mori-vton-v3-artifacts")
    parser.add_argument(
        "--include-artifacts-source",
        action="store_true",
        help="Gắn nguồn dataset artifacts vào kernel-metadata.json mà không cần nén lại zip artifacts",
    )
    args = parser.parse_args(argv)

    result = package_kaggle_bundle(
        args.repo_root,
        args.dist_dir,
        username=args.username,
        dataset_slug=args.dataset_slug,
        kernel_slug=args.kernel_slug,
        v3_artifacts_dir=args.v3_artifacts_dir,
        artifacts_slug=args.artifacts_slug,
        include_artifacts_source=args.include_artifacts_source,
    )
    zip_size_kb = Path(result["zip_path"]).stat().st_size / 1024.0
    print(f"Đã đóng gói {result['file_count']} tệp sạch -> {result['zip_path']} ({zip_size_kb:.1f} KB)")
    print(f"Dataset metadata: {result['dataset_metadata']}")
    if "v3_artifacts" in result:
        art = result["v3_artifacts"]
        art_mb = Path(art["zip_path"]).stat().st_size / (1024.0 * 1024.0)
        print(f"Đã đóng gói {art['file_count']} tệp artifacts v3 -> {art['zip_path']} ({art_mb:.1f} MB)")
        print(f"Artifacts metadata: {art['dataset_metadata']}")
    print(f"Kernel metadata : {result['kernel_metadata']}")
    print("\nLệnh đẩy lên Kaggle qua CLI (dùng -p . bên trong thư mục để tránh lỗi đường dẫn Windows):")
    print('  1. Push-Location dist\\kaggle-dataset; try { kaggle datasets version -p . -m "Update code" } finally { Pop-Location }')
    if "v3_artifacts" in result:
        print("  2. Push-Location dist\\kaggle-v3-artifacts; try { kaggle datasets create -p . } finally { Pop-Location }")
        print("  3. Push-Location dist\\kaggle-kernel; try { kaggle kernels push -p . } finally { Pop-Location }")
    else:
        print("  2. Push-Location dist\\kaggle-kernel; try { kaggle kernels push -p . } finally { Pop-Location }")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
