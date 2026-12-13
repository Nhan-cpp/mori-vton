#!/usr/bin/env python3
"""Sinh bộ dữ liệu Pseudo-Triplet chống Identity-Copy cho fine-tune segmentation_free=True.

Nhận danh sách ảnh thật người mẫu mặc áo MORI B (target_image) cùng ảnh áo B (garment_image)
và kho áo donor A, dùng TryOnPipeline gốc mặc thử áo donor A lên ảnh target để sinh ra
ca_image (cùng người mẫu và tư thế nhưng đang mặc áo A khác hẳn áo B).

Đầu ra:
- <out-dir>/ca_images/<pair_id>.png
- <out-dir>/triplets.csv với schema chuẩn:
  pair_id,person_id,garment_id,ca_image,garment_image,target_image,category,garment_photo_type,qa_status
- <out-dir>/run_meta.json (ghi nguyên tử sau mỗi cặp, hỗ trợ --resume).
"""

from __future__ import annotations

import argparse
import csv
import inspect
import io
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

if __package__:
    from .pair_manifest import CATEGORIES, PHOTO_TYPES, record_pair_id
else:
    from pair_manifest import CATEGORIES, PHOTO_TYPES, record_pair_id

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import atomic_write_json, atomic_write_text, load_rgb_image

TRIPLET_COLUMNS = [
    "pair_id",
    "person_id",
    "garment_id",
    "ca_image",
    "garment_image",
    "target_image",
    "category",
    "garment_photo_type",
    "qa_status",
]

TARGET_REQUIRED = {"person_id", "garment_id", "target_image", "garment_image", "category"}
DONOR_REQUIRED = {"garment_image", "category"}


def read_targets_csv(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if missing := TARGET_REQUIRED - set(headers):
            raise ValueError(f"targets CSV thiếu cột: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("targets CSV có tên cột trùng")
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"targets CSV dòng {line}: thừa cột")
            for col in ("person_id", "garment_id"):
                if not (row[col] or "").strip():
                    raise ValueError(f"targets CSV dòng {line}: thiếu {col}")
                row[col] = row[col].strip()
            raw_id = (row.get("sample_id") or row.get("pair_id") or "").strip()
            if not raw_id:
                raw_id = (
                    row["person_id"]
                    if row["person_id"] == row["garment_id"]
                    else f"{row['person_id']}__{row['garment_id']}"
                )
            sample_id = record_pair_id(raw_id, seen, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"targets CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = (row.get("garment_photo_type") or "flat-lay").strip()
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"targets CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            row["sample_id"] = sample_id
            row["garment_photo_type"] = photo_type
            for key in ("target_image", "garment_image"):
                raw = (row[key] or "").strip()
                if not raw:
                    raise ValueError(f"targets CSV dòng {line}: thiếu đường dẫn {key}")
                img_path = (path.parent / raw).resolve()
                if not img_path.is_file():
                    raise FileNotFoundError(f"targets CSV dòng {line}: không thấy ảnh {img_path}")
                row[key] = img_path
            rows.append(row)
    if not rows:
        raise ValueError("targets CSV không có dòng nào")
    return rows


def read_donors_csv(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if missing := DONOR_REQUIRED - set(headers):
            raise ValueError(f"donors CSV thiếu cột: {', '.join(sorted(missing))}")
        if "donor_id" not in headers and "garment_id" not in headers:
            raise ValueError("donors CSV thiếu cột định danh: cần 'donor_id' hoặc 'garment_id'")
        if len(headers) != len(set(headers)):
            raise ValueError("donors CSV có tên cột trùng")
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"donors CSV dòng {line}: thừa cột")
            raw_donor_id = (row.get("donor_id") or row.get("garment_id") or "").strip()
            donor_id = record_pair_id(raw_donor_id, seen, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"donors CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = (row.get("garment_photo_type") or "flat-lay").strip()
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"donors CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            raw = (row["garment_image"] or "").strip()
            if not raw:
                raise ValueError(f"donors CSV dòng {line}: thiếu đường dẫn garment_image")
            img_path = (path.parent / raw).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"donors CSV dòng {line}: không thấy ảnh {img_path}")
            row["donor_id"] = donor_id
            row["garment_photo_type"] = photo_type
            row["garment_image"] = img_path
            rows.append(row)
    if not rows:
        raise ValueError("donors CSV không có dòng nào")
    return rows


def plan_triplet_jobs(
    targets: list[dict],
    donors: list[dict],
    donors_per_target: int = 1,
    seed: int = 42,
    parser_free: bool = False,
) -> list[dict]:
    """Lập kế hoạch ghép (target wearing B, donor A) cùng category, đảm bảo donor != garment B."""
    if donors_per_target < 1:
        raise ValueError("--donors-per-target phải >= 1")
    donors_by_cat: dict[str, list[dict]] = defaultdict(list)
    for donor in donors:
        if parser_free and donor["garment_photo_type"] != "flat-lay":
            continue
        donors_by_cat[donor["category"]].append(donor)

    rng = random.Random(seed)
    jobs = []
    for target in targets:
        candidates = [
            d for d in donors_by_cat[target["category"]]
            if d["donor_id"] != target["garment_id"]
            and d["garment_image"].resolve() != target["garment_image"].resolve()
        ]
        if not candidates:
            raise ValueError(
                f"Không tìm thấy áo donor hợp lệ cho sample {target['sample_id']!r} "
                f"(category={target['category']!r}, garment_id={target['garment_id']!r})."
            )
        chosen = rng.sample(candidates, k=min(donors_per_target, len(candidates)))
        for idx, donor in enumerate(chosen):
            pair_id = target["sample_id"] if donors_per_target == 1 else f"{target['sample_id']}__d{idx + 1}_{donor['donor_id']}"
            jobs.append({"pair_id": pair_id, "target": target, "donor": donor})
    return jobs


def _rel_or_abs(target_path: Path, base_dir: Path) -> str:
    """Giữ đường dẫn tương đối cho tệp nằm bên trong out_dir (như ca_images/...);
    giữ đường dẫn tuyệt đối cho dữ liệu nguồn nằm ngoài out_dir (như /kaggle/input/...)
    để triplets.csv vẫn dùng được khi đóng gói thành Kaggle Dataset cho phiên sau.
    """
    resolved_target = target_path.resolve()
    resolved_base = base_dir.resolve()
    if resolved_target.is_relative_to(resolved_base):
        return resolved_target.relative_to(resolved_base).as_posix()
    return resolved_target.as_posix()


def _write_triplets_csv(path: Path, rows: list[dict[str, str]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=TRIPLET_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue(), encoding="utf-8")


def _shard_filenames(out_dir: Path, shard_index: int, num_shards: int) -> tuple[Path, Path]:
    if num_shards > 1:
        return out_dir / f"triplets_shard{shard_index}.csv", out_dir / f"run_meta_shard{shard_index}.json"
    return out_dir / "triplets.csv", out_dir / "run_meta.json"


def _load_existing_triplets(
    out_dir: Path,
    expected_params: dict,
    *,
    csv_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[list[dict[str, str]], set[str]]:
    meta_path = meta_path or (out_dir / "run_meta.json")
    csv_path = csv_path or (out_dir / "triplets.csv")
    if not meta_path.is_file() and not csv_path.is_file():
        return [], set()
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check_keys = (
            "num_timesteps",
            "guidance_scale",
            "seed",
            "segmentation_free",
            "parser_free",
            "donors_per_target",
            "shard_index",
            "num_shards",
        )
        for key in check_keys:
            if key in meta.get("params", {}) and meta["params"].get(key) != expected_params.get(key):
                raise ValueError(
                    f"Không thể --resume vì tham số {key!r} khác nhau: "
                    f"cũ={meta['params'].get(key)!r}, mới={expected_params.get(key)!r}."
                )
    existing_rows: list[dict[str, str]] = []
    done_ids: set[str] = set()
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            for row in reader:
                ca_path = (csv_path.parent / row["ca_image"]).resolve()
                if ca_path.is_file() and ca_path.stat().st_size > 0:
                    existing_rows.append(row)
                    done_ids.add(row["pair_id"])
    return existing_rows, done_ids


def merge_shard_csvs(shard_paths: list[Path], out_dir: Path, output_name: str = "triplets.csv") -> Path:
    """Gộp nhiều file triplets_shard*.csv thành 1 triplets.csv duy nhất bằng atomic write.

    Kiểm tra không trùng pair_id (sample_id), giữ nguyên đường dẫn tương đối/tuyệt đối hợp lệ.
    """
    if not shard_paths:
        raise ValueError("Cần ít nhất 1 tệp CSV shard để gộp.")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for shard_path in shard_paths:
        shard_resolved = shard_path.resolve()
        if not shard_resolved.is_file():
            raise FileNotFoundError(f"Không thấy file shard: {shard_resolved}")
        with shard_resolved.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            headers = reader.fieldnames or []
            if missing := set(TRIPLET_COLUMNS) - set(headers):
                raise ValueError(f"{shard_resolved.name} thiếu cột: {', '.join(sorted(missing))}")
            for row in reader:
                line = reader.line_num
                if None in row:
                    raise ValueError(f"{shard_resolved.name} dòng {line}: thừa cột")
                pair_id = record_pair_id(row["pair_id"], seen_ids, line)
                normalized = {col: (row.get(col) or "").strip() for col in TRIPLET_COLUMNS}
                normalized["pair_id"] = pair_id
                # Rebase đường dẫn tương đối nếu file shard nằm khác thư mục với out_dir
                if shard_resolved.parent != out_dir:
                    for path_col in ("ca_image", "garment_image", "target_image"):
                        raw_val = normalized[path_col]
                        if raw_val and not Path(raw_val).is_absolute():
                            target_abs = (shard_resolved.parent / raw_val).resolve()
                            normalized[path_col] = _rel_or_abs(target_abs, out_dir)
                ca_abs = (out_dir / normalized["ca_image"]).resolve()
                if not ca_abs.is_file():
                    raise FileNotFoundError(
                        f"{shard_resolved.name} dòng {line} (pair_id={pair_id!r}): không thấy ảnh {ca_abs}"
                    )
                merged_rows.append(normalized)

    if not merged_rows:
        raise ValueError("Các file shard không chứa dòng nào để gộp.")

    merged_rows.sort(key=lambda r: r["pair_id"])
    out_csv = out_dir / output_name
    _write_triplets_csv(out_csv, merged_rows)
    return out_csv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets-csv", type=Path, help="CSV mẫu thật mặc áo MORI B")
    parser.add_argument("--donors-csv", type=Path, help="CSV kho áo donor A")
    parser.add_argument("--out-dir", required=True, type=Path, help="Thư mục xuất ca_images/ và triplets.csv")
    parser.add_argument("--weights-dir", type=str, help="Thư mục trọng số FASHN VTON 1.5")
    parser.add_argument("--donors-per-target", type=int, default=1, help="Số áo donor sinh cho mỗi mẫu target")
    parser.add_argument("--num-timesteps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cuda, cuda:0, cuda:1 hoặc cpu")
    parser.add_argument("--shard-index", type=int, default=0, help="Chỉ số shard (0 .. num-shards-1)")
    parser.add_argument("--num-shards", type=int, default=1, help="Tổng số shard chạy song song nhiều GPU")
    parser.add_argument(
        "--merge-shards",
        nargs="+",
        type=Path,
        default=None,
        help="Gộp danh sách các file triplets_shard*.csv thành 1 triplets.csv duy nhất rồi thoát",
    )
    parser.add_argument("--no-segmentation-free", action="store_false", dest="segmentation_free")
    parser.add_argument("--parser-free", action="store_true", help="chỉ dùng áo donor flat-lay, không nạp human parser")
    parser.add_argument("--resume", action="store_true", help="tiếp tục nếu CSV đầu ra đã có sẵn")
    parser.add_argument("--validate-only", action="store_true", help="chỉ kiểm tra CSV và kế hoạch ghép donor")
    args = parser.parse_args(argv)

    if args.merge_shards is not None:
        try:
            merged_csv = merge_shard_csvs(args.merge_shards, args.out_dir)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(str(exc))
        with merged_csv.open(encoding="utf-8", newline="") as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        print(f"Đã gộp {len(args.merge_shards)} shard -> {merged_csv} ({count} triplet duy nhất).")
        return

    if not args.targets_csv or not args.donors_csv:
        parser.error("cần --targets-csv và --donors-csv (hoặc dùng --merge-shards để gộp shard)")
    if not args.validate_only and not args.weights_dir:
        parser.error("cần --weights-dir khi chạy sinh pseudo-triplet")
    if args.num_shards < 1:
        parser.error("--num-shards phải >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        parser.error(f"--shard-index ({args.shard_index}) phải nằm trong [0, {args.num_shards - 1}]")
    if args.parser_free and not args.segmentation_free:
        parser.error("--parser-free không dùng cùng --no-segmentation-free")

    try:
        targets = read_targets_csv(args.targets_csv)
        donors = read_donors_csv(args.donors_csv)
        all_jobs = plan_triplet_jobs(
            targets,
            donors,
            donors_per_target=args.donors_per_target,
            seed=args.seed,
            parser_free=args.parser_free,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    # Chia shard tất định theo chỉ số gốc (idx % num_shards == shard_index)
    indexed_jobs = [
        (orig_idx, job)
        for orig_idx, job in enumerate(all_jobs)
        if orig_idx % args.num_shards == args.shard_index
    ]

    if args.validate_only:
        print(
            f"Hợp lệ: {len(targets)} target, {len(donors)} donor -> "
            f"{len(indexed_jobs)}/{len(all_jobs)} job (shard {args.shard_index}/{args.num_shards})."
        )
        return

    params = {
        "num_timesteps": args.num_timesteps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "segmentation_free": args.segmentation_free,
        "parser_free": args.parser_free,
        "donors_per_target": args.donors_per_target,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ca_dir = args.out_dir / "ca_images"
    ca_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = _shard_filenames(args.out_dir, args.shard_index, args.num_shards)

    existing_rows: list[dict[str, str]] = []
    done_ids: set[str] = set()
    if args.resume:
        try:
            existing_rows, done_ids = _load_existing_triplets(
                args.out_dir, params, csv_path=csv_path, meta_path=meta_path
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        if done_ids:
            print(f"[shard {args.shard_index}/{args.num_shards}] Tiếp tục (--resume): bỏ qua {len(done_ids)} triplet đã sinh.")

    pending = [(orig_idx, job) for orig_idx, job in indexed_jobs if job["pair_id"] not in done_ids]
    if not pending:
        print(f"[shard {args.shard_index}/{args.num_shards}] Đã đủ {len(existing_rows)} triplet tại {csv_path}.")
        return

    import fashn_vton

    pipeline_kwargs = {}
    if args.parser_free:
        if "allow_human_parser" not in inspect.signature(fashn_vton.TryOnPipeline).parameters:
            parser.error("--parser-free cần bản vá FASHN 1.5.0+mori.1")
        pipeline_kwargs["allow_human_parser"] = False

    pipeline = fashn_vton.TryOnPipeline(weights_dir=args.weights_dir, device=args.device, **pipeline_kwargs)
    manifest_rows = list(existing_rows)
    meta = {
        "params": params,
        "device": str(pipeline.device),
        "dtype": str(pipeline.inference_dtype),
        "fashn_version": fashn_vton.__version__,
        "total_planned": len(indexed_jobs),
        "total_global_planned": len(all_jobs),
        "completed": len(manifest_rows),
    }

    for orig_idx, job in pending:
        t0 = time.perf_counter()
        target = job["target"]
        donor = job["donor"]
        person_rgb = load_rgb_image(target["target_image"])
        donor_rgb = load_rgb_image(donor["garment_image"])
        result = pipeline(
            person_image=person_rgb,
            garment_image=donor_rgb,
            category=target["category"],
            garment_photo_type=donor["garment_photo_type"],
            num_samples=1,
            num_timesteps=args.num_timesteps,
            guidance_scale=args.guidance_scale,
            seed=args.seed + orig_idx,
            segmentation_free=args.segmentation_free,
        )
        ca_path = ca_dir / f"{job['pair_id']}.png"
        result.images[0].save(ca_path)

        row = {
            "pair_id": job["pair_id"],
            "person_id": target["person_id"],
            "garment_id": target["garment_id"],
            "ca_image": _rel_or_abs(ca_path, args.out_dir),
            "garment_image": _rel_or_abs(target["garment_image"], args.out_dir),
            "target_image": _rel_or_abs(target["target_image"], args.out_dir),
            "category": target["category"],
            "garment_photo_type": target["garment_photo_type"],
            "qa_status": "pending",
        }
        manifest_rows.append(row)
        meta["completed"] = len(manifest_rows)
        _write_triplets_csv(csv_path, manifest_rows)
        atomic_write_json(meta_path, meta)
        print(
            f"[shard {args.shard_index}/{args.num_shards}] [{len(manifest_rows)}/{len(indexed_jobs)}] "
            f"{job['pair_id']} ({time.perf_counter() - t0:.1f}s) -> {ca_path.name}"
        )

    if args.num_shards > 1:
        print(f"[shard {args.shard_index}/{args.num_shards}] Hoàn tất {len(manifest_rows)} triplet tại {csv_path}.")
    else:
        print(f"Hoàn tất {len(manifest_rows)} pseudo-triplet. Hãy lọc cột qa_status -> 'approved' trước khi train.")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
