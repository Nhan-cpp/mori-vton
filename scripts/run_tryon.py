#!/usr/bin/env python3
"""Chạy FASHN VTON 1.5 hàng loạt từ file CSV.

CSV cần id, person, garment, category. garment_photo_type mặc định là model.
Đường dẫn ảnh tính từ thư mục chứa file CSV.

Ví dụ:
    python scripts/run_tryon.py --weights-dir ../weights --pairs data/pairs.csv --out outputs/baseline
"""

import argparse
import csv
import gc
import inspect
import json
import platform
import sys
import time
from pathlib import Path

if __package__:
    from .pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id
else:
    from pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import atomic_write_json, load_rgb_image
from mori_vton.lora_model import load_lora_checkpoint_into_model, resolve_lora_weights_file


def read_pairs(path: Path) -> list[dict]:
    rows = []
    seen_ids = set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        headers = reader.fieldnames or []
        if missing := PAIR_COLUMNS - set(headers):
            raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("CSV có tên cột trùng")
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"CSV dòng {line}: có nhiều giá trị hơn số cột")
            record_pair_id(row["id"], seen_ids, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = row.get("garment_photo_type") or "model"
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            row["garment_photo_type"] = photo_type
            for key in ("person", "garment"):
                if not row[key] or not row[key].strip():
                    raise ValueError(f"CSV dòng {line}: thiếu đường dẫn {key}")
                image_path = (path.parent / row[key]).resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(f"CSV dòng {line}: không thấy ảnh {image_path}")
                row[key] = image_path
            rows.append(row)
    if not rows:
        raise ValueError("CSV không có cặp ảnh")
    return rows


def check_input_images(rows: list[dict]) -> dict[str, list[str]]:
    from PIL import Image

    dimensions = {}
    warnings = {}
    for row in rows:
        for key in ("person", "garment"):
            path = row[key]
            if path not in dimensions:
                try:
                    image = load_rgb_image(path)
                    dimensions[path] = image.size
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"{row['id']}: không đọc được ảnh {key}: {path} ({exc})") from exc
        if min(dimensions[row["garment"]]) < 512:
            warnings[row["id"]] = ["Cạnh ngắn ảnh áo dưới 512 px."]
    return warnings


def write_run_log(out: Path, run: dict) -> Path:
    return atomic_write_json(out / "run.json", run)


_RESUME_PARAM_KEYS = (
    "num_timesteps",
    "guidance_scale",
    "seed",
    "segmentation_free",
    "parser_free",
    "lora_checkpoint",
    "lora_weights_mode",
)


def _load_resume_state(out: Path, run: dict) -> tuple[dict, set[str], set[str]]:
    logfile = out / "run.json"
    if not logfile.is_file():
        return run, set(), set()
    existing = json.loads(logfile.read_text(encoding="utf-8"))
    if not isinstance(existing, dict) or not isinstance(existing.get("params"), dict):
        raise ValueError(f"{logfile} không hợp lệ để --resume.")
    for key in _RESUME_PARAM_KEYS:
        if existing["params"].get(key) != run["params"].get(key):
            raise ValueError(
                f"Không thể --resume vì tham số {key!r} khác nhau: "
                f"cũ={existing['params'].get(key)!r}, mới={run['params'].get(key)!r}."
            )
    for key in ("person_check", "person_check_requires_single"):
        if existing.get(key) != run.get(key):
            raise ValueError(
                f"Không thể --resume vì cấu hình {key!r} khác nhau: "
                f"cũ={existing.get(key)!r}, mới={run.get(key)!r}."
            )
    completed_ids = set()
    kept_results = []
    for entry in existing.get("results", []):
        pair_id = entry.get("id") if isinstance(entry, dict) else None
        out_name = entry.get("output") if isinstance(entry, dict) else None
        if pair_id and out_name:
            out_file = out / out_name
            if out_file.is_file() and out_file.stat().st_size > 0:
                completed_ids.add(pair_id)
                kept_results.append(entry)
    skipped_entries = [item for item in existing.get("skipped", []) if isinstance(item, dict) and item.get("id")]
    skipped_ids = {item["id"] for item in skipped_entries}
    run["results"] = kept_results
    run["skipped"] = skipped_entries
    return run, completed_ids, skipped_ids


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir")
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--num-timesteps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-segmentation-free", action="store_false", dest="segmentation_free")
    ap.add_argument("--device", default=None, help="cuda hoặc cpu; mặc định để FASHN tự chọn")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N cặp đầu, để thử nhanh trên CPU")
    ap.add_argument("--no-check", action="store_false", dest="check",
                    help="bỏ bước kiểm tra ảnh người (scripts/check_person.py)")
    ap.add_argument("--validate-only", action="store_true", help="kiểm tra CSV và đọc ảnh, không nạp mô hình")
    ap.add_argument("--parser-free", action="store_true", help="chỉ nhận ảnh áo flat-lay, không dùng human parser")
    ap.add_argument("--lora-checkpoint", type=Path, default=None,
                    help="thư mục checkpoint LoRA (hoặc file .safetensors) để gắn lên TryOnModel khi suy luận")
    ap.add_argument("--lora-weights-mode", choices=("ema", "raw"), default="ema",
                    help="chọn ema_weights.safetensors (mặc định) hay lora_weights.safetensors khi nạp từ thư mục checkpoint")
    ap.add_argument("--lora-alpha", type=float, default=None,
                    help="ghi đè alpha khi nạp trực tiếp file .safetensors không kèm training_state.pt")
    ap.add_argument("--resume", action="store_true", help="tiếp tục batch đã gián đoạn nếu run.json khớp tham số")
    args = ap.parse_args(argv)
    if not args.validate_only and (not args.weights_dir or args.out is None):
        ap.error("cần --weights-dir và --out khi chạy suy luận")
    if args.validate_only and args.limit is not None:
        ap.error("--validate-only kiểm tra toàn bộ CSV, chỉ dùng --limit khi chạy suy luận")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit phải từ 1 trở lên")
    if args.num_timesteps < 1:
        ap.error("--num-timesteps phải từ 1 trở lên")
    if args.parser_free and not args.segmentation_free:
        ap.error("--parser-free không dùng cùng --no-segmentation-free")

    resolved_lora_file: Path | None = None
    if args.lora_checkpoint is not None:
        try:
            resolved_lora_file, _ = resolve_lora_weights_file(
                args.lora_checkpoint, weights_mode=args.lora_weights_mode
            )
        except (OSError, ValueError) as exc:
            ap.error(f"--lora-checkpoint không hợp lệ: {exc}")

    try:
        rows = read_pairs(args.pairs)[:args.limit]
        if args.parser_free:
            incompatible = [row["id"] for row in rows if row["garment_photo_type"] != "flat-lay"]
            if incompatible:
                raise ValueError("--parser-free yêu cầu garment_photo_type=flat-lay: " + ", ".join(incompatible))
        garment_warnings = check_input_images(rows)
    except (OSError, ValueError, csv.Error) as exc:
        ap.error(str(exc))

    for pair_id, warnings in garment_warnings.items():
        print(f"{pair_id}: {' '.join(warnings)}")
    if args.validate_only:
        print(f"Đã kiểm tra CSV và đọc ảnh cho {len(rows)} cặp.")
        return

    run = {
        "params": {
            "num_timesteps": args.num_timesteps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "segmentation_free": args.segmentation_free,
            "parser_free": args.parser_free,
            "lora_checkpoint": str(resolved_lora_file) if resolved_lora_file is not None else None,
            "lora_weights_mode": args.lora_weights_mode if resolved_lora_file is not None else None,
            "device": args.device,
            "dtype": None,
        },
        "lora": None,
        "machine": platform.platform(),
        "fashn_version": None,
        "model_load_seconds": None,
        "person_check": args.check,
        "person_check_requires_single": args.check and args.parser_free,
        "results": [],
        "skipped": [],
    }

    completed_ids: set[str] = set()
    skipped_ids: set[str] = set()
    if args.resume:
        try:
            run, completed_ids, skipped_ids = _load_resume_state(args.out, run)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            ap.error(str(exc))
        if completed_ids or skipped_ids:
            rows = [r for r in rows if r["id"] not in completed_ids and r["id"] not in skipped_ids]
            print(
                f"Tiếp tục (--resume): đã có {len(completed_ids)} ảnh xong, "
                f"{len(skipped_ids)} cặp đã bỏ qua, còn {len(rows)} cặp cần xử lý."
            )
            if not rows:
                logfile = write_run_log(args.out, run)
                print(f"Không còn cặp mới cần chạy. Nhật ký: {logfile}")
                return

    # Kiểm tra ảnh người trong vài giây, trước khi nạp mô hình thử áo và chạy hàng chục phút trên CPU.
    checks = {}
    if args.check:
        import check_person

        limits = check_person.Limits(require_single_person=args.parser_free)
        checks = check_person.check_rows(rows, args.weights_dir, limits)
        gc.collect()
        for row in rows:
            check_person.print_result(row["id"], checks[row["id"]])
        new_skipped = [{"id": r["id"], "errors": checks[r["id"]].errors} for r in rows if not checks[r["id"]].ok]
        run["skipped"].extend(new_skipped)
        rows = [r for r in rows if checks[r["id"]].ok]
        if new_skipped:
            print(f"Bỏ qua {len(new_skipped)} cặp vì ảnh người không đạt. Dùng --no-check để chạy bất chấp.")
        if not rows:
            write_run_log(args.out, run)
            if run["results"]:
                print(f"Không còn cặp hợp lệ mới. Đã giữ {len(run['results'])} ảnh cũ.")
                return
            sys.exit("Không còn cặp nào để chạy.")

    # Nhập muộn để kiểm tra ảnh xong trước khi nạp mô hình (vài GB).
    import fashn_vton

    pipeline_options = {}
    if args.parser_free:
        if "allow_human_parser" not in inspect.signature(fashn_vton.TryOnPipeline).parameters:
            ap.error("--parser-free cần bản FASHN từ scripts/setup_env.ps1 -ParserFree")
        pipeline_options["allow_human_parser"] = False
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = fashn_vton.TryOnPipeline(weights_dir=args.weights_dir, device=args.device, **pipeline_options)
    if args.lora_checkpoint is not None:
        if not hasattr(pipeline, "tryon_model"):
            ap.error("TryOnPipeline không có thuộc tính tryon_model để gắn LoRA checkpoint.")
        import torch

        infer_dtype = pipeline.inference_dtype if isinstance(pipeline.inference_dtype, torch.dtype) else None
        lora_meta = load_lora_checkpoint_into_model(
            pipeline.tryon_model,
            args.lora_checkpoint,
            weights_mode=args.lora_weights_mode,
            alpha_override=args.lora_alpha,
            device=pipeline.device,
            dtype=infer_dtype,
        )
        run["lora"] = lora_meta
        print(
            f"Đã nạp LoRA ({lora_meta['weights_mode']}, rank={lora_meta['rank']}, "
            f"alpha={lora_meta['alpha']}, step={lora_meta['global_step']}): {lora_meta['weights_file']}"
        )
    run["model_load_seconds"] = round(time.perf_counter() - t0, 2)
    run["params"].update(device=str(pipeline.device), dtype=str(pipeline.inference_dtype))
    run["fashn_version"] = fashn_vton.__version__

    # Cache nhẹ ảnh garment/person được dùng lại giữa nhiều cặp (ví dụ 1 người thử nhiều áo)
    rgb_cache: dict[Path, object] = {}
    last_person_key: Path | None = None
    last_person_img = None

    for row in rows:
        start = time.perf_counter()
        if row["person"] == last_person_key and last_person_img is not None:
            person_rgb = last_person_img
        else:
            person_rgb = load_rgb_image(row["person"])
            last_person_key = row["person"]
            last_person_img = person_rgb

        garment_path = row["garment"]
        if garment_path in rgb_cache:
            garment_rgb = rgb_cache[garment_path]
        else:
            garment_rgb = load_rgb_image(garment_path)
            if len(rgb_cache) < 32:
                rgb_cache[garment_path] = garment_rgb

        result = pipeline(
            person_image=person_rgb,
            garment_image=garment_rgb,
            category=row["category"],
            garment_photo_type=row["garment_photo_type"],
            num_samples=1,
            num_timesteps=args.num_timesteps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            segmentation_free=args.segmentation_free,
        )
        seconds = time.perf_counter() - start
        out_path = args.out / f"{row['id']}.png"
        result.images[0].save(out_path)
        entry = {"id": row["id"], "category": row["category"], "output": out_path.name, "seconds": round(seconds, 2)}
        entry["garment_photo_type"] = row["garment_photo_type"]
        if row["id"] in garment_warnings:
            entry["garment_check_warnings"] = garment_warnings[row["id"]]
        if row["id"] in checks:
            entry["person_check_warnings"] = checks[row["id"]].warnings
        run["results"].append(entry)
        write_run_log(args.out, run)
        print(f"{row['id']}: {seconds:.1f}s -> {out_path}")

    logfile = write_run_log(args.out, run)
    print(f"Xong {len(run['results'])} ảnh. Nhật ký: {logfile}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
