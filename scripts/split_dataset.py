#!/usr/bin/env python3
"""Tách manifest train/val không rò rỉ (zero-leakage) theo cả person_id và garment_id.

Sử dụng thành phần liên thông đồ thị hai phía (person_id <-> garment_id) để đảm bảo
tập train và tập val KHÔNG có chung bất kỳ person_id hay garment_id nào.

Ví dụ:
    python scripts/split_dataset.py --manifest data/triplets.csv --out-dir data/splits --val-ratio 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.image_io import atomic_write_json, atomic_write_text

PATH_COLUMNS = ("ca_image", "garment_image", "target_image", "person", "garment", "target")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, x: tuple[str, str]) -> tuple[str, str]:
        root = self.parent.setdefault(x, x)
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fieldnames = list(reader.fieldnames or [])
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError("CSV có tên cột trùng")
        missing = {"person_id", "garment_id"} - set(fieldnames)
        if missing:
            raise ValueError(f"CSV thiếu cột bắt buộc: {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"CSV dòng {reader.line_num}: có nhiều giá trị hơn số cột")
            for col in ("person_id", "garment_id"):
                if not (row[col] or "").strip():
                    raise ValueError(f"CSV dòng {reader.line_num}: thiếu giá trị {col}")
                row[col] = row[col].strip()
            rows.append(row)
    if not rows:
        raise ValueError("CSV không có dữ liệu")
    return fieldnames, rows


def _group_components(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    uf = _UnionFind()
    for row in rows:
        uf.union(("P", row["person_id"]), ("G", row["garment_id"]))
    buckets: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        root = uf.find(("P", row["person_id"]))
        buckets[root].append(row)
    return list(buckets.values())


def _split_dense_by_dropping_bridges(
    rows: list[dict[str, str]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Khi đồ thị liên thông dày đặc, tách người mẫu & áo cho val rồi loại các dòng cầu nối."""
    rng = random.Random(seed)
    persons = sorted({r["person_id"] for r in rows})
    garments = sorted({r["garment_id"] for r in rows})
    if len(persons) < 2 or len(garments) < 2:
        raise ValueError("Cần ít nhất 2 person_id và 2 garment_id để tách zero-leakage.")

    rng.shuffle(persons)
    rng.shuffle(garments)

    # Chọn tập ứng viên person và garment cho val để giao điểm chứa ~val_ratio mẫu.
    frac = max(0.2, min(0.5, val_ratio ** 0.5))
    n_val_p = max(1, min(len(persons) - 1, round(len(persons) * frac)))
    n_val_g = max(1, min(len(garments) - 1, round(len(garments) * frac)))
    val_persons = set(persons[:n_val_p])
    val_garments = set(garments[:n_val_g])

    train_rows, val_rows, dropped_rows = [], [], []
    for row in rows:
        in_p = row["person_id"] in val_persons
        in_g = row["garment_id"] in val_garments
        if in_p and in_g:
            val_rows.append(row)
        elif (not in_p) and (not in_g):
            train_rows.append(row)
        else:
            dropped_rows.append(row)

    if not train_rows or not val_rows:
        raise ValueError(
            "Không thể tách zero-leakage ngay cả khi loại dòng cầu nối; "
            "hãy kiểm tra lại phân bố person_id / garment_id hoặc thử --seed khác."
        )
    return train_rows, val_rows, dropped_rows


def split_zero_leakage(
    rows: list[dict[str, str]],
    val_ratio: float = 0.15,
    seed: int = 42,
    drop_bridge_rows: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], int]:
    """Tách danh sách dòng thành (train_rows, val_rows, dropped_rows, num_components)."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong (0, 1), nhận: {val_ratio}")

    components = _group_components(rows)
    num_components = len(components)
    total = len(rows)

    if num_components == 1:
        if not drop_bridge_rows:
            raise ValueError(
                "Toàn bộ dữ liệu tạo thành 1 thành phần liên thông duy nhất giữa person_id và garment_id. "
                "Không thể tách zero-leakage mà giữ 100% dòng. Dùng --drop-bridge-rows nếu chấp nhận "
                "bỏ các cặp cầu nối giữa tập train và val."
            )
        train_rows, val_rows, dropped_rows = _split_dense_by_dropping_bridges(rows, val_ratio, seed)
    else:
        rng = random.Random(seed)
        # Sắp xếp deterministic trước khi trộn để không phụ thuộc thứ tự dict
        ordered = sorted(
            components,
            key=lambda comp: (len(comp), min((r["person_id"], r["garment_id"]) for r in comp)),
        )
        rng.shuffle(ordered)
        target_val = max(1, round(total * val_ratio))

        val_components: list[list[dict[str, str]]] = []
        train_components: list[list[dict[str, str]]] = []
        val_count = 0

        # Chọn tham lam theo kích thước gần target_val, luôn giữ ít nhất 1 component cho cả train và val.
        for idx, comp in enumerate(ordered):
            remaining = len(ordered) - idx - 1
            if not val_components and remaining == 0:
                val_components.append(comp)
                val_count += len(comp)
                continue
            if not train_components and remaining == 0:
                train_components.append(comp)
                continue
            diff_if_add = abs((val_count + len(comp)) - target_val)
            diff_if_skip = abs(val_count - target_val)
            if (not val_components) or (diff_if_add < diff_if_skip and (train_components or remaining > 0)):
                val_components.append(comp)
                val_count += len(comp)
            else:
                train_components.append(comp)

        train_rows = [r for comp in train_components for r in comp]
        val_rows = [r for comp in val_components for r in comp]
        dropped_rows = []

        if (not train_rows or not val_rows) and drop_bridge_rows:
            train_rows, val_rows, dropped_rows = _split_dense_by_dropping_bridges(rows, val_ratio, seed)

    assert_zero_leakage(train_rows, val_rows)
    return train_rows, val_rows, dropped_rows, num_components


def assert_zero_leakage(train_rows: list[dict[str, str]], val_rows: list[dict[str, str]]) -> None:
    """Khẳng định cứng không có bất kỳ person_id hoặc garment_id nào xuất hiện ở cả hai tập."""
    if not train_rows or not val_rows:
        raise ValueError(f"Tập tách bị rỗng: train={len(train_rows)}, val={len(val_rows)}")
    train_persons = {r["person_id"] for r in train_rows}
    val_persons = {r["person_id"] for r in val_rows}
    person_overlap = train_persons & val_persons
    if person_overlap:
        raise AssertionError(f"Rò rỉ person_id giữa train và val: {sorted(person_overlap)[:5]}")

    train_garments = {r["garment_id"] for r in train_rows}
    val_garments = {r["garment_id"] for r in val_rows}
    garment_overlap = train_garments & val_garments
    if garment_overlap:
        raise AssertionError(f"Rò rỉ garment_id giữa train và val: {sorted(garment_overlap)[:5]}")


def rebase_relative_paths(
    rows: list[dict[str, str]],
    src_dir: Path,
    dst_dir: Path,
) -> list[dict[str, str]]:
    """Chuyển đổi các cột đường dẫn ảnh tương đối khi xuất train.csv/val.csv sang thư mục khác.

    Giữ nguyên đường dẫn tuyệt đối (ví dụ /kaggle/input/...) và tính lại đường dẫn tương đối
    chính xác từ dst_dir cho các đường dẫn tương đối (ví dụ ca_images/a.png -> ../triplets/ca_images/a.png).
    """
    src_resolved = src_dir.resolve()
    dst_resolved = dst_dir.resolve()
    if src_resolved == dst_resolved:
        return rows
    rebased = []
    for row in rows:
        updated = dict(row)
        for col in PATH_COLUMNS:
            val = (updated.get(col) or "").strip()
            if not val:
                continue
            p = Path(val)
            if p.is_absolute():
                continue
            target_abs = (src_resolved / p).resolve()
            try:
                updated[col] = Path(os.path.relpath(target_abs, dst_resolved)).as_posix()
            except ValueError:
                updated[col] = target_abs.as_posix()
        rebased.append(updated)
    return rebased


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue(), encoding="utf-8")


def _summarize(rows: list[dict[str, str]]) -> dict:
    summary = {
        "rows": len(rows),
        "unique_persons": len({r["person_id"] for r in rows}),
        "unique_garments": len({r["garment_id"] for r in rows}),
    }
    if rows and "category" in rows[0]:
        summary["by_category"] = dict(sorted(Counter(r["category"] for r in rows).items()))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path, help="CSV đầu vào có cột person_id và garment_id")
    parser.add_argument("--out-dir", required=True, type=Path, help="Thư mục xuất train.csv, val.csv, split_summary.json")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Tỉ lệ tập val mong muốn (mặc định 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định để lặp lại kết quả tách")
    parser.add_argument(
        "--drop-bridge-rows",
        action="store_true",
        help="Cho phép bỏ các dòng cầu nối nếu person_id và garment_id liên thông dày đặc",
    )
    args = parser.parse_args(argv)

    try:
        fieldnames, rows = read_manifest(args.manifest)
        train_rows, val_rows, dropped_rows, num_components = split_zero_leakage(
            rows,
            val_ratio=args.val_ratio,
            seed=args.seed,
            drop_bridge_rows=args.drop_bridge_rows,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = args.manifest.resolve().parent
    train_out = rebase_relative_paths(train_rows, src_dir, args.out_dir)
    val_out = rebase_relative_paths(val_rows, src_dir, args.out_dir)
    _write_csv(args.out_dir / "train.csv", fieldnames, train_out)
    _write_csv(args.out_dir / "val.csv", fieldnames, val_out)
    if dropped_rows:
        dropped_out = rebase_relative_paths(dropped_rows, src_dir, args.out_dir)
        _write_csv(args.out_dir / "dropped_bridges.csv", fieldnames, dropped_out)

    summary = {
        "source_manifest": str(args.manifest.resolve()),
        "val_ratio_requested": args.val_ratio,
        "val_ratio_actual": round(len(val_rows) / (len(train_rows) + len(val_rows)), 4),
        "seed": args.seed,
        "connected_components": num_components,
        "drop_bridge_rows": args.drop_bridge_rows,
        "dropped_count": len(dropped_rows),
        "zero_leakage_verified": True,
        "train": _summarize(train_rows),
        "val": _summarize(val_rows),
    }
    atomic_write_json(args.out_dir / "split_summary.json", summary)
    print(
        f"Đã tách zero-leakage: train={len(train_rows)} dòng ({summary['train']['unique_persons']} người, "
        f"{summary['train']['unique_garments']} áo), val={len(val_rows)} dòng "
        f"({summary['val']['unique_persons']} người, {summary['val']['unique_garments']} áo), "
        f"dropped={len(dropped_rows)}."
    )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
