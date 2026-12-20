"""Ablation table: each `v2_3d+<one switch off>` engine against the full candidate, per family.

    python -m bench.live.ablate --rows outputs/livebench/mini_ablate/rows.jsonl --ref v2_3d

dC > 0 nghĩa là tắt thành phần đó làm kết quả TỆ đi (thành phần có ích); dC < 0 là có hại.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .cases import FAMILIES
from .compare import classify, load_rows
from .metrics import composite_cost


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--ref", default="v2_3d")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = load_rows(args.rows)
    ref = rows[args.ref]
    lines = [f"# Ablation so với {args.ref}\n", "dC = C(tắt thành phần) - C(đầy đủ); dương = thành phần có ích.\n"]
    fams = [f for f in FAMILIES if any(r["family"] == f for r in ref.values())]
    header = "| Engine | Ca | C | dC TB | Thua đậm của bản đầy đủ | " + " | ".join(fams) + " |"
    lines += [header, "|" + "---|" * (5 + len(fams))]
    for eng in sorted(rows):
        if eng == args.ref:
            continue
        R = rows[eng]
        ids = [i for i in ref if i in R and R[i]["hash"] == ref[i]["hash"] and R[i].get("gt_version") == ref[i].get("gt_version")]
        if not ids:
            continue
        d = np.array([composite_cost(R[i]) - composite_cost(ref[i]) for i in ids])
        # bản đầy đủ thua đậm so với bản tắt thành phần = thành phần gây hại ở ca đó
        heavy = sum(1 for i in ids if classify(R[i], ref[i])[0] == "heavy")
        per_f = []
        for f in fams:
            fd = [composite_cost(R[i]) - composite_cost(ref[i]) for i in ids if ref[i]["family"] == f]
            per_f.append(f"{np.mean(fd):+.3f}" if fd else "—")
        c_mean = float(np.mean([composite_cost(R[i]) for i in ids]))
        lines.append(f"| {eng} | {len(ids)} | {c_mean:.3f} | {d.mean():+.4f} | {heavy} | " + " | ".join(per_f) + " |")
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
