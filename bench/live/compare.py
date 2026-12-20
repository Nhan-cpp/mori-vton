"""Paired comparison of LiveBench rows: per-family tables, win/tie/loss, heavy losses, bootstrap CI.

    python -m bench.live.compare --rows outputs/livebench/full/rows.jsonl --base v1_3d --cand v2_3d \
        --out outputs/livebench/full/report.md

Quy tắc (giống NestBench-4100, thua đậm = kém >= 2 bộ hoặc >= 8%):
- chi phí tổng hợp C mỗi ca (thấp hơn là tốt hơn), xem `metrics.composite_cost`;
- hòa khi |dC| < max(0.01, 2% C_base); thắng/thua theo dấu;
- **thua đậm** khi dC >= max(0.05, 8% C_base), hoặc ca của ứng viên không hợp lệ mà ca gốc hợp lệ,
  hoặc MISS/FP tăng >= 0.05, hoặc FACE tăng >= 0.02;
- "best" = chi phí nhỏ nhất của mọi engine có trong tệp rows (bảng đối chiếu kiểu landscape).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .cases import FAMILIES
from .metrics import composite_cost

METRIC_KEYS = ("REG", "JIT", "COV", "SPILL", "FACE", "ARM", "MISS", "FP", "CFL", "MS_P50", "MS_P95")


def load_rows(paths: list[Path]) -> dict[str, dict[str, dict[str, Any]]]:
    """-> {engine: {case_id: row}} (later files override earlier ones for the same engine+case)."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for p in paths:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["engine"]][r["id"]] = r
    return out


def tie_threshold(c_base: float) -> float:
    return max(0.01, 0.02 * c_base)


def heavy_threshold(c_base: float) -> float:
    return max(0.05, 0.08 * c_base)


def classify(base: dict[str, Any], cand: dict[str, Any]) -> tuple[str, list[str]]:
    """Return ('win'|'tie'|'loss'|'heavy', reasons)."""
    cb, cc = composite_cost(base), composite_cost(cand)
    reasons: list[str] = []
    bv, cv = base["check"]["valid"], cand["check"]["valid"]
    if bv and not cv:
        reasons.append("invalid:" + ",".join(cand["check"]["violations"]))
    mb, mc = base["metrics"], cand["metrics"]
    for key, thr in (("MISS", 0.05), ("FP", 0.05)):
        if (mc.get(key) or 0.0) - (mb.get(key) or 0.0) >= thr:
            reasons.append(f"{key}+{(mc.get(key) or 0) - (mb.get(key) or 0):.3f}")
    if (mc.get("FACE") or 0.0) - (mb.get("FACE") or 0.0) >= 0.02:
        reasons.append(f"FACE+{(mc.get('FACE') or 0) - (mb.get('FACE') or 0):.3f}")
    d = cc - cb
    if d >= heavy_threshold(cb):
        reasons.append(f"C+{d:.3f}")
    if reasons:
        return "heavy", reasons
    if abs(d) < tie_threshold(cb):
        return "tie", []
    return ("win" if d < 0 else "loss"), []


def _mean(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _boot_ci(deltas: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if len(deltas) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def summarize(rows: dict[str, dict[str, dict[str, Any]]], base: str, cand: str) -> dict[str, Any]:
    B, Cn = rows[base], rows[cand]
    common = sorted(set(B) & set(Cn))
    # ca chỉ được so cặp khi cùng tham số (băm) và cùng phiên bản định nghĩa ground truth
    hash_mismatch = [
        cid for cid in common
        if B[cid]["hash"] != Cn[cid]["hash"] or B[cid].get("gt_version") != Cn[cid].get("gt_version")
    ]
    common = [cid for cid in common if cid not in hash_mismatch]
    engines = sorted(rows)
    fam_stats: dict[str, dict[str, Any]] = {}
    heavy_list: list[dict[str, Any]] = []
    heavy_vs_best: list[dict[str, Any]] = []
    all_d: list[float] = []
    totals = defaultdict(int)
    for fam in list(FAMILIES) + ["__all__"]:
        ids = [cid for cid in common if fam == "__all__" or B[cid]["family"] == fam]
        if not ids:
            continue
        st: dict[str, Any] = {"n": len(ids), "win": 0, "tie": 0, "loss": 0, "heavy": 0}
        deltas = []
        for cid in ids:
            kind, reasons = classify(B[cid], Cn[cid])
            st[kind] += 1
            d = composite_cost(Cn[cid]) - composite_cost(B[cid])
            deltas.append(d)
            if fam != "__all__":
                totals[kind] += 1
                all_d.append(d)
                if kind == "heavy":
                    heavy_list.append({"id": cid, "family": fam, "split": B[cid]["split"], "C_base": composite_cost(B[cid]),
                                       "C_cand": composite_cost(Cn[cid]), "reasons": reasons})
                best_eng, best_row = min(((e, rows[e][cid]) for e in engines if cid in rows[e] and rows[e][cid]["hash"] == B[cid]["hash"]),
                                         key=lambda er: composite_cost(er[1]))
                cb = composite_cost(best_row)
                if composite_cost(Cn[cid]) - cb >= heavy_threshold(cb) and best_eng != cand:
                    heavy_vs_best.append({"id": cid, "family": fam, "best": best_eng, "C_best": cb, "C_cand": composite_cost(Cn[cid])})
        darr = np.asarray(deltas)
        st["dC_mean"] = float(darr.mean())
        st["dC_ci95"] = _boot_ci(darr)
        for eng, R in ((base, B), (cand, Cn)):
            st[eng] = {
                "C": _mean([composite_cost(R[cid]) for cid in ids]),
                "valid": sum(1 for cid in ids if R[cid]["check"]["valid"]),
                **{k: _mean([R[cid]["metrics"].get(k) for cid in ids]) for k in METRIC_KEYS},
            }
        fam_stats[fam] = st
    return {
        "base": base,
        "cand": cand,
        "engines": engines,
        "n_common": len(common),
        "hash_mismatch": hash_mismatch,
        "families": fam_stats,
        "heavy": heavy_list,
        "heavy_vs_best": heavy_vs_best,
        "by_split": _by_split(B, Cn, common),
    }


def _by_split(B: dict[str, Any], Cn: dict[str, Any], common: list[str]) -> dict[str, Any]:
    out = {}
    for sp in ("dev", "val", "holdout"):
        ids = [cid for cid in common if B[cid]["split"] == sp]
        if not ids:
            continue
        kinds = defaultdict(int)
        for cid in ids:
            kinds[classify(B[cid], Cn[cid])[0]] += 1
        d = np.asarray([composite_cost(Cn[cid]) - composite_cost(B[cid]) for cid in ids])
        out[sp] = {"n": len(ids), **kinds, "dC_mean": float(d.mean()), "dC_ci95": _boot_ci(d)}
    return out


def render_markdown(s: dict[str, Any]) -> str:
    base, cand = s["base"], s["cand"]
    L: list[str] = []
    L.append(f"# LiveBench: {cand} so với {base}\n")
    L.append(f"{s['n_common']} ca chung. Engine trong tệp: {', '.join(s['engines'])}.\n")
    if s["hash_mismatch"]:
        L.append(f"**{len(s['hash_mismatch'])} ca lệch băm hoặc lệch phiên bản ground truth bị loại.**\n")
    L.append("## Thắng / hòa / thua theo họ\n")
    L.append("| Họ | Ca | Thắng | Hòa | Thua | Thua đậm | C gốc | C mới | dC TB [CI95] |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for fam, st in s["families"].items():
        name = "**Toàn bộ**" if fam == "__all__" else fam
        lo, hi = st["dC_ci95"]
        L.append(
            f"| {name} | {st['n']} | {st['win']} | {st['tie']} | {st['loss']} | {st['heavy']} | {_fmt(st[base]['C'])} | "
            f"{_fmt(st[cand]['C'])} | {st['dC_mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] |"
        )
    L.append("\n## Chỉ số trung bình theo họ\n")
    L.append("| Họ | Engine | Hợp lệ | REG | JIT | COV | SPILL | FACE | ARM | MISS | FP | CFL | ms p50 | ms p95 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fam, st in s["families"].items():
        name = "**Toàn bộ**" if fam == "__all__" else fam
        for eng in (base, cand):
            m = st[eng]
            L.append(
                f"| {name} | {eng} | {m['valid']}/{st['n']} | {_fmt(m['REG'])} | {_fmt(m['JIT'], 2)} | {_fmt(m['COV'])} | {_fmt(m['SPILL'])} | "
                f"{_fmt(m['FACE'])} | {_fmt(m['ARM'])} | {_fmt(m['MISS'])} | {_fmt(m['FP'])} | {_fmt(m['CFL'], 2)} | "
                f"{_fmt(m['MS_P50'], 1)} | {_fmt(m['MS_P95'], 1)} |"
            )
    L.append("\n## Theo tập tách\n")
    L.append("| Tập | Ca | Thắng | Hòa | Thua | Thua đậm | dC TB [CI95] |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for sp, st in s["by_split"].items():
        lo, hi = st["dC_ci95"]
        L.append(f"| {sp} | {st['n']} | {st.get('win', 0)} | {st.get('tie', 0)} | {st.get('loss', 0)} | {st.get('heavy', 0)} | {st['dC_mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L.append(f"\n## Thua đậm so với {base} ({len(s['heavy'])} ca)\n")
    if s["heavy"]:
        L.append("| Ca | Họ | Tập | C gốc | C mới | Lý do |")
        L.append("|---|---|---|---:|---:|---|")
        for h in sorted(s["heavy"], key=lambda x: -(x["C_cand"] - x["C_base"]))[:200]:
            L.append(f"| {h['id']} | {h['family']} | {h['split']} | {h['C_base']:.3f} | {h['C_cand']:.3f} | {'; '.join(h['reasons'])} |")
    else:
        L.append("Không có ca nào.")
    L.append(f"\n## Thua đậm so với tốt nhất trong mọi engine ({len(s['heavy_vs_best'])} ca)\n")
    if s["heavy_vs_best"]:
        L.append("| Ca | Họ | Engine tốt nhất | C tốt nhất | C mới |")
        L.append("|---|---|---|---:|---:|")
        for h in sorted(s["heavy_vs_best"], key=lambda x: -(x["C_cand"] - x["C_best"]))[:200]:
            L.append(f"| {h['id']} | {h['family']} | {h['best']} | {h['C_best']:.3f} | {h['C_cand']:.3f} |")
    else:
        L.append("Không có ca nào.")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--base", default="v1_3d")
    ap.add_argument("--cand", default="v2_3d")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = load_rows(args.rows)
    s = summarize(rows, args.base, args.cand)
    md = render_markdown(s)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
