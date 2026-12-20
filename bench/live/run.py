"""Run LiveBench cases for one or more engines and write one JSONL row per case and engine.

    python -m bench.live.run --engines v1_3d,v2_3d --plan mini --workers 3 --out outputs/livebench/mini
    python -m bench.live.run --engines v1_3d,v2_3d --plan full --workers 3 --out outputs/livebench/full
    python -m bench.live.run --engines v2_3d --plan ids:xoay_than_0003 --dump-frames outputs/livebench/dbg

Mọi engine chạy cùng ca, cùng chuỗi khung và cùng quan sát detector trong cùng tiến trình (so cặp).
Ca được nhóm theo áo để mỗi tiến trình chỉ dựng UV atlas một lần cho mỗi áo.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cases import load_cases, make_plan
from .detector_sim import DetectorSim
from .engines import Engine, StepResult, make_engine
from .garments import load_garment
from .metrics import CaseChecker, CaseMetrics
from .synth import GT_VERSION, SyntheticScene

T_OFFSET = 1000.0

_ENGINES: dict[str, Engine] = {}


def _get_engine(name: str) -> Engine:
    eng = _ENGINES.get(name)
    if eng is None:
        eng = make_engine(name)
        _ENGINES[name] = eng
    return eng


def run_case(case: dict[str, Any], engine_names: list[str], dump_dir: Path | None = None) -> list[dict[str, Any]]:
    p = case["params"]
    real = p.get("kind") == "real_photo"
    if real:
        from .real_family import RealDetector, RealPhotoScene

        scene: Any = RealPhotoScene(case)
        detector: Any = RealDetector()
    else:
        scene = SyntheticScene(case)
        detector = DetectorSim(case)
    width, height = scene.width, scene.height
    garment = load_garment(p["garment_id"])
    category = p["category"]

    engines: list[Engine] = []
    states: list[tuple[CaseMetrics, CaseChecker]] = []
    errors: dict[str, str] = {}
    for name in engine_names:
        eng = _get_engine(name)
        try:
            eng.set_garment(garment, category, p["garment_id"])
            eng.reset()
        except Exception as exc:  # pragma: no cover - reported in the row
            errors[name] = f"set_garment: {exc!r}"
        engines.append(eng)
        states.append((CaseMetrics(category, scene.fps, pseudo_gt=real), CaseChecker()))

    t_case0 = time.perf_counter()
    try:
        for i in range(scene.frames):
            gt = scene.render(i)
            t_s = T_OFFSET + gt.t
            if real:
                obs = detector.observe(gt, width, height, int(round(t_s * 1000.0)))
            else:
                obs = detector.observe(gt, width, height)
            for k, eng in enumerate(engines):
                if eng.name in errors:
                    continue
                frame_in = gt.frame_bgr.copy()
                try:
                    res = eng.step(frame_in, obs, t_s)
                except Exception as exc:
                    res = StepResult(out_bgr=gt.frame_bgr, applied=False, detected=False, error=repr(exc))
                    errors.setdefault(eng.name, traceback.format_exc(limit=4))
                metrics, checker = states[k]
                fp_frame = metrics.add(i, gt, res, width, height)
                checker.add(i, gt.frame_bgr, res, fp_frame)
                if dump_dir is not None:
                    _dump(dump_dir, case["id"], eng.name, i, gt, res)
    finally:
        if real:
            detector.close()

    rows = []
    for k, eng in enumerate(engines):
        metrics, checker = states[k]
        chk = checker.summary()
        if eng.name in errors:
            chk["valid"] = False
            chk["violations"]["exception"] = chk["violations"].get("exception", 0) + 1
            chk["first"].setdefault("exception", errors[eng.name][-600:])
        rows.append(
            {
                "id": case["id"],
                "family": case["family"],
                "split": case["split"],
                "hash": case["hash"],
                "gt_version": GT_VERSION,
                "engine": eng.name,
                "category": category,
                "garment_id": p["garment_id"],
                "pseudo_gt": real,
                "width": width,
                "height": height,
                "metrics": metrics.finalize(),
                "check": chk,
                "case_wall_s": round(time.perf_counter() - t_case0, 3),
            }
        )
    return rows


def _dump(dump_dir: Path, case_id: str, engine: str, i: int, gt: Any, res: StepResult) -> None:
    d = dump_dir / case_id / engine.replace("+", "_").replace("=", "-").replace(",", "_")
    d.mkdir(parents=True, exist_ok=True)
    vis = res.out_bgr.copy()
    for k, (x, y) in gt.anchors.items():
        cv2.circle(vis, (int(round(x)), int(round(y))), 4, (0, 255, 0), -1)
    for k, (x, y) in res.anchors.items():
        cv2.circle(vis, (int(round(x)), int(round(y))), 4, (0, 0, 255), 1)
    if gt.masks:
        edge = cv2.morphologyEx(gt.masks["allowed"], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        vis[edge > 0] = (255, 255, 0)
        edge2 = cv2.morphologyEx(gt.masks["cover"], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        vis[edge2 > 0] = (0, 200, 255)
    cv2.imwrite(str(d / f"{i:03d}.png"), vis)


def _worker_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cv2.setNumThreads(1)


def _worker_run(args: tuple[list[dict[str, Any]], list[str]]) -> list[dict[str, Any]]:
    cases, engine_names = args
    out: list[dict[str, Any]] = []
    for case in cases:
        try:
            out.extend(run_case(case, engine_names))
        except Exception:
            tb = traceback.format_exc(limit=6)
            for name in engine_names:
                out.append({"id": case["id"], "family": case["family"], "split": case["split"], "hash": case["hash"],
                            "engine": name, "category": case["params"].get("category"), "pseudo_gt": case["params"].get("kind") == "real_photo",
                            "metrics": {}, "check": {"valid": False, "violations": {"harness_error": 1}, "first": {"harness_error": tb[-800:]}}})
    return out


def _chunks(cases: list[dict[str, Any]], n_chunks: int) -> list[list[dict[str, Any]]]:
    by_g: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_g.setdefault(c["params"]["garment_id"], []).append(c)
    groups = sorted(by_g.values(), key=len, reverse=True)
    # chia mỗi nhóm áo thành mảnh <= 40 ca để cân tải, vẫn giữ ca cùng áo đi liền nhau
    pieces: list[list[dict[str, Any]]] = []
    for g in groups:
        for i in range(0, len(g), 40):
            pieces.append(g[i : i + 40])
    pieces.sort(key=lambda x: -sum(c["params"]["frames"] for c in x))
    return pieces


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", default="v1_3d,v2_3d")
    ap.add_argument("--plan", default="mini")
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/livebench/run"))
    ap.add_argument("--dump-frames", type=Path, default=None, help="ghi ảnh từng khung (chỉ chạy 1 tiến trình)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    engine_names = [e.strip() for e in args.engines.split(",") if e.strip()]
    cases = make_plan(load_cases(), args.plan, per_family=args.per_family)
    if args.limit:
        cases = cases[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    meta = {
        "plan": args.plan,
        "engines": engine_names,
        "cases": len(cases),
        "frames": sum(c["params"]["frames"] for c in cases),
        "workers": args.workers,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(json.dumps(meta, ensure_ascii=False))
    t0 = time.perf_counter()
    done = 0
    with rows_path.open("w", encoding="utf-8", newline="\n") as fh:
        if args.workers <= 1 or args.dump_frames is not None:
            _worker_init()
            for case in sorted(cases, key=lambda c: c["params"]["garment_id"]):
                for row in run_case(case, engine_names, args.dump_frames):
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                done += 1
                if done % 20 == 0:
                    print(f"{done}/{len(cases)} cases {time.perf_counter() - t0:.0f}s", flush=True)
        else:
            ctx = mp.get_context("spawn")
            pieces = _chunks(cases, args.workers)
            with ctx.Pool(args.workers, initializer=_worker_init, maxtasksperchild=8) as pool:
                for rows in pool.imap_unordered(_worker_run, [(pc, engine_names) for pc in pieces]):
                    for row in rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += len(rows) // max(1, len(engine_names))
                    print(f"{done}/{len(cases)} cases {time.perf_counter() - t0:.0f}s", flush=True)
    meta["wall_s"] = round(time.perf_counter() - t0, 1)
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {rows_path} in {meta['wall_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
