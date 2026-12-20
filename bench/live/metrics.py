"""Per-case metrics and hard validity checks for LiveBench.

Chỉ số (đơn vị chuẩn hóa theo chiều rộng vai GT `s`):
- REG  sai số trung bình giữa mốc engine dùng để đặt áo (vai trái/phải ảnh, giữa hông) và GT, theo `s`
- JIT  rung: RMS gia tốc khung-khung của sai số mốc, x100 (%s/khung^2), như Accel error của VIBE/SmoothNet
- COV  tỉ lệ vùng áo cũ (thân lộ ra) được áo ảo che (alpha > 0.5)
- SPILL tỉ lệ khối alpha của áo nằm ngoài vùng cho phép (thân + độ rộng + tay áo theo kiểu)
- FACE tỉ lệ mặt bị áo che; ARM tỉ lệ phần tay phải lộ (cẳng tay/bàn tay theo kiểu tay áo) bị che
- MISS tỉ lệ khung có người (đủ để thấy vai) mà không hiện áo; FP tỉ lệ khung không có người > 0.5 s mà vẫn hiện áo
- MS   thời gian xử lý mỗi khung của engine (p50/p95), không gồm detector
- CFL  (chẩn đoán, không vào C) độ chập chờn màu áo: trung bình |dL| độ sáng TB của áo giữa hai khung liền

Checker cứng: đúng shape/dtype, không đổi pixel khi không áp áo, không đổi pixel ngoài alpha, không
hiện áo khi người đã rời khung > 0.5 s, không ngoại lệ.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .engines import StepResult
from .synth import GTFrame

GRACE_S = 0.5
ANCHOR_KEYS = ("sh_l", "sh_r", "hip_c", "knee_c")


def composite_cost(row: dict[str, Any]) -> float:
    """Composite per-case cost (lower is better), used for win/tie/loss and heavy-loss tests."""
    m = row["metrics"]
    reg = m.get("REG")
    reg = 1.0 if reg is None else min(1.0, reg)
    jit = m.get("JIT") or 0.0
    miss = m.get("MISS") or 0.0
    fp = m.get("FP") or 0.0
    cost = reg + 0.03 * min(jit, 20.0) + miss + 2.0 * fp
    if not row.get("pseudo_gt"):
        cov = m.get("COV")
        cov = 0.0 if cov is None else cov
        cost += (1.0 - cov) + (m.get("SPILL") or 0.0) + 2.0 * (m.get("FACE") or 0.0) + 0.5 * (m.get("ARM") or 0.0)
    return float(cost)


class CaseMetrics:
    def __init__(self, category: str, fps: float, *, pseudo_gt: bool = False) -> None:
        self.category = category
        self.fps = fps
        self.pseudo_gt = pseudo_gt
        self.n = 0
        self.expected = 0
        self.missed = 0
        self.absent_after_grace = 0
        self.fp = 0
        self.last_expected_t: float | None = None
        self.cov: list[float] = []
        self.spill: list[float] = []
        self.face: list[float] = []
        self.arm: list[float] = []
        self.reg: list[float] = []
        self.err_seq: dict[str, list[tuple[int, np.ndarray]]] = {k: [] for k in ANCHOR_KEYS}
        self.ms: list[float] = []
        self.held = 0
        self.lum: dict[int, float] = {}

    @staticmethod
    def expected_frame(gt: GTFrame, width: int, height: int) -> bool:
        if not gt.present:
            return False
        margin = 0.04 * max(width, height)
        for name in ("left_shoulder", "right_shoulder"):
            x, y, _ = gt.joints[name]
            if not (-margin <= x < width + margin and -margin <= y < height + margin):
                return False
        nx, ny, _ = gt.joints["nose"]
        return -0.3 * height <= ny < height and -0.2 * width <= nx < 1.2 * width

    def add(self, idx: int, gt: GTFrame, res: StepResult, width: int, height: int) -> bool:
        """Accumulate one frame; return True when it is a false-positive frame (for the checker)."""
        self.n += 1
        self.ms.append(res.proc_ms)
        if res.held:
            self.held += 1
        exp = self.expected_frame(gt, width, height)
        fp_frame = False
        if exp:
            self.expected += 1
            self.last_expected_t = gt.t
            if not res.applied:
                self.missed += 1
        else:
            gone_long = self.last_expected_t is None or (gt.t - self.last_expected_t) > GRACE_S
            if gone_long:
                self.absent_after_grace += 1
                if res.applied:
                    self.fp += 1
                    fp_frame = True
        if not (exp and res.applied):
            return fp_frame
        self._add_quality(idx, gt, res)
        return fp_frame

    def _add_quality(self, idx: int, gt: GTFrame, res: StepResult) -> None:
        s = max(4.0, gt.scale_px)
        errs = []
        for k in ANCHOR_KEYS:
            if k in res.anchors and k in gt.anchors:
                if k == "knee_c" and self.category != "bottoms":
                    continue
                e = (np.asarray(res.anchors[k], dtype=np.float64) - np.asarray(gt.anchors[k], dtype=np.float64)) / s
                if np.all(np.isfinite(e)):
                    errs.append(float(np.linalg.norm(e)))
                    self.err_seq[k].append((idx, e))
        if errs:
            self.reg.append(float(np.mean(errs)))
        if res.alpha is None or res.roi is None:
            return
        x0, y0, x1, y1 = res.roi
        a = res.alpha
        sel = a > 0.5
        solid = a >= 0.95
        if int(np.count_nonzero(solid)) >= 32:
            gray = cv2.cvtColor(np.ascontiguousarray(res.out_bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY)
            self.lum[idx] = float(gray[solid].mean())
        if self.pseudo_gt:
            return
        masks = gt.masks
        cover = masks["cover"]
        cov_den = int(cv2.countNonZero(cover))
        if cov_den >= max(16, int(0.01 * s * s)):
            self.cov.append(int(np.count_nonzero(sel & (cover[y0:y1, x0:x1] > 0))) / cov_den)
        a_sum = float(a.sum())
        if a_sum > 1.0:
            outside = 1.0 - masks["allowed"][y0:y1, x0:x1].astype(np.float32)
            self.spill.append(float((a * outside).sum()) / a_sum)
        face = masks["face"]
        f_den = int(cv2.countNonZero(face))
        if f_den >= 16:
            self.face.append(int(np.count_nonzero(sel & (face[y0:y1, x0:x1] > 0))) / f_den)
        limb = masks["limb_req"]
        l_den = int(cv2.countNonZero(limb))
        if l_den >= max(16, int(0.005 * s * s)):
            self.arm.append(int(np.count_nonzero(sel & (limb[y0:y1, x0:x1] > 0))) / l_den)

    def _jitter(self) -> float | None:
        vals: list[float] = []
        for seq in self.err_seq.values():
            by_idx = {i: e for i, e in seq}
            acc = []
            for i, e in seq:
                if (i - 1) in by_idx and (i + 1) in by_idx:
                    a = by_idx[i + 1] - 2.0 * e + by_idx[i - 1]
                    acc.append(float(np.dot(a, a)))
            if acc:
                vals.append(math.sqrt(float(np.mean(acc))) * 100.0)
        return float(np.mean(vals)) if vals else None

    def finalize(self) -> dict[str, Any]:
        def mean(v: list[float]) -> float | None:
            return float(np.mean(v)) if v else None

        ms = np.asarray(self.ms, dtype=np.float64) if self.ms else np.zeros(1)
        dl = [abs(self.lum[i] - self.lum[i - 1]) for i in self.lum if (i - 1) in self.lum]
        return {
            "CFL": float(np.mean(dl)) if dl else None,
            "REG": mean(self.reg),
            "REG95": float(np.percentile(self.reg, 95)) if self.reg else None,
            "JIT": self._jitter(),
            "COV": mean(self.cov),
            "SPILL": mean(self.spill),
            "FACE": mean(self.face),
            "ARM": mean(self.arm),
            "MISS": (self.missed / self.expected) if self.expected else 0.0,
            "FP": (self.fp / self.absent_after_grace) if self.absent_after_grace else 0.0,
            "MS_P50": float(np.percentile(ms, 50)),
            "MS_P95": float(np.percentile(ms, 95)),
            "MS_MEAN": float(ms.mean()),
            "frames": self.n,
            "expected": self.expected,
            "held": self.held,
        }


class CaseChecker:
    def __init__(self) -> None:
        self.violations: dict[str, int] = {}
        self.first: dict[str, str] = {}

    def _flag(self, kind: str, detail: str) -> None:
        self.violations[kind] = self.violations.get(kind, 0) + 1
        self.first.setdefault(kind, detail)

    def add(self, idx: int, frame_bgr: np.ndarray, res: StepResult, fp_frame: bool) -> None:
        out = res.out_bgr
        if res.error:
            self._flag("exception", f"frame {idx}: {res.error}")
            return
        if not isinstance(out, np.ndarray) or out.shape != frame_bgr.shape or out.dtype != np.uint8:
            self._flag("bad_output", f"frame {idx}: {getattr(out, 'shape', None)} {getattr(out, 'dtype', None)}")
            return
        if not res.applied:
            if not np.array_equal(out, frame_bgr):
                self._flag("modified_when_not_applied", f"frame {idx}")
            return
        if fp_frame:
            self._flag("garment_without_person", f"frame {idx}")
        d = cv2.absdiff(out, frame_bgr).max(axis=2)
        if res.roi is not None and res.alpha is not None:
            x0, y0, x1, y1 = res.roi
            inside = d[y0:y1, x0:x1]
            if bool(np.any((inside > 2) & (res.alpha < 0.5 / 255.0))):
                self._flag("modified_outside_alpha", f"frame {idx}: inside roi")
            d = d.copy()
            d[y0:y1, x0:x1] = 0
            if bool(np.any(d > 2)):
                self._flag("modified_outside_alpha", f"frame {idx}: outside roi")

    def summary(self) -> dict[str, Any]:
        return {"valid": not self.violations, "violations": dict(self.violations), "first": dict(self.first)}
