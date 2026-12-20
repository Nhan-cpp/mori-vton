"""Engine adapters for LiveBench.

Mỗi adapter nhận khung BGR + quan sát detector (dict trung tính) và trả `StepResult`:
ảnh ghép, alpha của áo trong ROI, vị trí "niềm tin" của engine về các mốc cơ thể dùng để đặt áo
(vai trái/phải ảnh, giữa hông), thời gian xử lý.

- `v1_3d` / `v1_2d`: bản V1 đóng băng (`bench/live/frozen_v1`, commit 479b5cf, kiểm băm).
  V1 không trả alpha, nên alpha được dựng lại bằng hai lượt render cùng rig lên nền đen/trắng với
  tắt cân sáng (không tính vào thời gian đo).
- `v2_3d` / `v2_2d`: bản hiện tại trong `src/mori_vton/live_tryon` (API `process_frame`).
"""

from __future__ import annotations

import importlib
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass
class StepResult:
    out_bgr: np.ndarray
    applied: bool
    detected: bool
    alpha: np.ndarray | None = None  # float32 [0,1] trong ROI
    roi: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)
    proc_ms: float = 0.0
    held: bool = False
    error: str | None = None


class _SimTracker:
    """Fake tracker returning the pre-computed observation for the current frame."""

    def __init__(self, pose_cls: type) -> None:
        self.pose_cls = pose_cls
        self.next_obs: dict[str, Any] | None = None

    def detect_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> Any:
        obs = self.next_obs or {"detected": False, "frame_size": (frame_bgr.shape[1], frame_bgr.shape[0])}
        if not obs.get("detected"):
            return self.pose_cls(detected=False, frame_size=tuple(obs["frame_size"]), inference_ms=float(obs.get("inference_ms", 0.0)))
        return self.pose_cls(
            detected=True,
            landmarks=dict(obs["landmarks"]),
            landmarks_3d=dict(obs["landmarks_3d"]),
            world_landmarks=dict(obs["world_landmarks"]),
            confidences=dict(obs["confidences"]),
            frame_size=tuple(obs["frame_size"]),
            inference_ms=float(obs.get("inference_ms", 0.0)),
        )

    def close(self) -> None:
        pass


def _alpha_from_bw(black_out: np.ndarray, white_out: np.ndarray) -> np.ndarray:
    """alpha = 1 - (W - B)/255 for composites of the same layer over black (B) and white (W)."""
    diff = white_out.astype(np.int16) - black_out.astype(np.int16)
    a = 1.0 - diff.mean(axis=2).astype(np.float32) / 255.0
    return np.clip(a, 0.0, 1.0)


def _bbox_of_alpha(alpha_full: np.ndarray, thr: float = 1.0 / 255.0) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(alpha_full > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class Engine:
    name = "base"

    def set_garment(self, image: Image.Image, category: str, key: str) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, frame_bgr: np.ndarray, obs: dict[str, Any], t_s: float) -> StepResult:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------- V1 (frozen)


class V1Engine(Engine):
    def __init__(self, use_3d: bool = True) -> None:
        from .freeze_v1 import verify_frozen

        problems = verify_frozen()
        if problems:
            raise RuntimeError("frozen V1 mismatch: " + "; ".join(problems))
        self.cw = importlib.import_module("bench.live.frozen_v1.live_tryon.camera_worker")
        self.gm = importlib.import_module("bench.live.frozen_v1.live_tryon.garment_mesh")
        self.pt = importlib.import_module("bench.live.frozen_v1.live_tryon.pose_tracker")
        self.wp = importlib.import_module("bench.live.frozen_v1.live_tryon.warper")
        self.use_3d = use_3d
        self.name = "v1_3d" if use_3d else "v1_2d"
        self.tracker = _SimTracker(self.pt.PoseFrame)
        self.pipe = self.cw.LiveTryOnPipeline(auto_download_pose_model=False, tracker=self.tracker, use_3d=use_3d)
        self._captured: dict[str, Any] | None = None
        self._category = "tops"
        self._bw_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        if use_3d:
            renderer = self.pipe._gl_renderer
            self._orig_render = renderer.render_and_composite

            def _capturing_render(frame_bgr, garment, rig, adjustments=None):
                out = self._orig_render(frame_bgr, garment, rig, adjustments)
                self._captured = {"garment": garment, "rig": rig, "adj": adjustments, "applied": out[2]}
                return out

            renderer.render_and_composite = _capturing_render
        else:
            self._orig_warp = self.wp.warp_and_blend_garment

            def _capturing_warp(frame_bgr, garment, pose, adjustments=None):
                out = self._orig_warp(frame_bgr, garment, pose, adjustments)
                self._captured = {"garment": garment, "pose": pose, "adj": adjustments, "applied": out[2]}
                return out

            self.cw.warp_and_blend_garment = _capturing_warp

    def _bw(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if shape not in self._bw_cache:
            h, w = shape
            self._bw_cache = {shape: (np.zeros((h, w, 3), np.uint8), np.full((h, w, 3), 255, np.uint8))}
        return self._bw_cache[shape]

    def set_garment(self, image: Image.Image, category: str, key: str) -> None:
        self._category = category
        self.pipe.set_garment(image, category=category, cache_key=key)

    def reset(self) -> None:
        self.pipe.reset_smoothing()

    def _anchors_3d(self, rig: Any) -> dict[str, tuple[float, float]]:
        """Body landmarks V1's torso bone believes in, minus V1's deliberate yaw shift of the garment.

        Cùng định nghĩa với `BodyRig3D.anchors` của V2: vai = trung điểm vai -/+ nửa chiều rộng vai
        thật theo trục phải của thân; hông = trung điểm vai + trục xuống x chiều dài thân.
        """
        m = rig.bone_matrices[0].astype(np.float64)
        o, ax, ay = m[:3, 3], m[:3, 0], m[:3, 1]
        body_w = float(np.linalg.norm(ax))
        u_right = ax / max(body_w, 1e-9)
        shift = u_right * (math.sin(math.radians(float(rig.yaw_deg))) * 0.08 * body_w)
        sh_mid = o + 0.10 * ay - shift
        half = ax * (0.5 / 1.38)
        hip = sh_mid + ay * (1.0 if self._category == "bottoms" else 1.0 / 1.16)
        return {
            "sh_l": (float((sh_mid - half)[0]), float((sh_mid - half)[1])),
            "sh_r": (float((sh_mid + half)[0]), float((sh_mid + half)[1])),
            "hip_c": (float(hip[0]), float(hip[1])),
        }

    def _anchors_2d(self, pose: Any) -> dict[str, tuple[float, float]]:
        lms, confs = pose.landmarks, pose.confidences
        sh_l, sh_r, _ = self.wp._pair_lr(lms, confs, "left_shoulder", "right_shoulder", min_conf=0.28)
        hip_l, hip_r, _ = self.wp._pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.25)
        out: dict[str, tuple[float, float]] = {}
        if self._category == "bottoms":
            hip_l2, hip_r2, _ = self.wp._pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.28)
            if hip_l2 is not None and hip_r2 is not None:
                hm = 0.5 * (hip_l2 + hip_r2)
                out["hip_c"] = (float(hm[0]), float(hm[1]))
            kn_l, kn_r, _ = self.wp._pair_lr(lms, confs, "left_knee", "right_knee", min_conf=0.25)
            if kn_l is not None and kn_r is not None:
                km = 0.5 * (kn_l + kn_r)
                out["knee_c"] = (float(km[0]), float(km[1]))
            return out
        if sh_l is None or sh_r is None:
            return out
        out["sh_l"] = (float(sh_l[0]), float(sh_l[1]))
        out["sh_r"] = (float(sh_r[0]), float(sh_r[1]))
        sh_mid = 0.5 * (sh_l + sh_r)
        sh_vec = sh_r - sh_l
        sh_dist = float(np.linalg.norm(sh_vec))
        u_right = sh_vec / max(sh_dist, 1e-6)
        u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)
        if u_down[1] < 0:
            u_down = -u_down
        if hip_l is not None and hip_r is not None:
            hm = 0.5 * (hip_l + hip_r)
            tv = hm - sh_mid
            th = float(np.linalg.norm(tv))
            if th > sh_dist * 0.55:
                out["hip_c"] = (float(hm[0]), float(hm[1]))
                return out
        hc = sh_mid + u_down * (sh_dist * 1.38)
        out["hip_c"] = (float(hc[0]), float(hc[1]))
        return out

    def step(self, frame_bgr: np.ndarray, obs: dict[str, Any], t_s: float) -> StepResult:
        self.tracker.next_obs = obs
        self._captured = None
        t0 = time.perf_counter()
        out, _pose_ms, _r_ms, applied, detected = self.pipe.process_bgr(frame_bgr, timestamp_s=t_s)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        res = StepResult(out_bgr=out, applied=bool(applied), detected=bool(detected), proc_ms=proc_ms)
        cap = self._captured
        if cap is None:
            return res
        h, w = frame_bgr.shape[:2]
        black, white = self._bw((h, w))
        adj = cap["adj"]
        if self.use_3d:
            adj_off = replace(adj, enable_lighting_match=False, show_wireframe=False) if adj is not None else self.gm.Live3DAdjustments(enable_lighting_match=False)
            res.anchors = self._anchors_3d(cap["rig"])
            if applied:
                b_out, _, ok_b = self._orig_render(black, cap["garment"], cap["rig"], adj_off)
                w_out, _, ok_w = self._orig_render(white, cap["garment"], cap["rig"], adj_off)
                if ok_b and ok_w:
                    self._set_alpha(res, b_out, w_out)
        else:
            adj_off = replace(adj, enable_lighting_match=False) if adj is not None else self.wp.LiveAdjustments(enable_lighting_match=False)
            res.anchors = self._anchors_2d(cap["pose"])
            if applied:
                b_out, _, ok_b = self._orig_warp(black, cap["garment"], cap["pose"], adj_off)
                w_out, _, ok_w = self._orig_warp(white, cap["garment"], cap["pose"], adj_off)
                if ok_b and ok_w:
                    self._set_alpha(res, b_out, w_out)
        return res

    @staticmethod
    def _set_alpha(res: StepResult, b_out: np.ndarray, w_out: np.ndarray) -> None:
        a_full = _alpha_from_bw(b_out, w_out)
        bb = _bbox_of_alpha(a_full)
        if bb is None:
            return
        x0, y0, x1, y1 = bb
        res.roi = bb
        res.alpha = np.ascontiguousarray(a_full[y0:y1, x0:x1])

    def close(self) -> None:
        if not self.use_3d:
            self.cw.warp_and_blend_garment = self._orig_warp
        self.pipe.close()


# ----------------------------------------------------------------------------- V2 (current source)


class V2Engine(Engine):
    def __init__(self, use_3d: bool = True, **config: Any) -> None:
        lt = importlib.import_module("mori_vton.live_tryon")
        self.lt = lt
        self.use_3d = use_3d
        self.name = ("v2_3d" if use_3d else "v2_2d") + ("" if not config else "+" + "&".join(f"{k}={v}" for k, v in sorted(config.items())))
        self.tracker = _SimTracker(lt.PoseFrame)
        cfg = lt.LiveConfig(**config) if config else None
        self.pipe = lt.LiveTryOnPipeline(auto_download_pose_model=False, tracker=self.tracker, use_3d=use_3d, config=cfg)

    def set_garment(self, image: Image.Image, category: str, key: str) -> None:
        self.pipe.set_garment(image, category=category, cache_key=key)

    def reset(self) -> None:
        self.pipe.reset_smoothing()

    def step(self, frame_bgr: np.ndarray, obs: dict[str, Any], t_s: float) -> StepResult:
        self.tracker.next_obs = obs
        t0 = time.perf_counter()
        r = self.pipe.process_frame(frame_bgr, timestamp_s=t_s)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return StepResult(
            out_bgr=r.out_bgr,
            applied=bool(r.applied),
            detected=bool(r.pose_detected),
            alpha=r.alpha,
            roi=r.roi,
            anchors=dict(r.anchors or {}),
            proc_ms=proc_ms,
            held=bool(r.held),
        )

    def close(self) -> None:
        self.pipe.close()


def make_engine(name: str) -> Engine:
    """`v1_3d`, `v1_2d`, `v2_3d`, `v2_2d`, or `v2_3d+key=value&key2=value2` (V2 LiveConfig overrides)."""
    base, _, opts = name.partition("+")
    config: dict[str, Any] = {}
    if opts:
        for kv in opts.split("&"):
            k, _, v = kv.partition("=")
            config[k] = _parse_value(v)
    if base == "v1_3d":
        return V1Engine(use_3d=True)
    if base == "v1_2d":
        return V1Engine(use_3d=False)
    if base == "v2_3d":
        return V2Engine(use_3d=True, **config)
    if base == "v2_2d":
        return V2Engine(use_3d=False, **config)
    raise ValueError(f"unknown engine {name!r}")


def _parse_value(v: str) -> Any:
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v
