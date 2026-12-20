"""Unit tests for the V2 live try-on improvements (filter, occlusion, hold, compositing, prep fixes)."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mori_vton.live_tryon import (  # noqa: E402
    BodyProportionMemory,
    LimbSegment,
    LiveConfig,
    LiveTryOnPipeline,
    PoseFrame,
    RobustFilterConfig,
    RobustPoseFilter,
    ScaledOneEuro,
    carve_alpha,
    estimate_body_rig_3d,
    limb_segments,
    prepare_flatlay_garment,
)
from mori_vton.live_tryon.gl_renderer import composite_bgr_alpha  # noqa: E402
from mori_vton.live_tryon.occlusion import refine_limb_mask  # noqa: E402

FPS = 30.0


def _skeleton(cx: float = 320.0, sh_y: float = 150.0, s: float = 160.0) -> dict[str, tuple[float, float, float]]:
    """Frontal MediaPipe-convention skeleton (left_* on the image RIGHT), z in px relative to hips."""
    return {
        "nose": (cx, sh_y - 0.75 * s, -0.3 * s),
        "left_shoulder": (cx + 0.5 * s, sh_y, 0.0),
        "right_shoulder": (cx - 0.5 * s, sh_y, 0.0),
        "left_elbow": (cx + 0.62 * s, sh_y + 0.85 * s, 0.0),
        "right_elbow": (cx - 0.62 * s, sh_y + 0.85 * s, 0.0),
        "left_wrist": (cx + 0.70 * s, sh_y + 1.60 * s, 0.0),
        "right_wrist": (cx - 0.70 * s, sh_y + 1.60 * s, 0.0),
        "left_index": (cx + 0.74 * s, sh_y + 1.88 * s, 0.0),
        "right_index": (cx - 0.74 * s, sh_y + 1.88 * s, 0.0),
        "left_hip": (cx + 0.38 * s, sh_y + 1.40 * s, 0.0),
        "right_hip": (cx - 0.38 * s, sh_y + 1.40 * s, 0.0),
    }


def _pose_from(pts: dict[str, tuple[float, float, float]], w: int = 640, h: int = 480, conf: float = 0.95) -> PoseFrame:
    return PoseFrame(
        detected=True,
        landmarks={k: (v[0], v[1]) for k, v in pts.items()},
        landmarks_3d=dict(pts),
        confidences={k: conf for k in pts},
        frame_size=(w, h),
        inference_ms=10.0,
    )


class TestRobustPoseFilter(unittest.TestCase):
    def _run(self, flt: RobustPoseFilter, frames: list[dict[str, tuple[float, float, float]]], t0: float = 10.0):
        outs = []
        for i, pts in enumerate(frames):
            out, _conf, _sw = flt.update(pts, {k: 0.95 for k in pts}, t0 + i / FPS)
            outs.append(out)
        return outs

    def test_single_joint_spike_is_rejected_then_reacquired(self):
        base = _skeleton()
        frames = [base] * 15
        spike = dict(base)
        x, y, z = base["left_wrist"]
        spike["left_wrist"] = (x + 90.0, y - 60.0, z)  # ~0.68 vai, chỉ cổ tay trái
        outs = self._run(RobustPoseFilter(), frames + [spike] + [base] * 3)
        wx = outs[15]["left_wrist"][0]
        self.assertLess(abs(wx - x), 5.0, "điểm văng một khung phải bị chặn")
        # Nếu cổ tay thật sự ở chỗ mới (kéo dài > max_rejects khung) thì bộ lọc phải bám theo
        flt = RobustPoseFilter()
        outs2 = self._run(flt, frames + [spike] * 8)
        self.assertGreater(outs2[-1]["left_wrist"][0], x + 60.0)

    def test_whole_body_translation_is_not_rejected(self):
        base = _skeleton()
        moved = {k: (v[0] + 70.0, v[1], v[2]) for k, v in base.items()}  # cả người dịch 0.44 vai
        outs = self._run(RobustPoseFilter(), [base] * 15 + [moved] * 3)
        self.assertGreater(outs[-1]["left_shoulder"][0] - base["left_shoulder"][0], 40.0)

    def test_arm_label_swap_is_repaired(self):
        base = _skeleton()
        swapped = dict(base)
        for a, b in (("left_elbow", "right_elbow"), ("left_wrist", "right_wrist"), ("left_index", "right_index")):
            swapped[a], swapped[b] = base[b], base[a]
        flt = RobustPoseFilter()
        outs = self._run(flt, [base] * 15 + [swapped] * 3)
        self.assertGreater(outs[-1]["left_wrist"][0], 400.0, "cổ tay trái (bên phải ảnh) không được nhảy sang trái")
        self.assertGreaterEqual(flt.swaps_repaired, 1)

    def test_scale_invariant_smoothing(self):
        """Same motion in shoulder-width units gives the same normalised output at two body sizes."""
        res = []
        for s in (80.0, 320.0):
            rng = np.random.default_rng(3)
            flt = RobustPoseFilter(RobustFilterConfig(scale_filter=False))
            traj = []
            for i in range(60):
                t = 5.0 + i / FPS
                dx = 0.6 * math.sin(2 * math.pi * 0.8 * t) + rng.normal(0, 0.01)
                pts = _skeleton(cx=320.0 + dx * s, s=s)
                out, _, _ = flt.update(pts, {k: 0.95 for k in pts}, t)
                traj.append((out["left_shoulder"][0] - 320.0 - 0.5 * s) / s)
            res.append(np.asarray(traj))
        np.testing.assert_allclose(res[0], res[1], atol=2e-3)

    def test_scale_filter_reduces_width_breathing(self):
        rng = np.random.default_rng(7)
        widths = {}
        for flag in (False, True):
            flt = RobustPoseFilter(RobustFilterConfig(scale_filter=flag))
            w = []
            for i in range(90):
                pts = _skeleton()
                pts = {k: (v[0] + rng.normal(0, 3.0), v[1] + rng.normal(0, 3.0), v[2]) for k, v in pts.items()}
                out, _, _ = flt.update(pts, {k: 0.95 for k in pts}, 1.0 + i / FPS)
                w.append(out["left_shoulder"][0] - out["right_shoulder"][0])
            widths[flag] = float(np.std(w[20:]))
        self.assertLess(widths[True], widths[False])

    def test_glide_after_gap(self):
        f_glide = ScaledOneEuro(glide_after_gap=True)
        f_snap = ScaledOneEuro(glide_after_gap=False)
        for i in range(20):
            f_glide(100.0, i / FPS, 160.0)
            f_snap(100.0, i / FPS, 160.0)
        t = 20 / FPS + 6 / FPS  # rớt 5 khung rồi người đã ở vị trí mới
        g = f_glide(200.0, t, 160.0)
        sn = f_snap(200.0, t, 160.0)
        self.assertGreater(g, 100.0)
        self.assertLess(g, sn, "sau khoảng rớt khung, áo phải lướt dần thay vì nhảy cóc")


class TestBodyProportionMemory(unittest.TestCase):
    def test_learned_torso_ratio_drives_closeup_extrapolation(self):
        mem = BodyProportionMemory()
        full = _skeleton(sh_y=100.0, s=150.0)
        # thân dài 1.25 vai (khác hằng số 1.44 của V1)
        full["left_hip"] = (320.0 + 0.38 * 150.0, 100.0 + 1.25 * 150.0, 0.0)
        full["right_hip"] = (320.0 - 0.38 * 150.0, 100.0 + 1.25 * 150.0, 0.0)
        for _ in range(10):
            rig = estimate_body_rig_3d(_pose_from(full), memory=mem)
            self.assertIsNotNone(rig)
        self.assertTrue(mem.ready)
        self.assertAlmostEqual(mem.torso_ratio, 1.25, delta=0.02)
        close = {k: v for k, v in full.items() if "hip" not in k}
        rig_mem = estimate_body_rig_3d(_pose_from(close), memory=mem)
        rig_v1 = estimate_body_rig_3d(_pose_from(close))
        assert rig_mem is not None and rig_v1 is not None
        self.assertTrue(rig_mem.hips_estimated)
        hip_y_mem = rig_mem.anchors["hip_c"][1] - 100.0
        hip_y_v1 = rig_v1.anchors["hip_c"][1] - 100.0
        self.assertAlmostEqual(hip_y_mem / 150.0, 1.25, delta=0.03)
        self.assertAlmostEqual(hip_y_v1 / 150.0, 1.44, delta=0.03)

    def test_default_rig_matches_v1_constants(self):
        """Without V2 options the rig keeps V1 geometry: anchors on the shoulders, hips from landmarks."""
        pts = _skeleton()
        rig = estimate_body_rig_3d(_pose_from(pts))
        assert rig is not None and rig.anchors is not None
        self.assertAlmostEqual(rig.anchors["sh_l"][0], pts["right_shoulder"][0], delta=1.0)
        self.assertAlmostEqual(rig.anchors["sh_r"][0], pts["left_shoulder"][0], delta=1.0)
        self.assertAlmostEqual(rig.anchors["hip_c"][1], pts["left_hip"][1], delta=1.0)


class TestLimbOcclusion(unittest.TestCase):
    def test_segments_follow_sleeve_type(self):
        pose = _pose_from(_skeleton())
        kinds = lambda sl, cat="tops": sorted(sg.kind for sg in limb_segments(pose, shoulder_width_px=160, sleeve_type=sl, category=cat))  # noqa: E731
        self.assertEqual(kinds("short"), ["fore", "fore", "hand", "hand"])
        self.assertEqual(kinds("long"), ["hand", "hand"])
        self.assertEqual(kinds("none"), ["fore", "fore", "hand", "hand", "upper", "upper"])
        self.assertEqual(kinds("none", "bottoms"), kinds("none"))

    def test_hand_behind_back_inside_torso_is_not_carved(self):
        pts = _skeleton()
        s = 160.0
        # cổ tay trái vòng ra sau lưng: nằm trong bề ngang thân, sâu hơn vai 0.4 vai
        pts["left_wrist"] = (330.0, 330.0, 0.4 * s)
        pts["left_index"] = (320.0, 350.0, 0.4 * s)
        pts["left_elbow"] = (400.0, 280.0, 0.3 * s)
        spine = ((320.0, 150.0), (320.0, 374.0))
        segs = limb_segments(_pose_from(pts), shoulder_width_px=s, sleeve_type="short", category="tops", spine=spine)
        left = [sg for sg in segs if sg.a[0] > 300 and sg.kind in ("fore", "hand") and sg.a[1] > 270]
        self.assertEqual(left, [])
        # ...nhưng cùng độ sâu đó mà tay buông NGOÀI thân thì vẫn nhìn thấy -> vẫn khoét
        pts2 = _skeleton()
        pts2["left_wrist"] = (pts2["left_wrist"][0], pts2["left_wrist"][1], 0.4 * s)
        pts2["left_index"] = (pts2["left_index"][0], pts2["left_index"][1], 0.4 * s)
        segs2 = limb_segments(_pose_from(pts2), shoulder_width_px=s, sleeve_type="short", category="tops", spine=spine)
        self.assertTrue(any(sg.kind == "hand" and sg.a[0] > 400 for sg in segs2))

    def test_off_frame_wrist_extends_forearm(self):
        pts = _skeleton(sh_y=250.0)  # cổ tay ở y = 506 > 480 (ngoài khung)
        pose = _pose_from(pts)
        for k in ("left_wrist", "right_wrist", "left_index", "right_index"):
            pose.confidences[k] = 0.08
        segs = limb_segments(pose, shoulder_width_px=160, sleeve_type="short", category="tops")
        self.assertEqual(sorted(sg.kind for sg in segs), ["fore", "fore"])

    def test_carve_alpha_float_and_uint8_agree(self):
        seg = LimbSegment((50.0, 20.0), (50.0, 80.0), 10.0, "fore", round_a=True)
        a_f = carve_alpha(np.ones((100, 100), np.float32), (0, 0), [seg])
        a_u = carve_alpha(np.full((100, 100), 255, np.uint8), (0, 0), [seg])
        self.assertEqual(float(a_f[50, 50]), 0.0)
        self.assertEqual(float(a_f[50, 5]), 1.0)
        np.testing.assert_allclose(a_f, a_u.astype(np.float32) / 255.0, atol=1.5 / 255.0)
        # ROI origin is respected
        a_o = carve_alpha(np.ones((100, 100), np.float32), (40, 0), [seg])
        self.assertEqual(float(a_o[50, 10]), 0.0)

    def test_guided_refinement_snaps_to_arm_edge(self):
        img = np.full((120, 120, 3), 60, np.uint8)
        img[:, 50:70] = (200, 170, 150)  # cánh tay thật rộng 20 px
        coarse = np.zeros((120, 120), np.uint8)
        coarse[:, 44:76] = 255  # ống thô rộng 32 px (lệch 6 px mỗi bên)
        ref = refine_limb_mask(coarse, img, radius=8)
        # dải lệch ngoài mép tay thật bị kéo xuống rõ rệt, lõi tay giữ gần như nguyên, xa ống luôn bằng 0
        self.assertLess(float(ref[:, 44:50].mean()), 0.85 * 255.0)
        self.assertLess(float(ref[:, 70:76].mean()), 0.85 * 255.0)
        self.assertGreater(float(ref[:, 55:65].mean()), 0.90 * 255.0)
        self.assertEqual(int(ref[:, :30].max()), 0)
        self.assertEqual(int(ref[:, 95:].max()), 0)


class TestCompositing(unittest.TestCase):
    def test_alpha_zero_keeps_frame_and_premultiplied_edges_do_not_darken(self):
        frame = np.full((40, 40, 3), 250, np.uint8)
        color = np.full((40, 40, 3), 250, np.uint8)  # áo trắng trên nền trắng
        alpha = np.zeros((40, 40), np.uint8)
        alpha[10:30, 10:30] = 255
        out, a = composite_bgr_alpha(frame, (0, 0, 40, 40), color, alpha, soften=True, premultiplied=True)
        self.assertTrue(np.array_equal(out[:5], frame[:5]))
        self.assertGreaterEqual(int(out.min()), 249, "biên áo không được viền tối")
        legacy, _ = composite_bgr_alpha(frame, (0, 0, 40, 40), np.zeros_like(color) + 250, alpha, soften=True, premultiplied=False)
        self.assertGreaterEqual(int(legacy.min()), 249)
        self.assertEqual(float(a[20, 20]), 1.0)
        self.assertEqual(float(a[0, 0]), 0.0)

    def test_fade_and_carve(self):
        frame = np.zeros((20, 20, 3), np.uint8)
        color = np.full((20, 20, 3), 200, np.uint8)
        alpha = np.full((20, 20), 255, np.uint8)
        out, a = composite_bgr_alpha(frame, (0, 0, 20, 20), color, alpha, soften=False, fade=0.5)
        self.assertAlmostEqual(float(a[5, 5]), 0.5, delta=0.01)
        self.assertAlmostEqual(int(out[5, 5, 0]), 100, delta=1)
        keep = np.full((20, 20), 255, np.uint8)
        keep[:, :10] = 0
        out2, a2 = composite_bgr_alpha(frame, (0, 0, 20, 20), color, alpha, soften=False, carve=lambda k: keep)
        self.assertEqual(int(out2[5, 2, 0]), 0)
        self.assertEqual(float(a2[5, 2]), 0.0)
        self.assertEqual(int(out2[5, 15, 0]), 200)


class TestGarmentPrepFixes(unittest.TestCase):
    def test_sleeveless_full_span_top_is_not_long_sleeved(self):
        img = Image.new("RGB", (400, 480), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([100, 60, 300, 420], fill=(200, 60, 120))
        d.polygon([(100, 60), (128, 60), (112, 150), (100, 160)], fill=(250, 250, 250))
        d.polygon([(300, 60), (272, 60), (288, 150), (300, 160)], fill=(250, 250, 250))
        d.ellipse([160, 42, 240, 96], fill=(250, 250, 250))
        prep = prepare_flatlay_garment(img, category="tops")
        self.assertEqual(prep.sleeve_type, "none")
        self.assertFalse(prep.has_sleeves)

    def test_long_sleeve_dress_is_long(self):
        img = Image.new("RGB", (400, 640), (250, 250, 250))
        d = ImageDraw.Draw(img)
        fill = (40, 120, 70)
        d.polygon([(110, 60), (290, 60), (300, 300), (345, 600), (55, 600), (100, 300)], fill=fill)
        d.polygon([(100, 65), (20, 150), (8, 410), (48, 415), (78, 230), (105, 175)], fill=fill)
        d.polygon([(300, 65), (380, 150), (392, 410), (352, 415), (322, 230), (295, 175)], fill=fill)
        d.ellipse([160, 42, 240, 96], fill=(250, 250, 250))
        self.assertEqual(prepare_flatlay_garment(img, category="one-pieces").sleeve_type, "long")


class TestPipelineV2(unittest.TestCase):
    class _Tracker:
        def __init__(self) -> None:
            self.next: PoseFrame | None = None

        def detect_bgr(self, frame_bgr, timestamp_ms=None):
            return self.next if self.next is not None else PoseFrame(detected=False, frame_size=(frame_bgr.shape[1], frame_bgr.shape[0]))

        def close(self) -> None:
            pass

    @staticmethod
    def _shirt() -> Image.Image:
        img = Image.new("RGB", (400, 480), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([100, 60, 300, 420], fill=(30, 40, 90))
        d.polygon([(100, 65), (30, 140), (65, 210), (105, 170)], fill=(30, 40, 90))
        d.polygon([(300, 65), (370, 140), (335, 210), (295, 170)], fill=(30, 40, 90))
        d.ellipse([160, 42, 240, 96], fill=(250, 250, 250))
        return img

    def _pipe(self, use_3d: bool, config: LiveConfig | None = None):
        tr = self._Tracker()
        pipe = LiveTryOnPipeline(auto_download_pose_model=False, tracker=tr, use_3d=use_3d, config=config)
        pipe.set_garment(self._shirt(), category="tops", cache_key="v2-test-shirt")
        return pipe, tr

    def _check_hold_and_alpha(self, use_3d: bool) -> None:
        pipe, tr = self._pipe(use_3d)
        try:
            frame = np.full((480, 640, 3), 200, np.uint8)
            pose = _pose_from(_skeleton())
            for i in range(5):
                tr.next = pose
                r = pipe.process_frame(frame, timestamp_s=1.0 + i / FPS)
            self.assertTrue(r.applied)
            self.assertIsNotNone(r.alpha)
            x0, y0, x1, y1 = r.roi
            outside = np.ones(frame.shape[:2], bool)
            outside[y0:y1, x0:x1] = r.alpha <= 0.0
            self.assertTrue(np.array_equal(r.out_bgr[outside], frame[outside]), "không được đổi pixel ngoài alpha")
            self.assertIn("sh_l", r.anchors)
            # bàn tay (đã khoét) giữ đúng ảnh camera dù nằm trên vùng áo
            wx, wy, _ = _skeleton()["left_wrist"]
            self.assertTrue(np.array_equal(r.out_bgr[int(wy) + 5, int(wx)], frame[int(wy) + 5, int(wx)]))
            tr.next = None  # detector rớt khung
            r_hold = pipe.process_frame(frame, timestamp_s=1.0 + 5 / FPS)
            self.assertTrue(r_hold.applied)
            self.assertTrue(r_hold.held)
            r_gone = pipe.process_frame(frame, timestamp_s=1.0 + 5 / FPS + 0.5)
            self.assertFalse(r_gone.applied)
            self.assertTrue(np.array_equal(r_gone.out_bgr, frame))
        finally:
            pipe.close()

    def test_2d_pipeline_alpha_hold_and_occlusion(self):
        self._check_hold_and_alpha(use_3d=False)

    def test_3d_pipeline_alpha_hold_and_occlusion(self):
        try:
            import moderngl  # noqa: F401
        except ImportError:
            self.skipTest("Chưa cài moderngl")
        self._check_hold_and_alpha(use_3d=True)

    def test_switching_garment_drops_held_garment(self):
        pipe, tr = self._pipe(use_3d=False)
        try:
            frame = np.full((480, 640, 3), 200, np.uint8)
            tr.next = _pose_from(_skeleton())
            pipe.process_frame(frame, timestamp_s=1.0)
            pipe.set_garment(None)
            tr.next = None
            self.assertFalse(pipe.process_frame(frame, timestamp_s=1.0 + 1 / FPS).applied)
        finally:
            pipe.close()

    def test_legacy_config_has_no_v2_behaviour(self):
        cfg = LiveConfig.legacy()
        self.assertFalse(cfg.robust_filter or cfg.limb_occlusion or cfg.bottoms_2d or cfg.proportion_memory)
        self.assertEqual(cfg.hold_seconds, 0.0)
        pipe, tr = self._pipe(use_3d=False, config=cfg)
        try:
            frame = np.full((480, 640, 3), 200, np.uint8)
            tr.next = _pose_from(_skeleton())
            pipe.process_frame(frame, timestamp_s=1.0)
            tr.next = None
            self.assertFalse(pipe.process_frame(frame, timestamp_s=1.0 + 1 / FPS).applied)
        finally:
            pipe.close()


class TestImportCost(unittest.TestCase):
    def test_live_module_does_not_import_torch(self):
        code = "import sys; sys.path.insert(0, r'%s'); import mori_vton.live_tryon; print('torch' in sys.modules)" % SRC_DIR
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False")


if __name__ == "__main__":
    unittest.main()
