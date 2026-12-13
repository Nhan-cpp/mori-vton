"""Unit tests for the real-time Camera Live Virtual Try-On module (`mori_vton.live_tryon`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mori_vton.live_tryon import (
    Live3DAdjustments,
    LiveAdjustments,
    LiveTryOnPipeline,
    MediaPipePoseTracker,
    ModernGLGarmentRenderer,
    OneEuroFilter1D,
    PoseFrame,
    PoseLandmarkSmoother,
    PreparedGarment3D,
    build_bottoms_garment_mesh_3d,
    build_neck_occluder_mesh,
    build_top_garment_mesh_3d,
    build_uv_texture_atlas,
    estimate_body_rig_3d,
    extract_flatlay_rgba,
    prepare_flatlay_garment,
    resolve_pose_landmarker_model,
    skin_garment_mesh_3d,
    warp_and_blend_garment,
)


def _make_synthetic_tshirt(bg_rgb=(250, 250, 250), shirt_rgb=(25, 25, 30), with_white_logo=True) -> Image.Image:
    img = Image.new("RGB", (400, 480), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Torso rectangle
    draw.rectangle([100, 60, 300, 420], fill=shirt_rgb)
    # Left and right short sleeves
    draw.polygon([(100, 65), (30, 140), (65, 210), (105, 170)], fill=shirt_rgb)
    draw.polygon([(300, 65), (370, 140), (335, 210), (295, 170)], fill=shirt_rgb)
    # Collar cutout
    draw.ellipse([160, 42, 240, 96], fill=bg_rgb)
    # White chest logo (MUST NOT be punched out by border flood-fill!)
    if with_white_logo:
        draw.rectangle([155, 165, 245, 200], fill=(252, 252, 252))
    return img


def _make_pose_frame(width=640, height=480, *, swapped=False, include_hips=True) -> PoseFrame:
    l_sh = (240.0, 140.0)
    r_sh = (400.0, 145.0)
    if swapped:
        l_sh, r_sh = r_sh, l_sh
    lms = {
        "nose": (320.0, 80.0),
        "left_shoulder": l_sh,
        "right_shoulder": r_sh,
        "left_elbow": (195.0, 240.0) if not swapped else (445.0, 240.0),
        "right_elbow": (445.0, 240.0) if not swapped else (195.0, 240.0),
        "left_wrist": (180.0, 340.0) if not swapped else (460.0, 340.0),
        "right_wrist": (460.0, 340.0) if not swapped else (180.0, 340.0),
    }
    confs = {k: 0.92 for k in lms}
    if include_hips:
        lms["left_hip"] = (260.0, 330.0) if not swapped else (380.0, 330.0)
        lms["right_hip"] = (380.0, 330.0) if not swapped else (260.0, 330.0)
        lms["left_knee"] = (265.0, 440.0) if not swapped else (375.0, 440.0)
        lms["right_knee"] = (375.0, 440.0) if not swapped else (265.0, 440.0)
        for k in ("left_hip", "right_hip", "left_knee", "right_knee"):
            confs[k] = 0.88
    return PoseFrame(detected=True, landmarks=lms, confidences=confs, frame_size=(width, height), inference_ms=10.0)


class TestOneEuroSmoothing(unittest.TestCase):
    def test_one_euro_reduces_jitter_and_resets_on_gap(self):
        flt = OneEuroFilter1D(min_cutoff=1.2, beta=0.01, max_gap_seconds=0.5)
        raw_vals = [100.0 + (4.0 if i % 2 == 0 else -4.0) for i in range(30)]
        outs = [flt(v, i / 30.0) for i, v in enumerate(raw_vals)]
        # Filtered variance on steady noisy input must be strictly smaller than raw variance
        self.assertLess(float(np.std(outs[10:])), float(np.std(raw_vals[10:])))

        # Large timestamp gap resets cleanly to new position
        jumped = flt(300.0, 5.0)
        self.assertAlmostEqual(jumped, 300.0, places=4)

    def test_pose_smoother_holds_brief_occlusion(self):
        sm = PoseLandmarkSmoother(min_confidence=0.35, hold_seconds=0.3)
        pts1, conf1 = sm.update({"left_shoulder": (200.0, 150.0)}, {"left_shoulder": 0.9}, 1.0)
        self.assertIn("left_shoulder", pts1)
        self.assertAlmostEqual(conf1["left_shoulder"], 0.9, places=3)

        # Brief drop (0.1s later) holds smoothed point with decayed confidence
        pts2, conf2 = sm.update({"left_shoulder": (0.0, 0.0)}, {"left_shoulder": 0.05}, 1.1)
        self.assertIn("left_shoulder", pts2)
        self.assertAlmostEqual(pts2["left_shoulder"][0], 200.0, places=3)
        self.assertLess(conf2["left_shoulder"], 0.9)

        # Expired hold (>0.3s) drops joint cleanly
        pts3, _ = sm.update({}, {}, 1.5)
        self.assertNotIn("left_shoulder", pts3)

    def test_pose_smoother_3d_reduces_z_jitter(self):
        sm = PoseLandmarkSmoother(min_cutoff=1.4, beta=0.01, z_min_cutoff=0.6)
        raw_z = [10.0 + (6.0 if i % 2 == 0 else -6.0) for i in range(30)]
        out_z = []
        for i, z in enumerate(raw_z):
            pts3d, _ = sm.update_3d({"left_shoulder": (240.0, 140.0, z)}, {"left_shoulder": 0.95}, i / 30.0)
            out_z.append(pts3d["left_shoulder"][2])
        self.assertLess(float(np.std(out_z[10:])), float(np.std(raw_z[10:])))


class TestGarmentPrepAndWarping(unittest.TestCase):
    def test_flatlay_bg_removal_preserves_interior_white_logo(self):
        shirt = _make_synthetic_tshirt(with_white_logo=True)
        rgba = extract_flatlay_rgba(shirt)
        self.assertEqual(rgba.shape[2], 4)
        # Corners of tight crop outside sleeves must be transparent
        self.assertLess(int(rgba[0, 0, 3]), 40)
        # Center chest where white logo sits must stay opaque (alpha == 255)!
        h, w = rgba.shape[:2]
        logo_alpha = rgba[int(h * 0.34), w // 2, 3]
        self.assertEqual(int(logo_alpha), 255)

    def test_rgba_garment_keeps_native_alpha(self):
        img = Image.new("RGBA", (240, 300), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 30, 200, 270], fill=(180, 40, 40, 255))
        prep = prepare_flatlay_garment(img, category="tops")
        self.assertEqual(prep.rgba.shape[:2], (245, 165))
        self.assertEqual(int(prep.rgba[100, 80, 3]), 255)

    def test_prepare_and_warp_tops_sleeves_mirror_and_closeup(self):
        shirt = _make_synthetic_tshirt(with_white_logo=True)
        prep = prepare_flatlay_garment(shirt, category="tops")
        self.assertTrue(prep.has_sleeves)
        self.assertEqual(prep.sleeve_type, "short")
        self.assertGreaterEqual(len(prep.triangles), 14)

        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        pose_normal = _make_pose_frame(640, 480, swapped=False, include_hips=True)
        out_normal, warp_ms, applied = warp_and_blend_garment(frame, prep, pose_normal)
        self.assertTrue(applied)
        self.assertLess(warp_ms, 80.0)
        # Chest pixel must darken from light gray (210) to dark shirt color
        chest_bgr = out_normal[235, 320]
        self.assertLess(int(chest_bgr.mean()), 120)

        # Swapped/mirrored shoulders must produce identical upright garment (no twisting)
        pose_swapped = _make_pose_frame(640, 480, swapped=True, include_hips=True)
        out_swapped, _, applied_swapped = warp_and_blend_garment(frame, prep, pose_swapped)
        self.assertTrue(applied_swapped)
        self.assertLess(int(out_swapped[235, 320].mean()), 120)

        # Close-up webcam pose (missing hips) still warps cleanly via torso extrapolation
        pose_closeup = _make_pose_frame(640, 480, swapped=False, include_hips=False)
        out_closeup, _, applied_close = warp_and_blend_garment(
            frame, prep, pose_closeup, LiveAdjustments(width_scale=1.15, length_scale=1.1, offset_y=-0.05)
        )
        self.assertTrue(applied_close)
        self.assertLess(int(out_closeup[235, 320].mean()), 120)

    def test_bottoms_and_onepiece_mesh_prep_and_warp(self):
        garment = Image.new("RGB", (300, 420), (255, 255, 255))
        draw = ImageDraw.Draw(garment)
        draw.rectangle([60, 30, 240, 390], fill=(35, 65, 130))
        frame = np.full((480, 640, 3), 220, dtype=np.uint8)
        pose = _make_pose_frame(640, 480, include_hips=True)

        for cat in ("bottoms", "one-pieces"):
            prep = prepare_flatlay_garment(garment, category=cat)
            out, _, applied = warp_and_blend_garment(frame, prep, pose)
            self.assertTrue(applied)
            self.assertGreater(float(np.abs(out.astype(np.int16) - frame.astype(np.int16)).mean()), 2.0)

    def test_pipeline_garment_cache_and_mock_tracker(self):
        class FakeTracker:
            def __init__(self):
                self.calls = 0

            def detect_bgr(self, frame_bgr, timestamp_ms=None):
                self.calls += 1
                h, w = frame_bgr.shape[:2]
                return _make_pose_frame(w, h)

            def close(self):
                pass

        tracker = FakeTracker()
        pipe = LiveTryOnPipeline(auto_download_pose_model=False, tracker=tracker, use_3d=False)
        shirt = _make_synthetic_tshirt()
        p1 = pipe.set_garment(shirt, category="tops", cache_key="shirt-1")
        p2 = pipe.set_garment(shirt, category="tops", cache_key="shirt-1")
        self.assertIs(p1, p2)  # Cached on second call

        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        out, _p_ms, _w_ms, applied, detected = pipe.process_bgr(frame, timestamp_s=1.0)
        self.assertTrue(detected)
        self.assertTrue(applied)
        self.assertEqual(tracker.calls, 1)
        self.assertEqual(out.shape, frame.shape)
        pipe.close()

    def test_3d_mesh_topology_outward_normals_and_lbs_weights(self):
        for sleeve_type in ("none", "short", "long"):
            mesh = build_top_garment_mesh_3d(category="tops", sleeve_type=sleeve_type, chest_depth=1.0)
            self.assertGreater(mesh.vertices.shape[0], 400)
            self.assertGreater(mesh.indices.shape[0], 700)
            # Every vertex's LBS bone weights must sum to 1.0
            w_sums = mesh.bone_weights.sum(axis=1)
            np.testing.assert_allclose(w_sums, np.ones_like(w_sums), atol=1e-5)

            # Collar scoop: front center (z > 0, ring 0) must sit LOWER (larger y) than back center (z < 0, ring 0)
            ring0_v = mesh.vertices[:33]
            front_y = float(ring0_v[ring0_v[:, 2].argmax(), 1])
            back_y = float(ring0_v[ring0_v[:, 2].argmin(), 1])
            self.assertGreater(front_y, back_y + 0.05)

            # Verify outward normals (+Z on front-facing chest and sleeves) after skinning in frontal pose
            pose = _make_pose_frame(640, 480, include_hips=True)
            rig = estimate_body_rig_3d(pose, category="tops")
            self.assertIsNotNone(rig)
            assert rig is not None
            w_verts, w_norms = skin_garment_mesh_3d(mesh, rig)
            self.assertTrue(np.all(np.isfinite(w_verts)))
            self.assertTrue(np.all(np.isfinite(w_norms)))

            # Front chest center vertices (front mask == 1, |x| < 0.2, y in [0.2..0.7]) must have nz > +0.6
            front_chest = (
                (mesh.is_front_mask > 0.5)
                & (np.abs(mesh.vertices[:, 0]) < 0.2)
                & (mesh.vertices[:, 1] > 0.2)
                & (mesh.vertices[:, 1] < 0.7)
            )
            self.assertGreater(float(w_norms[front_chest, 2].mean()), 0.6)

            # If sleeves exist, front vertices of BOTH sleeves (|x| > 0.52, z > 0.05) must ALSO point outward (+Z)!
            if sleeve_type != "none":
                front_left_sl = (mesh.vertices[:, 0] < -0.52) & (mesh.vertices[:, 2] > 0.05)
                front_right_sl = (mesh.vertices[:, 0] > 0.52) & (mesh.vertices[:, 2] > 0.05)
                if np.any(front_left_sl):
                    self.assertGreater(float(w_norms[front_left_sl, 2].mean()), 0.5)
                if np.any(front_right_sl):
                    self.assertGreater(float(w_norms[front_right_sl, 2].mean()), 0.5)

        bot_mesh = build_bottoms_garment_mesh_3d()
        np.testing.assert_allclose(bot_mesh.bone_weights.sum(axis=1), np.ones(bot_mesh.vertices.shape[0]), atol=1e-5)

    def test_body_rig_3d_yaw_and_closeup_extrapolation(self):
        # 1. Frontal pose with hips visible
        pose_front = _make_pose_frame(640, 480, include_hips=True)
        pose_front.world_landmarks = {
            "left_shoulder": (-0.18, -0.30, 0.0),
            "right_shoulder": (0.18, -0.30, 0.0),
        }
        rig_front = estimate_body_rig_3d(pose_front, category="tops")
        self.assertIsNotNone(rig_front)
        assert rig_front is not None
        self.assertFalse(rig_front.hips_estimated)
        self.assertAlmostEqual(rig_front.yaw_deg, 0.0, delta=2.0)

        # 2. Rotated ~30 deg yaw via world_landmarks
        pose_yaw = _make_pose_frame(640, 480, include_hips=True)
        pose_yaw.world_landmarks = {
            "left_shoulder": (-0.15, -0.30, 0.09),
            "right_shoulder": (0.15, -0.30, -0.09),
        }
        rig_yaw = estimate_body_rig_3d(pose_yaw, category="tops")
        self.assertIsNotNone(rig_yaw)
        assert rig_yaw is not None
        self.assertGreater(abs(rig_yaw.yaw_deg), 20.0)

        # 3. Close-up webcam pose (hips outside frame -> missing)
        pose_close = _make_pose_frame(640, 480, include_hips=False)
        rig_close = estimate_body_rig_3d(pose_close, category="tops")
        self.assertIsNotNone(rig_close)
        assert rig_close is not None
        self.assertTrue(rig_close.hips_estimated)
        self.assertGreater(rig_close.torso_height_px, 150.0)

        # Neck occluder mesh stays finite and sits inside collar Z bounds
        occ_v, occ_i = build_neck_occluder_mesh(
            rig_close.neck_center_3d, rig_close.neck_axis_down, rig_close.neck_radius_px, rig_close.neck_height_px
        )
        self.assertTrue(np.all(np.isfinite(occ_v)))
        self.assertGreater(occ_i.shape[0], 100)

    def test_uv_atlas_and_moderngl_3d_gpu_render(self):
        try:
            import moderngl  # noqa: F401
        except ImportError:
            self.skipTest("Chưa cài moderngl")

        shirt = _make_synthetic_tshirt(shirt_rgb=(28, 32, 42), with_white_logo=True)
        g3d = build_uv_texture_atlas(shirt, category="tops", chest_depth=1.0)
        self.assertIsInstance(g3d, PreparedGarment3D)
        self.assertEqual(g3d.atlas_rgba.shape, (768, 768, 4))
        # Back solid fabric region [0.60..0.96, 0.56..0.94] must be opaque dark fabric
        back_patch = g3d.atlas_rgba[500:650, 500:680]
        self.assertEqual(int(back_patch[:, :, 3].min()), 255)
        self.assertLess(float(back_patch[:, :, :3].mean()), 65.0)

        pose = _make_pose_frame(640, 480, include_hips=True)
        rig = estimate_body_rig_3d(pose, category="tops")
        self.assertIsNotNone(rig)
        assert rig is not None

        frame = np.full((480, 640, 3), 220, dtype=np.uint8)
        renderer = ModernGLGarmentRenderer()
        try:
            # Frame 1 warms up standalone OpenGL context + GLSL shaders; Frame 2 measures steady-state render latency
            renderer.render_and_composite(frame, g3d, rig, Live3DAdjustments(show_wireframe=False))
            out_shaded, render_ms, applied = renderer.render_and_composite(
                frame, g3d, rig, Live3DAdjustments(show_wireframe=False)
            )
            self.assertTrue(applied)
            self.assertLess(render_ms, 40.0)
            # Lower chest/belly (below white logo) must be darkened by the 3D charcoal shirt
            belly_bgr = out_shaded[275, 320]
            self.assertLess(float(belly_bgr.mean()), 120.0)
            # White logo on chest must stay brighter than dark shirt fabric
            logo_region = out_shaded[195:235, 290:350]
            self.assertGreater(float(logo_region.max()), 150.0)

            # Debug Wireframe mode renders distinct emerald wireframe lines on top
            out_wire, _wire_ms, applied_wire = renderer.render_and_composite(
                frame, g3d, rig, Live3DAdjustments(show_wireframe=True)
            )
            self.assertTrue(applied_wire)
            diff_g = out_wire[:, :, 1].astype(np.int16) - out_shaded[:, :, 1].astype(np.int16)
            self.assertGreater(int((diff_g > 35).sum()), 200)
        finally:
            renderer.close()

        # LiveTryOnPipeline 3D mode dynamically updates chest_depth without rebuilding UV atlas
        class Fake3DTracker:
            def detect_bgr(self, frame_bgr, timestamp_ms=None):
                h, w = frame_bgr.shape[:2]
                return _make_pose_frame(w, h, include_hips=True)

            def close(self):
                pass

        pipe = LiveTryOnPipeline(auto_download_pose_model=False, tracker=Fake3DTracker(), use_3d=True)
        try:
            g_init = pipe.set_garment(shirt, category="tops", cache_key="shirt-3d")
            self.assertIsInstance(g_init, PreparedGarment3D)
            assert isinstance(g_init, PreparedGarment3D)
            atlas_ref = g_init.atlas_rgba

            out1, _p1, _r1, ok1, det1 = pipe.process_bgr(
                frame, adjustments=Live3DAdjustments(chest_depth=1.35), timestamp_s=1.0
            )
            self.assertTrue(det1)
            self.assertTrue(ok1)
            self.assertEqual(pipe.active_render_mode, "3D-GL")
            self.assertEqual(out1.shape, frame.shape)
            # Same UV atlas reused even after chest_depth changed!
            self.assertIs(pipe._active_garment_3d.atlas_rgba, atlas_ref)
        finally:
            pipe.close()

    def test_real_mediapipe_pose_on_sample_if_installed(self):
        model_path = resolve_pose_landmarker_model()
        sample_model = REPO_ROOT / "data" / "mau" / "model.webp"
        sample_garment = REPO_ROOT / "data" / "mau" / "garment.webp"
        if model_path is None or not sample_model.is_file():
            self.skipTest("Cần pose_landmarker_lite.task và data/mau/model.webp")
        try:
            import mediapipe  # noqa: F401
        except ImportError:
            self.skipTest("Chưa cài mediapipe")

        tracker = MediaPipePoseTracker(model_path)
        try:
            pipe = LiveTryOnPipeline(auto_download_pose_model=False, tracker=tracker)
            pipe.set_garment(sample_garment, category="tops")
            person_rgb = np.array(Image.open(sample_model).convert("RGB"))
            person_bgr = np.ascontiguousarray(person_rgb[:, :, ::-1])
            out_bgr, pose_ms, warp_ms, applied, detected = pipe.process_bgr(person_bgr, timestamp_s=1.0)
            self.assertTrue(detected)
            self.assertTrue(applied)
            self.assertEqual(out_bgr.shape, person_bgr.shape)
            self.assertGreater(pose_ms, 0.0)
            self.assertGreater(warp_ms, 0.0)
        finally:
            tracker.close()


if __name__ == "__main__":
    unittest.main()
