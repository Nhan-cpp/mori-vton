"""Tests for the LiveBench harness (bench/live): inputs, ground truth, detector, metrics, checker, compare."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.live.cases import FAMILIES, case_hash, generate_all, make_case, make_plan, verify_cases  # noqa: E402
from bench.live.compare import classify  # noqa: E402
from bench.live.detector_sim import DetectorSim  # noqa: E402
from bench.live.engines import StepResult  # noqa: E402
from bench.live.freeze_v1 import verify_frozen  # noqa: E402
from bench.live.metrics import CaseChecker, CaseMetrics, composite_cost  # noqa: E402
from bench.live.synth import SyntheticScene  # noqa: E402


def _row(metrics: dict, valid: bool = True, pseudo: bool = False) -> dict:
    return {"metrics": metrics, "check": {"valid": valid, "violations": {} if valid else {"x": 1}}, "pseudo_gt": pseudo}


class TestInputsAreHashVerified(unittest.TestCase):
    def test_case_manifest_and_garments_verify(self):
        self.assertEqual(verify_cases(), [])

    def test_frozen_v1_matches_pinned_commit(self):
        self.assertEqual(verify_frozen(), [])

    def test_counts_and_splits(self):
        cases = generate_all()
        self.assertEqual(len(cases), 4100)
        self.assertEqual(sum(n for n, _f, _d in FAMILIES.values()), 4100)
        self.assertEqual(len({c["id"] for c in cases}), 4100)
        splits = {s: sum(1 for c in cases if c["split"] == s) for s in ("dev", "val", "holdout")}
        self.assertGreater(splits["holdout"], splits["dev"] + splits["val"])
        mini = make_plan(cases, "mini")
        self.assertEqual(len(mini), 8 * len(FAMILIES))
        self.assertTrue(all(c["split"] == "dev" for c in mini))
        c = make_case("xoay_than", 7)
        self.assertEqual(case_hash(c), c["hash"])


class TestSyntheticGroundTruth(unittest.TestCase):
    def test_render_is_deterministic_and_masks_are_consistent(self):
        case = make_case("tay_truoc_nguc", 3)
        a, b = SyntheticScene(case), SyntheticScene(case)
        ga, gb = a.render(30), b.render(30)
        self.assertTrue(np.array_equal(ga.frame_bgr, gb.frame_bgr))
        for k in ga.masks:
            self.assertTrue(np.array_equal(ga.masks[k], gb.masks[k]), k)
        m = ga.masks
        # vùng phủ nằm trong thân người, mặt không thuộc vùng cho phép, tay phải lộ không nằm trên mặt
        self.assertEqual(int((m["cover"] & (1 - m["body"])).sum()), 0)
        self.assertEqual(int((m["allowed"] & m["face"]).sum()), 0)
        self.assertEqual(int((m["limb_req"] & m["face"]).sum()), 0)
        self.assertGreater(int(m["cover"].sum()), 1000)
        # vai trái giải phẫu (left_*) nằm bên PHẢI ảnh khi quay mặt vào camera (quy ước MediaPipe)
        self.assertGreater(ga.joints["left_shoulder"][0], ga.joints["right_shoulder"][0])

    def test_absent_person_has_empty_masks(self):
        case = make_case("mat_khung", 0)
        sc = SyntheticScene(case)
        gt = sc.render(0)
        if not gt.present:
            self.assertEqual(int(gt.masks["body"].sum()), 0)


class TestDetectorSim(unittest.TestCase):
    def test_deterministic_and_mediapipe_conventions(self):
        case = make_case("dung_yen", 5)
        sc = SyntheticScene(case)
        d1, d2 = DetectorSim(case), DetectorSim(case)
        for i in range(10):
            gt = sc.render(i)
            o1, o2 = d1.observe(gt, sc.width, sc.height), d2.observe(gt, sc.width, sc.height)
            self.assertEqual(o1, o2)
        self.assertTrue(o1["detected"])
        lm = o1["landmarks_3d"]
        self.assertIn("left_index", lm)
        # z tương đối giữa hông: hai hông có trung bình ~0
        self.assertLess(abs(0.5 * (lm["left_hip"][2] + lm["right_hip"][2])), 0.2 * sc.render(0).scale_px)

    def test_heavy_noise_family_has_outliers_or_swaps(self):
        case = make_case("nhieu_manh", 1)
        self.assertGreater(case["params"]["detector"]["sigma"], 0.017)
        self.assertGreater(case["params"]["detector"]["outlier_p"], 0.0)


class TestMetricsAndChecker(unittest.TestCase):
    def _perfect_run(self, case_id: tuple[str, int]):
        case = make_case(*case_id)
        sc = SyntheticScene(case)
        met = CaseMetrics(case["params"]["category"], sc.fps)
        chk = CaseChecker()
        for i in range(12):
            gt = sc.render(i)
            alpha_full = gt.masks["cover"].astype(np.float32)
            out = gt.frame_bgr.copy()
            out[alpha_full > 0] = (0, 0, 255)
            res = StepResult(out_bgr=out, applied=True, detected=True, alpha=alpha_full, roi=(0, 0, sc.width, sc.height),
                             anchors=dict(gt.anchors), proc_ms=1.0)
            fp = met.add(i, gt, res, sc.width, sc.height)
            chk.add(i, gt.frame_bgr, res, fp)
        return met.finalize(), chk.summary()

    def test_oracle_engine_scores_perfectly(self):
        m, c = self._perfect_run(("dung_yen", 2))
        self.assertTrue(c["valid"], c)
        self.assertAlmostEqual(m["REG"], 0.0, places=9)
        self.assertAlmostEqual(m["COV"], 1.0, places=9)
        self.assertAlmostEqual(m["SPILL"], 0.0, places=9)
        self.assertEqual(m["FACE"], 0.0)
        self.assertEqual(m["MISS"], 0.0)
        self.assertLess(composite_cost(_row(m)), 0.05)

    def test_checker_flags_changes_outside_alpha_and_without_garment(self):
        case = make_case("dung_yen", 2)
        sc = SyntheticScene(case)
        gt = sc.render(0)
        chk = CaseChecker()
        bad = gt.frame_bgr.copy()
        bad[0, 0] = 255 - bad[0, 0]
        chk.add(0, gt.frame_bgr, StepResult(out_bgr=bad, applied=False, detected=True), False)
        alpha = np.zeros(gt.frame_bgr.shape[:2], np.float32)
        alpha[100:110, 100:110] = 1.0
        chk.add(1, gt.frame_bgr, StepResult(out_bgr=bad, applied=True, detected=True, alpha=alpha,
                                            roi=(0, 0, sc.width, sc.height)), False)
        s = chk.summary()
        self.assertFalse(s["valid"])
        self.assertIn("modified_when_not_applied", s["violations"])
        self.assertIn("modified_outside_alpha", s["violations"])


class TestCompareRules(unittest.TestCase):
    def test_tie_win_loss_heavy(self):
        base = _row({"REG": 0.05, "JIT": 1.0, "COV": 0.95, "SPILL": 0.01, "FACE": 0.0, "ARM": 0.2, "MISS": 0.0, "FP": 0.0})
        same = _row(dict(base["metrics"]))
        better = _row({**base["metrics"], "ARM": 0.0})
        worse = _row({**base["metrics"], "COV": 0.93})
        heavy = _row({**base["metrics"], "COV": 0.80})
        self.assertEqual(classify(base, same)[0], "tie")
        self.assertEqual(classify(base, better)[0], "win")
        self.assertEqual(classify(base, worse)[0], "loss")
        self.assertEqual(classify(base, heavy)[0], "heavy")
        self.assertEqual(classify(base, _row(dict(base["metrics"]), valid=False))[0], "heavy")
        self.assertEqual(classify(base, _row({**base["metrics"], "MISS": 0.06}))[0], "heavy")


class TestEndToEndSmoke(unittest.TestCase):
    def test_run_case_v1_and_v2(self):
        try:
            import moderngl  # noqa: F401
        except ImportError:
            self.skipTest("Chưa cài moderngl")
        from bench.live.run import run_case

        case = make_case("tay_truoc_nguc", 11)  # áo tay ngắn, khoanh tay trước ngực
        case["params"]["frames"] = 36
        rows = run_case(case, ["v1_3d", "v2_3d"])
        self.assertEqual([r["engine"] for r in rows], ["v1_3d", "v2_3d"])
        for r in rows:
            self.assertTrue(r["check"]["valid"], r["check"])
            self.assertEqual(r["metrics"]["frames"], 36)
            self.assertIsNotNone(r["metrics"]["ARM"])
        # V2 giữ cẳng tay/bàn tay lộ trên áo, V1 thì phủ lên
        self.assertLess(rows[1]["metrics"]["ARM"], rows[0]["metrics"]["ARM"])


if __name__ == "__main__":
    unittest.main()
