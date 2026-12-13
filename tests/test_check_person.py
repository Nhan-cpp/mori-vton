import importlib.util
import os
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import check_person as cp

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "data" / "mau" / "model.webp"
WEIGHTS = Path(os.environ.get("MORI_WEIGHTS", Path.home() / "mori-weights"))

# Người đứng thẳng nhìn vào máy ảnh, ảnh 500×1000: vai trái nằm bên phải ảnh.
FRONTAL = {
    "mũi": (250, 120), "mắt trái": (265, 105), "mắt phải": (235, 105), "tai trái": (285, 115), "tai phải": (215, 115),
    "vai trái": (330, 250), "vai phải": (170, 250), "khuỷu trái": (350, 400), "khuỷu phải": (150, 400),
    "cổ tay trái": (360, 520), "cổ tay phải": (140, 520), "hông trái": (300, 520), "hông phải": (200, 520),
    "gối trái": (295, 720), "gối phải": (205, 720), "cổ chân trái": (290, 920), "cổ chân phải": (210, 920),
}


def person(box=(100, 50, 400, 950), hidden=(), points=None):
    points = dict(FRONTAL, **(points or {}))
    keypoints = np.zeros((133, 2), dtype=np.float32)
    scores = np.zeros(133, dtype=np.float32)
    for name, index in cp.KP.items():
        keypoints[index] = points[name]
        scores[index] = 0.0 if name in hidden else 0.9
    return cp.Person(box, keypoints, scores)


def joined(result):
    return " | ".join(result.errors + result.warnings)


class EvaluateTest(unittest.TestCase):
    def test_full_frontal_person_passes_every_category(self):
        for category in ("tops", "bottoms", "one-pieces"):
            result = cp.evaluate(600, 1200, [person()], category)
            self.assertTrue(result.ok, joined(result))
            self.assertEqual(result.warnings, [], category)

    def test_no_person_is_rejected(self):
        result = cp.evaluate(500, 1000, [], "tops")
        self.assertFalse(result.ok)
        self.assertIn("Không tìm thấy người", result.errors[0])

    def test_two_similar_people_are_rejected(self):
        result = cp.evaluate(1000, 1000, [person(), person(box=(550, 60, 840, 940))], "tops")
        self.assertFalse(result.ok)
        self.assertIn("2 người", result.errors[0])

    def test_small_bystander_only_warns(self):
        result = cp.evaluate(500, 1000, [person(), person(box=(450, 800, 490, 900))], "tops")
        self.assertTrue(result.ok, joined(result))
        self.assertIn("người lớn nhất", joined(result))

    def test_single_person_mode_rejects_even_a_small_bystander(self):
        people = [person(), person(box=(450, 800, 490, 900))]
        result = cp.evaluate(500, 1000, people, "tops", cp.Limits(require_single_person=True))
        self.assertFalse(result.ok)
        self.assertIn("chỉ còn một người", joined(result))

    def test_main_person_is_the_largest_box(self):
        small, large = person(box=(10, 10, 60, 110)), person()
        result = cp.evaluate(500, 1000, [small, large], "tops")
        self.assertEqual(result.metrics["person_box"], [100.0, 50.0, 400.0, 950.0])

    def test_tiny_person_is_rejected(self):
        result = cp.evaluate(500, 1000, [person(box=(200, 400, 260, 700))], "tops")
        self.assertFalse(result.ok)
        self.assertIn("khung 576×864", result.errors[0])

    def test_landscape_image_shrinks_person(self):
        # Ảnh ngang 2000×1000, người cao 900 px: sau khi co còn 900*0.288/864 = 30% khung.
        result = cp.evaluate(2000, 1000, [person()], "tops")
        self.assertFalse(result.ok)
        self.assertIn("Ảnh nằm ngang", joined(result))
        self.assertAlmostEqual(result.metrics["person_height_in_model_frame"], 0.3, places=2)

    def test_missing_required_joints_depend_on_category(self):
        no_knees = person(hidden=("gối trái", "gối phải", "cổ chân trái", "cổ chân phải"))
        self.assertTrue(cp.evaluate(500, 1000, [no_knees], "tops").ok)
        bottoms = cp.evaluate(500, 1000, [no_knees], "bottoms")
        self.assertFalse(bottoms.ok)
        self.assertIn("gối trái", bottoms.errors[0])
        no_shoulders = person(hidden=("vai trái", "vai phải"))
        self.assertFalse(cp.evaluate(500, 1000, [no_shoulders], "tops").ok)
        self.assertTrue(cp.evaluate(500, 1000, [no_shoulders], "bottoms").ok)

    def test_missing_recommended_joints_only_warn(self):
        result = cp.evaluate(500, 1000, [person(hidden=("khuỷu trái",))], "tops")
        self.assertTrue(result.ok)
        self.assertIn("khuỷu trái", joined(result))

    def test_head_cut_off_at_top_edge_warns(self):
        result = cp.evaluate(500, 1000, [person(box=(100, 0, 400, 950), hidden=cp.FACE)], "tops")
        self.assertTrue(result.ok)
        self.assertIn("cắt mất đầu", joined(result))

    def test_keypoints_outside_image_are_not_visible(self):
        # DWPose đoán mặt ở y < 0 với điểm cao khi ảnh bị cắt mất đầu.
        above = {name: (250, -120) for name in ("mũi", "mắt trái", "mắt phải", "tai trái", "tai phải")}
        result = cp.evaluate(500, 1000, [person(box=(100, 0, 400, 950), points=above)], "tops")
        self.assertNotIn("mũi", result.metrics["visible_keypoints"])
        self.assertIn("cắt mất đầu", joined(result))

    def test_back_view_warns(self):
        swapped = {"vai trái": (170, 250), "vai phải": (330, 250)}
        result = cp.evaluate(500, 1000, [person(hidden=cp.FACE, points=swapped)], "tops")
        self.assertIn("sau lưng", joined(result))

    def test_side_view_warns(self):
        side = {"vai trái": (255, 250), "vai phải": (245, 250)}
        result = cp.evaluate(500, 1000, [person(points=side)], "tops")
        self.assertIn("nghiêng", joined(result))

    def test_feet_cut_off_warns_for_bottoms(self):
        result = cp.evaluate(500, 1000, [person(box=(100, 50, 400, 1000), hidden=cp.ANKLES)], "bottoms")
        self.assertIn("cắt mất chân", joined(result))

    def test_small_image_warns(self):
        result = cp.evaluate(300, 600, [person(box=(60, 30, 240, 570))], "tops")
        self.assertIn("Ảnh nhỏ", joined(result))

    def test_unknown_category_raises(self):
        with self.assertRaises(ValueError):
            cp.evaluate(500, 1000, [person()], "hats")

    def test_check_rows_pre_resizes_to_864_and_caches_repeated_person(self):
        from unittest.mock import patch

        tmp_dir = REPO / f"check-cache-{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir()
        self.addCleanup(shutil.rmtree, tmp_dir)
        img_path = tmp_dir / "tall.png"
        # 1200×1800 -> pre_resize(864) thành 576×864
        Image.new("RGB", (1200, 1800), (120, 120, 120)).save(img_path)

        seen_shapes = []

        def fake_detector(rgb):
            seen_shapes.append(rgb.shape)
            h, w = rgb.shape[:2]
            kps = np.full((133, 2), [w / 2, h / 2], dtype=np.float32)
            kps[cp.KP["vai trái"]] = [w * 0.65, h * 0.25]
            kps[cp.KP["vai phải"]] = [w * 0.35, h * 0.25]
            kps[cp.KP["hông trái"]] = [w * 0.6, h * 0.55]
            kps[cp.KP["hông phải"]] = [w * 0.4, h * 0.55]
            kps[cp.KP["gối trái"]] = [w * 0.6, h * 0.75]
            kps[cp.KP["gối phải"]] = [w * 0.4, h * 0.75]
            scores = np.ones(133, dtype=np.float32)
            return [cp.Person((w * 0.2, h * 0.05, w * 0.8, h * 0.95), kps, scores)]

        rows = [
            {"id": "p1", "person": img_path, "category": "tops"},
            {"id": "p2", "person": img_path, "category": "tops"},
            {"id": "p3", "person": img_path, "category": "bottoms"},
        ]
        with patch.object(cp, "PersonDetector", return_value=fake_detector):
            results = cp.check_rows(rows, "unused")

        # Cùng 1 ảnh người nhưng 3 dòng CSV (2 category) -> detector chỉ chạy ĐÚNG 1 lần ở kích thước 864×576
        self.assertEqual(len(seen_shapes), 1)
        self.assertEqual(seen_shapes[0], (864, 576, 3))
        self.assertTrue(all(r.ok for r in results.values()))
        self.assertEqual(results["p1"].metrics["image_size"], [1200, 1800])


HAS_MODELS = (
    importlib.util.find_spec("onnxruntime") is not None
    and importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("fashn_vton") is not None
    and (WEIGHTS / "dwpose" / "yolox_l.onnx").is_file()
)


@unittest.skipUnless(HAS_MODELS, "cần venv mori-vton và trọng số DWPose (MORI_WEIGHTS)")
class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = cp.PersonDetector(str(WEIGHTS))
        cls.sample = Image.open(SAMPLE).convert("RGB")

    def setUp(self):
        self.root = REPO / f"check-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def save(self, image, name):
        path = self.root / name
        image.save(path)
        return path

    def test_sample_image_passes(self):
        result = cp.check_image(self.detector, SAMPLE, "tops")
        self.assertTrue(result.ok, joined(result))
        self.assertEqual(result.metrics["people"], 1)

    def test_blank_image_has_no_person(self):
        path = self.save(Image.new("RGB", (576, 864), (200, 200, 200)), "blank.png")
        result = cp.check_image(self.detector, path, "tops")
        self.assertFalse(result.ok)
        self.assertEqual(result.metrics["people"], 0)

    def test_two_copies_side_by_side_are_rejected(self):
        w, h = self.sample.size
        canvas = Image.new("RGB", (w * 2, h))
        canvas.paste(self.sample, (0, 0))
        canvas.paste(self.sample, (w, 0))
        result = cp.check_image(self.detector, self.save(canvas, "two.png"), "tops")
        self.assertFalse(result.ok, joined(result))
        self.assertGreaterEqual(result.metrics["people"], 2)

    def test_head_cropped_sample_warns(self):
        w, h = self.sample.size
        path = self.save(self.sample.crop((0, h // 4, w, h)), "headless.png")
        result = cp.check_image(self.detector, path, "tops")
        self.assertIn("cắt mất đầu", joined(result))

    def test_small_person_on_large_canvas_is_rejected(self):
        small = self.sample.resize((self.sample.width // 3, self.sample.height // 3))
        canvas = Image.new("RGB", self.sample.size, (230, 230, 230))
        canvas.paste(small, (self.sample.width // 3, self.sample.height // 3))
        result = cp.check_image(self.detector, self.save(canvas, "small.png"), "tops")
        self.assertFalse(result.ok, joined(result))


if __name__ == "__main__":
    unittest.main()
