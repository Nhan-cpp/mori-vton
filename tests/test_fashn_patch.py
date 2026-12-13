import importlib
import inspect
import os
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def parser_module(value):
    previous = sys.modules.pop("fashn_human_parser", None)
    sys.modules["fashn_human_parser"] = value
    try:
        yield
    finally:
        sys.modules.pop("fashn_human_parser", None)
        if previous is not None:
            sys.modules["fashn_human_parser"] = previous


@unittest.skipUnless(os.environ.get("MORI_TEST_FASHN_PATCH") == "1", "cần bản FASHN đã áp dụng bản vá")
class FashnPatchTest(unittest.TestCase):
    def setUp(self):
        # Lần đầu import phải thành công ngay cả khi Python không có parser.
        with parser_module(None):
            self.module = importlib.import_module("fashn_vton.pipeline")

    def test_strict_mode_rejects_masking_and_model_photos_before_pose(self):
        pipeline_type = self.module.TryOnPipeline
        self.assertIn("allow_human_parser", inspect.signature(pipeline_type).parameters)
        with patch.object(pipeline_type, "_validate_weights"), patch.object(
            pipeline_type, "_setup_tryon_model", lambda obj: setattr(obj, "tryon_model", SimpleNamespace(input_shape=(24, 16))),
        ), patch.object(pipeline_type, "_setup_pose_model"):
            pipeline = pipeline_type("unused", device="cpu", allow_human_parser=False)
        for photo_type, segmentation_free in [("model", True), ("flat-lay", False)]:
            with self.subTest(photo_type=photo_type, segmentation_free=segmentation_free):
                with self.assertRaisesRegex(ValueError, "flat-lay"):
                    pipeline(None, None, category="tops", garment_photo_type=photo_type,
                             segmentation_free=segmentation_free)

    def test_parser_called_only_for_the_image_that_needs_a_mask(self):
        import numpy as np
        from PIL import Image

        fake = SimpleNamespace(
            CATEGORY_TO_BODY_COVERAGE={"tops": "upper"},
            BODY_COVERAGE_TO_LABELS={"upper": ("top",)},
            LABELS_TO_IDS={"top": 3, "arms": 12, "torso": 16, "legs": 14, "hands": 13},
            IDENTITY_LABELS=(),
        )
        pipeline_type = self.module.TryOnPipeline
        person = Image.new("RGB", (16, 24), color=(20, 20, 20))
        garment = Image.new("RGB", (16, 24), color=(40, 40, 40))
        for photo_type, segmentation_free, expected in [
            ("flat-lay", True, []), ("flat-lay", False, [20]),
            ("model", True, [40]), ("model", False, [20, 40]),
        ]:
            with self.subTest(photo_type=photo_type, segmentation_free=segmentation_free):
                calls = []
                pose_calls = []

                def predict(image):
                    calls.append(int(image[0, 0, 0]))
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    mask[8:16, 4:12] = 3
                    return mask

                def pose(image):
                    pose_calls.append(int(image[0, 0, 0]))
                    return {}

                fake.FashnHumanParser = lambda device: SimpleNamespace(predict=predict)
                parser = None if not expected else fake
                with parser_module(parser), patch.object(
                    self.module, "draw_pose", return_value=np.zeros((24, 16, 1), dtype=np.uint8),
                ), patch.object(pipeline_type, "_validate_weights"), patch.object(
                    pipeline_type, "_setup_tryon_model", lambda obj: setattr(obj, "tryon_model", SimpleNamespace(input_shape=(24, 16))),
                ), patch.object(pipeline_type, "_setup_pose_model", lambda obj: setattr(obj, "pose_model", pose)), patch.object(
                    pipeline_type, "_sample", return_value=[person],
                ) as sample:
                    pipeline = pipeline_type("unused", device="cpu")
                    result = pipeline(person, garment, category="tops", garment_photo_type=photo_type,
                                      segmentation_free=segmentation_free)
                self.assertEqual(result.images[0].size, (16, 24))
                self.assertEqual(calls, expected)
                self.assertEqual(pose_calls, [20, 40] if photo_type == "model" else [20])
                sample_inputs = sample.call_args.kwargs
                person_center = sample_inputs["ca_images"][0, 0, 12, 8].item()
                garment_corner = sample_inputs["garment_images"][0, 0, 0, 0].item()
                self.assertAlmostEqual(person_center, (20 if segmentation_free else 127) / 127.5 - 1)
                self.assertAlmostEqual(garment_corner, (127 if photo_type == "model" else 40) / 127.5 - 1)
