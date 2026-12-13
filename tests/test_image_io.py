import shutil
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mori_vton.image_io import load_rgb_image, pre_resize_pil, resize_pad_pil, unpad_pil


class ImageIOTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"imgio-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def test_load_rgb_image_applies_exif_orientation_6(self):
        # Ảnh gốc nằm ngang 40×20 với nửa trái (x < 20) là đỏ, nửa phải là xanh dương.
        # Cờ EXIF Orientation=6 (xoay 90° theo chiều kim đồng hồ) -> thành dọc 20×40,
        # phần đỏ nằm ở nửa TRÊN (y < 20) và xanh dương nằm ở nửa DƯỚI (y >= 20).
        arr = np.zeros((20, 40, 3), dtype=np.uint8)
        arr[:, :20] = (255, 0, 0)
        arr[:, 20:] = (0, 0, 255)
        img = Image.fromarray(arr, mode="RGB")
        exif = img.getexif()
        exif[0x0112] = 6
        path = self.root / "exif6.png"
        img.save(path, exif=exif)

        loaded = load_rgb_image(path)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.size, (20, 40))
        loaded_np = np.array(loaded)
        self.assertTrue(np.all(loaded_np[:20, :] == [255, 0, 0]))
        self.assertTrue(np.all(loaded_np[20:, :] == [0, 0, 255]))

    def test_load_rgb_image_composites_rgba_transparency_onto_white(self):
        # Góc trái trên: trong suốt hoàn toàn nhưng chứa RGB rác (0, 0, 0) -> phải thành trắng (255, 255, 255)
        # Góc phải trên: đỏ đục (200, 10, 20, 255) -> giữ nguyên
        # Nửa dưới: đỏ mờ 50% (alpha=128) -> pha mượt lên nền trắng
        arr = np.zeros((20, 20, 4), dtype=np.uint8)
        arr[:10, :10] = (0, 0, 0, 0)
        arr[:10, 10:] = (200, 10, 20, 255)
        arr[10:, :] = (255, 0, 0, 128)
        path = self.root / "garment_alpha.png"
        Image.fromarray(arr, mode="RGBA").save(path)

        loaded = load_rgb_image(path)
        self.assertEqual(loaded.mode, "RGB")
        out = np.array(loaded)
        self.assertTrue(np.all(out[:10, :10] == [255, 255, 255]))
        self.assertTrue(np.all(out[:10, 10:] == [200, 10, 20]))
        # Nửa dưới không bị kéo về đen mà sáng (R=255, G≈127, B≈127)
        self.assertEqual(int(out[15, 5, 0]), 255)
        self.assertGreater(int(out[15, 5, 1]), 120)

    def test_load_rgb_image_composites_palette_transparency_onto_white(self):
        # Ảnh PNG chế độ 'P' có bảng màu với index 0 trong suốt (đen ở palette) và index 1 xanh lá
        pal_img = Image.new("P", (16, 16), 0)
        pal_img.putpalette([0, 0, 0, 0, 180, 0] + [0] * (254 * 3))
        for x in range(8, 16):
            for y in range(16):
                pal_img.putpixel((x, y), 1)
        path = self.root / "pal.png"
        pal_img.save(path, transparency=0)

        loaded = load_rgb_image(path)
        out = np.array(loaded)
        self.assertTrue(np.all(out[:, :8] == [255, 255, 255]))
        self.assertTrue(np.all(out[:, 8:] == [0, 180, 0]))

    def test_pre_resize_and_resize_pad_unpad_roundtrip(self):
        large = Image.new("RGB", (1200, 1800), (10, 20, 30))
        self.assertEqual(pre_resize_pil(large, 864).size, (576, 864))

        small = Image.new("RGB", (400, 600), (10, 20, 30))
        self.assertEqual(pre_resize_pil(small, 864).size, (400, 600))

        img_34 = Image.new("RGB", (600, 800), (50, 60, 70))
        padded, padding = resize_pad_pil(img_34, target_size=(576, 864), fill=0)
        self.assertEqual(padded.size, (576, 864))
        self.assertEqual(padding, (0, 48, 0, 48))
        unpadded = unpad_pil(padded, padding)
        self.assertEqual(unpadded.size, (576, 768))


if __name__ == "__main__":
    unittest.main()
