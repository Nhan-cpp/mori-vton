"""Unit tests for the MORI VTON desktop camera engine, LoRA toggling, and app syntax."""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mori_vton.demo_engine import (
    AppConfig,
    TryOnDemoEngine,
    build_comparison_strip,
    compute_portrait_crop_box,
    discover_garment_files,
    discover_lora_files,
    evaluate_detected_people,
    extract_person_pil_from_bgr,
    is_noncommercial_test_lora,
    is_valid_weights_dir,
    load_app_config,
    render_camera_preview_rgb,
    resolve_default_weights_dir,
    save_app_config,
)

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestCameraAndPoseHelpers(unittest.TestCase):
    def test_portrait_crop_landscape_frame(self):
        # 1280x720 -> centered 480x720 (exact 2:3)
        x0, y0, x1, y1 = compute_portrait_crop_box(1280, 720)
        self.assertEqual((x0, y0, x1, y1), (400, 0, 880, 720))

        # 640x480 -> centered 320x480 (exact 2:3)
        self.assertEqual(compute_portrait_crop_box(640, 480), (160, 0, 480, 480))

        # Already portrait 576x864 -> unchanged
        self.assertEqual(compute_portrait_crop_box(576, 864), (0, 0, 576, 864))

    def test_extract_person_pil_mirror_and_crop(self):
        # Left half red (BGR=[0,0,255]), right half blue (BGR=[255,0,0])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :320] = (0, 0, 255)
        frame[:, 320:] = (255, 0, 0)

        pil_mirrored = extract_person_pil_from_bgr(frame, mirror=True, crop_portrait=True)
        self.assertEqual(pil_mirrored.size, (320, 480))
        # After horizontal flip: left becomes blue RGB(0,0,255), right becomes red RGB(255,0,0)
        self.assertEqual(pil_mirrored.getpixel((10, 240)), (0, 0, 255))
        self.assertEqual(pil_mirrored.getpixel((310, 240)), (255, 0, 0))

        pil_full = extract_person_pil_from_bgr(frame, mirror=False, crop_portrait=False)
        self.assertEqual(pil_full.size, (640, 480))
        self.assertEqual(pil_full.getpixel((10, 240)), (255, 0, 0))

    def test_render_preview_with_countdown(self):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        img = render_camera_preview_rgb(frame, mirror=True, crop_portrait=True, countdown_seconds=3)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (640, 480))

    def test_evaluate_detected_people_rules(self):
        # No people
        r_empty = evaluate_detected_people(576, 864, [], "tops")
        self.assertFalse(r_empty.ok)

        # Valid full-body person
        kps = np.full((18, 2), [288.0, 400.0], dtype=np.float32)
        scores = np.full((18,), 0.9, dtype=np.float32)
        person = ((100.0, 60.0, 470.0, 800.0), kps, scores)
        r_ok = evaluate_detected_people(576, 864, [person], "tops")
        self.assertTrue(r_ok.ok)
        self.assertEqual(r_ok.people_count, 1)

        # Multi-person rejected when require_single_person=True
        r_multi = evaluate_detected_people(576, 864, [person, person], "tops", require_single_person=True)
        self.assertFalse(r_multi.ok)

        # Missing hips rejected for tops
        low_scores = scores.copy()
        low_scores[11] = 0.05
        low_scores[12] = 0.05
        r_missing_hips = evaluate_detected_people(576, 864, [((100.0, 60.0, 470.0, 800.0), kps, low_scores)], "tops")
        self.assertFalse(r_missing_hips.ok)
        self.assertTrue(any("hông" in e for e in r_missing_hips.errors))

    def test_asset_discovery_and_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Weights layout
            wdir = root / "weights"
            (wdir / "dwpose").mkdir(parents=True)
            (wdir / "model.safetensors").write_bytes(b"x")
            (wdir / "dwpose" / "yolox_l.onnx").write_bytes(b"x")
            (wdir / "dwpose" / "dw-ll_ucoco_384.onnx").write_bytes(b"x")
            self.assertTrue(is_valid_weights_dir(wdir))
            self.assertEqual(resolve_default_weights_dir(root), wdir.resolve())

            # Garments exclude model.*
            gdir = root / "garments"
            gdir.mkdir()
            Image.new("RGB", (64, 64), (200, 100, 100)).save(gdir / "shirt.png")
            Image.new("RGB", (64, 64), (100, 100, 200)).save(gdir / "model.png")
            garments = discover_garment_files(root)
            self.assertEqual([p.name for p in garments], ["shirt.png"])

            # LoRA discovery + noncommercial tag
            ldir = root / "lora"
            ldir.mkdir()
            test_lora = ldir / "viton_test_noncommercial.safetensors"
            prod_lora = ldir / "mori_prod_v1.safetensors"
            test_lora.write_bytes(b"x")
            prod_lora.write_bytes(b"x")
            loras = discover_lora_files(root)
            self.assertEqual(len(loras), 2)
            self.assertTrue(is_noncommercial_test_lora(test_lora))
            self.assertFalse(is_noncommercial_test_lora(prod_lora))

            # Config save & load
            cfg = AppConfig(weights_dir=str(wdir), lora_path=str(prod_lora), use_lora=True, num_timesteps=20)
            save_app_config(cfg, root)
            reloaded = load_app_config(root)
            self.assertEqual(reloaded.num_timesteps, 20)
            self.assertTrue(reloaded.use_lora)
            self.assertEqual(Path(reloaded.weights_dir), wdir.resolve())

    def test_comparison_strip_layout(self):
        p = Image.new("RGB", (300, 450), (10, 20, 30))
        g = Image.new("RGB", (400, 400), (240, 240, 240))
        r = Image.new("RGB", (300, 450), (50, 150, 50))
        strip = build_comparison_strip(p, g, r, panel_height=300, mode_label="Base FASHN 1.5")
        self.assertEqual(strip.mode, "RGB")
        self.assertEqual(strip.height, 300 + 34 + 12)
        self.assertGreater(strip.width, 600)

    def test_app_and_build_scripts_valid_syntax(self):
        for rel in ("apps/mori_vton_camera_app.py", "scripts/build_exe.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(source, filename=rel)


@unittest.skipUnless(HAS_TORCH, "Cần PyTorch để test LoRA toggle và TryOnDemoEngine mock")
class TestEngineLoraToggle(unittest.TestCase):
    def test_native_lora_toggle_bit_exact_base_parity(self):
        from mori_vton.lora_model import LoRAConfig, apply_lora_to_tryon_model, save_lora_weights, set_lora_enabled

        class TinyBlock(nn.Module):
            def __init__(self, d: int = 8):
                super().__init__()
                self.linear1 = nn.Linear(d, d)
                self.linear2 = nn.Linear(d, d)

            def forward(self, x):
                return self.linear2(torch.relu(self.linear1(x)))

        class TinyModel(nn.Module):
            def __init__(self, d: int = 8):
                super().__init__()
                self.single_blocks = nn.ModuleList([TinyBlock(d)])
                self.final_layer = nn.Linear(d, d)

            def forward(self, x):
                return self.final_layer(self.single_blocks[0](x))

        torch.manual_seed(0)
        model = TinyModel()
        x = torch.randn(2, 8)
        with torch.no_grad():
            base_out = model(x).clone()

        apply_lora_to_tryon_model(
            model,
            LoRAConfig(rank=4, alpha=4.0, gradient_checkpointing=False, cache_rope_pe=False, backend="native"),
        )
        # Set non-zero lora_B so LoRA actually changes output
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.fill_(0.5)
            lora_out = model(x).clone()
        self.assertGreater((lora_out - base_out).abs().max().item(), 1e-3)

        # Disable LoRA -> exact 0.0 diff from Base!
        count_off = set_lora_enabled(model, False)
        self.assertGreaterEqual(count_off, 2)
        with torch.no_grad():
            disabled_out = model(x).clone()
        self.assertEqual((disabled_out - base_out).abs().max().item(), 0.0)

        # Re-enable -> exact match with lora_out
        set_lora_enabled(model, True)
        with torch.no_grad():
            reenabled_out = model(x).clone()
        self.assertEqual((reenabled_out - lora_out).abs().max().item(), 0.0)

        # Test TryOnDemoEngine mock hot-switch Base -> LoRA -> Base + progress hook
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_file = tmp_path / "ema_weights.safetensors"
            save_lora_weights(model, ckpt_file)

            fresh_model = TinyModel()
            fresh_model.load_state_dict(
                {k.replace(".base_layer", ""): v for k, v in model.state_dict().items() if "lora_" not in k}
            )

            class FakePipeline:
                def __init__(self, m):
                    self.tryon_model = m
                    self.device = torch.device("cpu")
                    self.inference_dtype = torch.float32

                def __call__(self, *, person_image, garment_image, num_timesteps, **_kwargs):
                    z = torch.ones(1, 8)
                    for _ in range(num_timesteps):
                        z = self.tryon_model(z)
                    val = int(max(0, min(255, round(z.abs().mean().item() * 10))))
                    return SimpleNamespace(images=[Image.new("RGB", (64, 96), (val, val, val))])

            engine = TryOnDemoEngine(tmp_path)
            engine._pipeline = FakePipeline(fresh_model)

            steps_seen: list[tuple[int, int]] = []
            person = Image.new("RGB", (64, 96), (100, 100, 100))
            garment = Image.new("RGB", (64, 64), (200, 200, 200))

            res_base = engine.run_tryon(
                person_image=person,
                garment_image=garment,
                num_timesteps=4,
                use_lora=False,
                progress_cb=lambda c, t: steps_seen.append((c, t)),
            )
            self.assertEqual(steps_seen, [(1, 4), (2, 4), (3, 4), (4, 4)])
            self.assertEqual(res_base.mode_label, "Base FASHN 1.5")

            res_lora = engine.run_tryon(
                person_image=person,
                garment_image=garment,
                num_timesteps=3,
                use_lora=True,
                lora_path=ckpt_file,
            )
            self.assertIn("LoRA", res_lora.mode_label)
            self.assertTrue(engine._lora_active)

            res_base_again = engine.run_tryon(
                person_image=person,
                garment_image=garment,
                num_timesteps=4,
                use_lora=False,
            )
            self.assertEqual(res_base_again.mode_label, "Base FASHN 1.5")
            self.assertFalse(engine._lora_active)
            self.assertEqual(res_base_again.image.getpixel((0, 0)), res_base.image.getpixel((0, 0)))


if __name__ == "__main__":
    unittest.main()
