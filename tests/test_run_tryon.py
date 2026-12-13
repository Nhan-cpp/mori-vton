import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import check_person, run_tryon


class RunTryonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pairs = self.root / "pairs.csv"
        self.out = self.root / "out"
        Image.new("RGB", (512, 768)).save(self.root / "person.png")
        Image.new("RGB", (256, 512)).save(self.root / "garment.png")

    def write_pairs(self, *rows):
        self.pairs.write_text("id,person,garment,category,garment_photo_type\n" + "\n".join(rows),
                              encoding="utf-8-sig")

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            run_tryon.main(["--pairs", str(self.pairs), *args])
        return out.getvalue()

    def test_invalid_or_duplicate_id_is_rejected(self):
        for ids in [("look/01",), ("CON",), ("Look", "look")]:
            with self.subTest(ids=ids):
                self.write_pairs(*(f"{item},person.png,garment.png,tops,model" for item in ids))
                with self.assertRaisesRegex(ValueError, "id"):
                    run_tryon.read_pairs(self.pairs)

    def test_manifest_supports_bom_and_defaults_to_model(self):
        self.pairs.write_text("id,person,garment,category\náo-01,person.png,garment.png,tops\n",
                              encoding="utf-8-sig")
        (row,) = run_tryon.read_pairs(self.pairs)
        self.assertEqual(row["id"], "áo-01")
        self.assertEqual(row["garment_photo_type"], "model")

    def test_preflight_warns_about_small_garment_without_loading_model(self):
        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        with patch.dict(sys.modules, {"fashn_vton": None}):
            output = self.invoke("--validate-only", "--parser-free")
        self.assertIn("512 px", output)
        self.assertFalse(self.out.exists())

    def test_preflight_rejects_bad_image_and_incompatible_parser_free_rows(self):
        (self.root / "broken.png").write_text("not an image", encoding="utf-8")
        cases = [
            ("a,person.png,broken.png,tops,flat-lay", (), "broken.png"),
            ("a,person.png,garment.png,tops,model", ("--parser-free",), "flat-lay"),
            ("a,person.png,garment.png,tops,flat-lay",
             ("--parser-free", "--no-segmentation-free"), "--no-segmentation-free"),
            ("a,person.png,garment.png,tops,flat-lay", ("--limit", "1"), "--limit"),
        ]
        for row, options, expected in cases:
            with self.subTest(row=row, options=options):
                self.write_pairs(row)
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
                    self.invoke("--validate-only", *options)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(expected, err.getvalue())

    def test_parser_free_flag_is_passed_to_pipeline_and_recorded(self):
        class Pipeline:
            def __init__(self, *, weights_dir, device, allow_human_parser):
                if allow_human_parser:
                    raise AssertionError("parser enabled")
                self.device = device
                self.inference_dtype = "float32"

            def __call__(self, **kwargs):
                return SimpleNamespace(images=[kwargs["person_image"]])

        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        fashn = SimpleNamespace(TryOnPipeline=Pipeline, __version__="1.5.0+mori.1")
        with patch.dict(sys.modules, {"fashn_vton": fashn}):
            self.invoke("--parser-free", "--no-check", "--weights-dir", str(self.root),
                        "--device", "cpu", "--out", str(self.out))
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(run["params"]["parser_free"])
        self.assertEqual(run["params"]["dtype"], "float32")
        self.assertEqual(run["fashn_version"], "1.5.0+mori.1")
        self.assertEqual(run["results"][0]["garment_photo_type"], "flat-lay")
        self.assertTrue(run["results"][0]["garment_check_warnings"])
        self.assertTrue((self.out / "a.png").is_file())

    def test_all_rejected_pairs_are_logged_without_loading_model(self):
        self.write_pairs("a,person.png,garment.png,tops,model")
        rejected = check_person.CheckResult(False, errors=["Không thấy người"])
        with patch.object(check_person, "check_rows", return_value={"a": rejected}), patch.dict(
            sys.modules, {"fashn_vton": None, "check_person": check_person},
        ):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--weights-dir", str(self.root), "--out", str(self.out))
        self.assertEqual(exc.exception.code, "Không còn cặp nào để chạy.")
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["skipped"], [{"id": "a", "errors": ["Không thấy người"]}])
        self.assertEqual(run["results"], [])
        self.assertIsNone(run["model_load_seconds"])

    def test_parser_free_rejects_a_detected_bystander_before_loading_pipeline(self):
        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        primary = check_person.Person((80, 30, 430, 740), np.full((133, 2), 256), np.ones(133))
        bystander = check_person.Person((0, 30, 40, 100), primary.keypoints, primary.scores)
        with patch.object(check_person, "PersonDetector", return_value=lambda _: [primary, bystander]), patch.dict(
            sys.modules, {"fashn_vton": None, "check_person": check_person},
        ):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--weights-dir", str(self.root), "--out", str(self.out), "--parser-free")
        self.assertEqual(exc.exception.code, "Không còn cặp nào để chạy.")
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(run["person_check_requires_single"])
        self.assertIn("chỉ còn một người", run["skipped"][0]["errors"][0])

    def test_resume_skips_completed_pairs_and_rejects_mismatched_params(self):
        called_ids = []

        class Pipeline:
            def __init__(self, *, weights_dir, device):
                self.device = device
                self.inference_dtype = "float32"

            def __call__(self, **kwargs):
                called_ids.append(kwargs["category"])
                return SimpleNamespace(images=[kwargs["person_image"]])

        self.write_pairs(
            "a,person.png,garment.png,tops,flat-lay",
            "b,person.png,garment.png,bottoms,flat-lay",
        )
        # Giả lập batch đã chạy xong cặp 'a'
        self.out.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 768)).save(self.out / "a.png")
        (self.out / "run.json").write_text(json.dumps({
            "params": {
                "num_timesteps": 30, "guidance_scale": 1.5, "seed": 42,
                "segmentation_free": True, "parser_free": False, "device": "cpu", "dtype": "float32",
            },
            "person_check": False,
            "person_check_requires_single": False,
            "results": [{"id": "a", "category": "tops", "output": "a.png", "seconds": 1.0}],
            "skipped": [],
        }), encoding="utf-8")

        fashn = SimpleNamespace(TryOnPipeline=Pipeline, __version__="1.5.0")
        with patch.dict(sys.modules, {"fashn_vton": fashn}):
            self.invoke("--resume", "--no-check", "--weights-dir", str(self.root),
                        "--device", "cpu", "--out", str(self.out))
        self.assertEqual(called_ids, ["bottoms"])
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in run["results"]], ["a", "b"])
        self.assertTrue((self.out / "b.png").is_file())

        # Tham số lệch (--seed 99) phải bị từ chối khi --resume
        with patch.dict(sys.modules, {"fashn_vton": fashn}), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--resume", "--no-check", "--seed", "99",
                            "--weights-dir", str(self.root), "--device", "cpu", "--out", str(self.out))
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("seed", err.getvalue())

    def test_lora_checkpoint_flag_loads_peft_format_weights_and_guards_resume(self):
        import torch
        from safetensors.torch import save_file
        from torch import nn

        class MiniAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv = nn.Linear(16, 48)
                self.proj = nn.Linear(16, 16)

        class MiniDouble(nn.Module):
            def __init__(self):
                super().__init__()
                self.img_attn = MiniAttn()
                self.txt_attn = MiniAttn()

        class MiniSingle(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(16, 32)
                self.linear2 = nn.Linear(32, 16)

        class MiniTryOnModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_shape = (32, 32)
                self.patch_size = 4
                self.double_blocks = nn.ModuleList([MiniDouble()])
                self.single_blocks = nn.ModuleList([MiniSingle()])

        # Tạo checkpoint mô phỏng đúng cấu trúc lưu trên Kaggle (PEFT keys + training_state.pt)
        ckpt_dir = self.root / "checkpoint-000200"
        ckpt_dir.mkdir()
        rank = 4
        peft_ema = {
            "double_blocks.0.img_attn.qkv.lora_A.default.weight": torch.full((rank, 16), 0.1),
            "double_blocks.0.img_attn.qkv.lora_B.default.weight": torch.full((48, rank), 0.2),
            "double_blocks.0.img_attn.proj.lora_A.default.weight": torch.full((rank, 16), 0.1),
            "double_blocks.0.img_attn.proj.lora_B.default.weight": torch.full((16, rank), 0.2),
            "double_blocks.0.txt_attn.qkv.lora_A.default.weight": torch.full((rank, 16), 0.1),
            "double_blocks.0.txt_attn.qkv.lora_B.default.weight": torch.full((48, rank), 0.2),
            "double_blocks.0.txt_attn.proj.lora_A.default.weight": torch.full((rank, 16), 0.1),
            "double_blocks.0.txt_attn.proj.lora_B.default.weight": torch.full((16, rank), 0.2),
            "single_blocks.0.linear1.lora_A.default.weight": torch.full((rank, 16), 0.1),
            "single_blocks.0.linear1.lora_B.default.weight": torch.full((32, rank), 0.2),
            "single_blocks.0.linear2.lora_A.default.weight": torch.full((rank, 32), 0.1),
            "single_blocks.0.linear2.lora_B.default.weight": torch.full((16, rank), 0.2),
        }
        peft_raw = {k: v * 2.0 for k, v in peft_ema.items()}
        save_file(peft_ema, str(ckpt_dir / "ema_weights.safetensors"))
        save_file(peft_raw, str(ckpt_dir / "lora_weights.safetensors"))
        torch.save({"global_step": 200, "config": {"lora": {"rank": 4, "alpha": 8.0, "train_patch_mixer": False}}}, ckpt_dir / "training_state.pt")

        created_models = []

        class Pipeline:
            def __init__(self, *, weights_dir, device, allow_human_parser=True):
                self.device = device
                self.inference_dtype = torch.float32
                self.tryon_model = MiniTryOnModel()
                created_models.append(self.tryon_model)

            def __call__(self, **kwargs):
                return SimpleNamespace(images=[kwargs["person_image"]])

        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        fashn = SimpleNamespace(TryOnPipeline=Pipeline, __version__="1.5.0")
        with patch.dict(sys.modules, {"fashn_vton": fashn}):
            self.invoke(
                "--parser-free", "--no-check",
                "--weights-dir", str(self.root),
                "--lora-checkpoint", str(ckpt_dir),
                "--lora-weights-mode", "ema",
                "--device", "cpu",
                "--out", str(self.out),
            )

        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["lora"]["weights_mode"], "ema")
        self.assertEqual(run["lora"]["rank"], 4)
        self.assertEqual(run["lora"]["alpha"], 8.0)
        self.assertEqual(run["lora"]["global_step"], 200)
        self.assertEqual(run["lora"]["loaded_tensors"], 12)
        self.assertEqual(run["params"]["lora_weights_mode"], "ema")
        self.assertTrue(run["params"]["lora_checkpoint"].endswith("ema_weights.safetensors"))

        # Kiểm tra trọng số đã nạp đúng giá trị EMA (0.2) và ở trạng thái eval (không mở grad)
        qkv_mod = created_models[0].double_blocks[0].img_attn.qkv
        lora_b = getattr(qkv_mod, "lora_B")
        tensor_b = lora_b["default"].weight if isinstance(lora_b, nn.ModuleDict) else lora_b
        self.assertTrue(torch.allclose(tensor_b.detach(), torch.full_like(tensor_b, 0.2)))
        self.assertFalse(tensor_b.requires_grad)

        # --resume đổi sang không có LoRA (base) phải bị từ chối để tránh trộn kết quả Base và LoRA
        with patch.dict(sys.modules, {"fashn_vton": fashn}), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as exc:
                self.invoke(
                    "--resume", "--parser-free", "--no-check",
                    "--weights-dir", str(self.root), "--device", "cpu", "--out", str(self.out),
                )
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("lora_checkpoint", err.getvalue())
