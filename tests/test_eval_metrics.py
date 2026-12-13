import importlib.util
import io
import json
import shutil
import sys
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import eval_metrics


class EvalMetricsTest(unittest.TestCase):
    def setUp(self):
        # Dùng quyền kế thừa từ workspace để Python 3.12 chạy được trong sandbox Windows.
        self.root = Path.cwd() / f"eval-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.pairs = self.root / "pairs.csv"
        self.out = self.root / "out"
        self.out.mkdir()
        self.real = self.root / "real"
        self.real.mkdir()
        for path in (
            self.root / "target.png", self.out / "a.png", self.out / "b.png",
            self.out / "c.png", self.real / "real.png",
        ):
            Image.fromarray(np.full((9, 5), 81, dtype=np.uint8)).save(path)
        (self.out / "run.json").write_text(json.dumps({
            "results": [{"id": item} for item in "abc"],
        }), encoding="utf-8")
        self.pairs.write_text(
            "id,person,garment,category,garment_photo_type,target\n"
            "a,person.png,garment.png,tops,model,target.png\n"
            "b,person.png,garment.png,tops,flat-lay,\n"
            "c,person.png,garment.png,bottoms,model,\n"
            "d,person.png,garment.png,bottoms,model,\n",
            encoding="utf-8-sig",
        )

    def test_csv_resolves_target_and_classifies_empty_cell(self):
        rows = eval_metrics.read_pairs(self.pairs)
        self.assertEqual(rows["a"]["target"], self.root / "target.png")
        self.assertIsNone(rows["b"]["target"])

    def test_csv_without_optional_columns(self):
        self.pairs.write_text(
            "id,person,garment,category\n"
            "a,person.png,garment.png,tops\n", encoding="utf-8",
        )
        row = eval_metrics.read_pairs(self.pairs)["a"]
        self.assertIsNone(row["target"])
        self.assertEqual(row["garment_photo_type"], "model")

    def test_csv_rejects_ids_that_would_collide_in_the_runner(self):
        self.pairs.write_text(
            "id,person,garment,category\n"
            "Look,person.png,garment.png,tops\n"
            "look,person.png,garment.png,tops\n", encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "id trùng"):
            eval_metrics.read_pairs(self.pairs)

    def test_resize_returns_rgb_uint8_in_height_width_order(self):
        pixels = eval_metrics.load_distribution_image(self.root / "target.png")
        self.assertEqual(pixels.shape, (864, 576, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        # (5, 9) fit vào (576, 864) -> (480, 864) + pad trái/phải 48 px bằng 0
        self.assertTrue(np.all(pixels[:, 48:528] == 81))
        self.assertTrue(np.all(pixels[:, :48] == 0))
        self.assertTrue(np.all(pixels[:, 528:] == 0))

    def test_paired_3_to_4_keeps_generated_unpadded_size_without_padding(self):
        gen_path = self.root / "gen_34.png"
        tgt_path = self.root / "tgt_34.png"
        # generated đã unpad: 576×768 (3:4), target gốc: 768×1024 (3:4)
        Image.new("RGB", (576, 768), color=(120, 140, 160)).save(gen_path)
        Image.new("RGB", (768, 1024), color=(120, 140, 160)).save(tgt_path)
        gen_np, tgt_np = eval_metrics.load_paired_images(gen_path, tgt_path)
        self.assertEqual(gen_np.shape, (768, 576, 3))
        self.assertEqual(tgt_np.shape, (768, 576, 3))
        self.assertTrue(np.array_equal(gen_np, tgt_np))
        # Không có viền đệm đen 0
        self.assertTrue(np.all(gen_np[:, :, 0] == 120))

    def test_paired_rejects_aspect_ratio_mismatch_over_2_percent(self):
        gen_path = self.root / "gen_23.png"
        tgt_path = self.root / "tgt_34.png"
        Image.new("RGB", (576, 864), color=(100, 100, 100)).save(gen_path)
        Image.new("RGB", (768, 1024), color=(100, 100, 100)).save(tgt_path)
        with self.assertRaisesRegex(ValueError, "tỉ lệ khung hình"):
            eval_metrics.load_paired_images(gen_path, tgt_path)

    def test_csv_strict_rejects_duplicate_headers_and_extra_columns(self):
        self.pairs.write_text(
            "id,person,garment,category,category\n"
            "a,person.png,garment.png,tops,tops\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "trùng"):
            eval_metrics.read_pairs(self.pairs)

        self.pairs.write_text(
            "id,person,garment,category\n"
            "a,person.png,garment.png,tops,extra\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "nhiều giá trị"):
            eval_metrics.read_pairs(self.pairs)

    def test_groups_use_run_ids_and_split_category_and_mode(self):
        pairs = eval_metrics.read_pairs(self.pairs)
        groups = eval_metrics.group_results(eval_metrics.read_run_outputs(self.out, pairs), pairs)
        self.assertEqual(groups, {
            ("tops", "paired"): [(self.out / "a.png", self.root / "target.png")],
            ("tops", "unpaired"): [(self.out / "b.png", None)],
            ("bottoms", "unpaired"): [(self.out / "c.png", None)],
        })

    def test_kid_subset_respects_both_sample_counts(self):
        # subset_size phải nhỏ hơn hẳn min(generated, real) và >= 2 để an toàn với TorchMetrics KID
        self.assertEqual(eval_metrics.kid_subset_size(100, 15, 15), 14)
        self.assertEqual(eval_metrics.kid_subset_size(10, 15, 15), 10)
        self.assertEqual(eval_metrics.kid_subset_size(100, 10, 3), 2)
        self.assertEqual(eval_metrics.kid_subset_size(100, 4, 10), 3)
        self.assertIsNone(eval_metrics.kid_subset_size(100, 2, 2))
        self.assertIsNone(eval_metrics.kid_subset_size(100, 1, 3))

    def test_cli_writes_grouped_report(self):
        results = [{
            "category": "tops", "mode": "paired", "generated_count": 1,
            "ssim": 1.0, "lpips": 0.0, "fid": None, "kid_mean": None,
        }]
        with patch("sys.stdout", new_callable=io.StringIO) as stdout, redirect_stderr(io.StringIO()) as stderr, patch.object(
            eval_metrics, "measure_groups", return_value=results,
        ):
            eval_metrics.main([
                "--run-dir", str(self.out), "--pairs", str(self.pairs),
                "--real-dir", str(self.real),
            ])
        report = json.loads((self.out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["resize"]["width"], 576)
        self.assertTrue(report["resize"]["preserve_aspect_ratio"])
        self.assertTrue(report["resize"]["pad"])
        self.assertFalse(report["paired_alignment"]["pad"])
        self.assertEqual(report["real_count"], 1)
        self.assertEqual(report["groups"][0]["ssim"], 1.0)
        self.assertIn("Chế độ", stdout.getvalue())
        self.assertIn("--real-by-category", stderr.getvalue())

    def test_cli_in_category_mode_uses_category_references_and_reports_coverage(self):
        tops = self.real / "tops"
        bottoms = self.real / "bottoms"
        tops.mkdir()
        bottoms.mkdir()
        for path in (tops / "top-01.png", tops / "top-02.png", bottoms / "bottom-01.png"):
            Image.new("RGB", (8, 12)).save(path)
        with self.pairs.open("a", encoding="utf-8") as file:
            file.write("e,person.png,garment.png,one-pieces,flat-lay,\n")

        with redirect_stdout(io.StringIO()), patch.object(eval_metrics, "measure_groups", return_value=[]) as measure:
            eval_metrics.main(["--run-dir", str(self.out), "--pairs", str(self.pairs),
                               "--real-dir", str(self.real), "--real-by-category"])

        self.assertEqual(measure.call_args.args[1], {
            "bottoms": [bottoms / "bottom-01.png"],
            "tops": [tops / "top-01.png", tops / "top-02.png"],
        })
        report = json.loads((self.out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["real_count"], 3)
        self.assertEqual(report["real_count_by_category"], {"bottoms": 1, "tops": 2})
        self.assertEqual(report["coverage"], {"expected": 5, "generated": 3, "missing": 2})
        self.assertIn({"category": "one-pieces", "mode": "unpaired", "expected": 1, "generated": 0},
                      report["coverage_by_group"])

    def test_cli_category_layout_rejects_missing_reference_instead_of_using_shared(self):
        tops = self.real / "tops"
        tops.mkdir()
        shutil.copyfile(self.real / "real.png", tops / "top.png")
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
            eval_metrics.main(["--run-dir", str(self.out), "--pairs", str(self.pairs),
                               "--real-dir", str(self.real), "--real-by-category"])
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("bottoms", stderr.getvalue())
        self.assertFalse((self.out / "metrics.json").exists())

    def make_comparison_run(self, ids):
        other = self.root / "other"
        other.mkdir()
        for pair_id in ids:
            shutil.copyfile(self.real / "real.png", other / f"{pair_id}.png")
        (other / "run.json").write_text(json.dumps({"results": [{"id": item} for item in ids]}), encoding="utf-8")
        return other

    def test_cli_comparison_rejects_equal_counts_with_different_ids(self):
        other = self.make_comparison_run("abd")
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
            eval_metrics.main(["--run-dir", str(self.out), "--pairs", str(self.pairs),
                               "--real-dir", str(self.real), "--compare-run-dir", str(other)])
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("Chỉ có ở lượt đang đo: c", stderr.getvalue())
        self.assertIn("Chỉ có ở lượt đối chiếu: d", stderr.getvalue())
        self.assertFalse((self.out / "metrics.json").exists())

    def test_cli_comparison_accepts_the_same_ids_in_different_order(self):
        other = self.make_comparison_run("cba")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.object(
            eval_metrics, "measure_groups", return_value=[],
        ):
            eval_metrics.main(["--run-dir", str(self.out), "--pairs", str(self.pairs),
                               "--real-dir", str(self.real), "--compare-run-dir", str(other)])
        report = json.loads((self.out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["compare_run_dir"], str(other))

    def test_cli_reports_zero_coverage_for_a_fully_rejected_run(self):
        (self.out / "run.json").write_text('{"results": []}', encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            eval_metrics.main(["--run-dir", str(self.out), "--pairs", str(self.pairs),
                               "--real-dir", str(self.real), "--real-by-category"])
        report = json.loads((self.out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["coverage"], {"expected": 4, "generated": 0, "missing": 4})
        self.assertEqual(report["groups"], [])

    def test_read_comparison_rejects_a_logged_id_with_a_missing_image(self):
        other = self.make_comparison_run("abc")
        (other / "b.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "b.png"):
            eval_metrics.read_run_outputs(other, eval_metrics.read_pairs(self.pairs))

    def test_read_comparison_rejects_inconsistent_photo_type(self):
        other = self.make_comparison_run("abc")
        report_path = other / "run.json"
        run = json.loads(report_path.read_text(encoding="utf-8"))
        run["results"][0]["garment_photo_type"] = "flat-lay"
        report_path.write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "garment_photo_type"):
            eval_metrics.read_run_outputs(other, eval_metrics.read_pairs(self.pairs))

    def test_missing_torch_error_names_requirements_file(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-eval.txt"):
                eval_metrics.measure_groups({}, {}, 100)

    def test_measure_groups_caches_real_features_across_paired_and_unpaired(self):
        import torch
        from types import SimpleNamespace

        # Tạo 3 ảnh paired + 3 ảnh unpaired cùng category 'tops', và 3 ảnh thật để cả FID và KID cùng chạy
        for name in ("p1.png", "p2.png", "p3.png", "u1.png", "u2.png", "u3.png", "r1.png", "r2.png", "r3.png"):
            Image.new("RGB", (576, 768), (90, 100, 110)).save(self.root / name)

        real_update_calls = []

        class FakeFID:
            def __init__(self, feature=2048, reset_real_features=False):
                self.reset_real_features = reset_real_features

            def to(self, device):
                return self

            def eval(self):
                return self

            def set_dtype(self, dtype):
                return self

            def update(self, img, real):
                if real:
                    real_update_calls.append(img.shape)

            def reset(self):
                pass

            def compute(self):
                return torch.tensor(1.23)

        class FakeKID(FakeFID):
            def __init__(self, subsets=100, subset_size=2, reset_real_features=False):
                super().__init__(reset_real_features=reset_real_features)
                self.subset_size = subset_size

            def compute(self):
                return torch.tensor(0.01), torch.tensor(0.002)

        class FakeLPIPS:
            def __init__(self, net_type="alex", normalize=True):
                pass

            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, a, b):
                return torch.tensor(0.0)

            def reset(self):
                pass

        fake_modules = {
            "torch_fidelity": SimpleNamespace(),
            "torchmetrics": SimpleNamespace(),
            "torchmetrics.functional": SimpleNamespace(),
            "torchmetrics.functional.image": SimpleNamespace(
                structural_similarity_index_measure=lambda a, b, data_range=1.0: torch.tensor(1.0)
            ),
            "torchmetrics.image": SimpleNamespace(),
            "torchmetrics.image.fid": SimpleNamespace(FrechetInceptionDistance=FakeFID),
            "torchmetrics.image.kid": SimpleNamespace(KernelInceptionDistance=FakeKID),
            "torchmetrics.image.lpip": SimpleNamespace(LearnedPerceptualImagePatchSimilarity=FakeLPIPS),
        }
        groups = {
            ("tops", "paired"): [
                (self.root / "p1.png", self.root / "p1.png"),
                (self.root / "p2.png", self.root / "p2.png"),
                (self.root / "p3.png", self.root / "p3.png"),
            ],
            ("tops", "unpaired"): [
                (self.root / "u1.png", None),
                (self.root / "u2.png", None),
                (self.root / "u3.png", None),
            ],
        }
        reals = {"tops": [self.root / "r1.png", self.root / "r2.png", self.root / "r3.png"]}
        with patch.dict(sys.modules, fake_modules):
            results = eval_metrics.measure_groups(groups, reals, 100, device="cpu")

        self.assertEqual(len(results), 2)
        # 3 ảnh real × 2 metric (FID + KID) = 6 lần update cho CẢ HAI nhóm (paired + unpaired) nhờ cache!
        self.assertEqual(len(real_update_calls), 6)
        self.assertAlmostEqual(results[0]["ssim"], 1.0)
        self.assertAlmostEqual(results[0]["fid"], 1.23, places=5)
        self.assertAlmostEqual(results[1]["fid"], 1.23, places=5)
        self.assertEqual(results[0]["kid_subset_size"], 2)
        self.assertIsNotNone(results[0]["distribution_note"])

    def test_kid_small_n_and_compute_failure_degrade_safely_without_crash(self):
        import torch
        from types import SimpleNamespace

        for i in range(15):
            Image.new("RGB", (576, 768), (80 + i, 90, 100)).save(self.root / f"s{i:02d}.png")

        observed_subsets = []

        class FakeFID:
            def __init__(self, feature=2048, reset_real_features=False):
                pass
            def to(self, device): return self
            def eval(self): return self
            def set_dtype(self, dtype): return self
            def update(self, img, real): pass
            def reset(self): pass
            def compute(self): return torch.tensor(12.5)

        class StrictKID(FakeFID):
            def __init__(self, subsets=100, subset_size=100, reset_real_features=False):
                self.subset_size = subset_size
                self.real_n = 0
                self.fake_n = 0
            def update(self, img, real):
                if real: self.real_n += 1
                else: self.fake_n += 1
            def reset(self):
                self.fake_n = 0
            def compute(self):
                observed_subsets.append(self.subset_size)
                # Mô phỏng kiểm tra nghiêm ngặt subset_size < n_samples
                if self.subset_size >= self.real_n or self.subset_size >= self.fake_n:
                    raise ValueError("subset_size should be smaller than number of samples")
                return torch.tensor(0.015), torch.tensor(0.003)

        class FailingKID(StrictKID):
            def compute(self):
                raise ValueError("degenerate small sample")

        class FakeLPIPS:
            def __init__(self, net_type="alex", normalize=True): pass
            def to(self, device): return self
            def eval(self): return self
            def __call__(self, a, b): return torch.tensor(0.05)
            def reset(self): pass

        paths = [self.root / f"s{i:02d}.png" for i in range(15)]
        groups = {("tops", "paired"): [(p, p) for p in paths]}
        reals = {"tops": paths}

        def make_mods(kid_cls):
            return {
                "torch_fidelity": SimpleNamespace(),
                "torchmetrics": SimpleNamespace(),
                "torchmetrics.functional": SimpleNamespace(),
                "torchmetrics.functional.image": SimpleNamespace(
                    structural_similarity_index_measure=lambda a, b, data_range=1.0: torch.tensor(0.95)
                ),
                "torchmetrics.image": SimpleNamespace(),
                "torchmetrics.image.fid": SimpleNamespace(FrechetInceptionDistance=FakeFID),
                "torchmetrics.image.kid": SimpleNamespace(KernelInceptionDistance=kid_cls),
                "torchmetrics.image.lpip": SimpleNamespace(LearnedPerceptualImagePatchSimilarity=FakeLPIPS),
            }

        # 1) n=15 -> tự hạ kid_subset_size=14, không crash, có ghi chú tập mẫu nhỏ
        with patch.dict(sys.modules, make_mods(StrictKID)):
            (res_ok,) = eval_metrics.measure_groups(groups, reals, 100, device="cpu")
        self.assertEqual(observed_subsets, [14])
        self.assertEqual(res_ok["kid_subset_size"], 14)
        self.assertAlmostEqual(res_ok["kid_mean"], 0.015, places=5)
        self.assertAlmostEqual(res_ok["fid"], 12.5, places=5)
        self.assertIn("n=15", res_ok["distribution_note"])

        # 2) Nếu KID vẫn lỗi runtime/ValueError -> ghi null + cảnh báo thay vì crash
        with patch.dict(sys.modules, make_mods(FailingKID)):
            (res_fail,) = eval_metrics.measure_groups(groups, reals, 100, device="cpu")
        self.assertIsNone(res_fail["kid_mean"])
        self.assertIsNone(res_fail["kid_std"])
        self.assertAlmostEqual(res_fail["fid"], 12.5, places=5)
        self.assertIn("Không thể tính KID", res_fail["distribution_note"])

    @unittest.skipUnless(
        all(importlib.util.find_spec(pkg) for pkg in ("torch", "torchmetrics")),
        "cần torch và torchmetrics",
    )
    def test_ssim_identical_images(self):
        import torch

        group = {("tops", "paired"): [(self.out / "a.png", self.root / "target.png")]}
        # Chạy SSIM thật, thay LPIPS bằng giá trị giả để tránh tải trọng số.
        with patch("torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity") as lpips:
            lpips.return_value.eval.return_value.return_value = torch.tensor(0.0)
            (result,) = eval_metrics.measure_groups(group, {"tops": [self.real / "real.png"]}, 100)
        self.assertAlmostEqual(result["ssim"], 1.0, places=5)
        self.assertIsNone(result["fid"])
        self.assertIsNone(result["kid_mean"])
