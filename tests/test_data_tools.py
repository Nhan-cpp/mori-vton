import ast
import csv
import io
import json
import shutil
import sys
import unittest
import uuid
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import build_pseudo_triplets, package_kaggle, precompute_pose_cache, split_dataset

REPO = Path(__file__).resolve().parents[1]


class SplitDatasetTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"split-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def write_manifest(self, rows):
        path = self.root / "manifest.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["pair_id", "person_id", "garment_id", "category"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_zero_leakage_across_person_and_garment_components(self):
        # 5 thành phần liên thông độc lập, mỗi thành phần có nhiều cặp chia sẻ person/garment nội bộ
        rows = []
        idx = 0
        for comp in range(5):
            persons = [f"p{comp}_a", f"p{comp}_b"]
            garments = [f"g{comp}_1", f"g{comp}_2"]
            for p in persons:
                for g in garments:
                    idx += 1
                    rows.append({
                        "pair_id": f"pair_{idx}",
                        "person_id": p,
                        "garment_id": g,
                        "category": "tops" if comp % 2 == 0 else "bottoms",
                    })
        manifest = self.write_manifest(rows)
        out_dir = self.root / "splits"
        with redirect_stdout(io.StringIO()):
            split_dataset.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--val-ratio", "0.2", "--seed", "42"])

        _, train_rows = split_dataset.read_manifest(out_dir / "train.csv")
        _, val_rows = split_dataset.read_manifest(out_dir / "val.csv")
        self.assertEqual(len(train_rows) + len(val_rows), len(rows))
        self.assertTrue({r["person_id"] for r in train_rows}.isdisjoint({r["person_id"] for r in val_rows}))
        self.assertTrue({r["garment_id"] for r in train_rows}.isdisjoint({r["garment_id"] for r in val_rows}))
        summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["zero_leakage_verified"])
        self.assertEqual(summary["dropped_count"], 0)

    def test_dense_graph_requires_drop_bridge_flag_and_still_enforces_zero_leakage(self):
        # Đồ thị đầy đủ 4 người × 4 áo = 1 thành phần liên thông duy nhất
        rows = [
            {"pair_id": f"p{i}_g{j}", "person_id": f"p{i}", "garment_id": f"g{j}", "category": "tops"}
            for i in range(4) for j in range(4)
        ]
        with self.assertRaisesRegex(ValueError, "1 thành phần liên thông"):
            split_dataset.split_zero_leakage(rows, val_ratio=0.25, seed=7, drop_bridge_rows=False)

        train_rows, val_rows, dropped, num_comp = split_dataset.split_zero_leakage(
            rows, val_ratio=0.25, seed=7, drop_bridge_rows=True,
        )
        self.assertEqual(num_comp, 1)
        self.assertGreater(len(dropped), 0)
        split_dataset.assert_zero_leakage(train_rows, val_rows)


class PseudoTripletsAndPoseCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"phaseb-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        for idx, name in enumerate(("t1.png", "t2.png", "g1.png", "g2.png", "donor_top.png")):
            Image.new("RGB", (600, 900), (80 + idx * 20, 120, 130)).save(self.root / name)

    def test_build_pseudo_triplets_resume_and_schema(self):
        targets_csv = self.root / "targets.csv"
        donors_csv = self.root / "donors.csv"
        targets_csv.write_text(
            "sample_id,person_id,garment_id,target_image,garment_image,category,garment_photo_type\n"
            "s1,p1,g1,t1.png,g1.png,tops,flat-lay\n"
            "s2,p2,g2,t2.png,g2.png,tops,flat-lay\n",
            encoding="utf-8",
        )
        donors_csv.write_text(
            "donor_id,garment_image,category,garment_photo_type\n"
            "g1,g1.png,tops,flat-lay\n"
            "d_alt,donor_top.png,tops,flat-lay\n",
            encoding="utf-8",
        )
        calls = []

        class FakePipeline:
            def __init__(self, *, weights_dir, device, allow_human_parser=True):
                self.device = device or "cpu"
                self.inference_dtype = "float32"

            def __call__(self, **kwargs):
                calls.append(kwargs["seed"])
                return SimpleNamespace(images=[Image.new("RGB", (576, 864), (50, 60, 70))])

        out_dir = self.root / "triplets_out"
        fake_fashn = SimpleNamespace(TryOnPipeline=FakePipeline, __version__="1.5.0+mori.1")
        with patch.dict(sys.modules, {"fashn_vton": fake_fashn}), redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--targets-csv", str(targets_csv), "--donors-csv", str(donors_csv),
                "--out-dir", str(out_dir), "--weights-dir", str(self.root),
                "--parser-free", "--device", "cpu",
            ])
        self.assertEqual(len(calls), 2)
        with (out_dir / "triplets.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0].keys()), build_pseudo_triplets.TRIPLET_COLUMNS)
        self.assertEqual(rows[0]["qa_status"], "pending")
        self.assertNotEqual((out_dir / rows[0]["ca_image"]).resolve(), (out_dir / rows[0]["target_image"]).resolve())

        # --resume không chạy lại 2 cặp đã xong
        with patch.dict(sys.modules, {"fashn_vton": fake_fashn}), redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--targets-csv", str(targets_csv), "--donors-csv", str(donors_csv),
                "--out-dir", str(out_dir), "--weights-dir", str(self.root),
                "--parser-free", "--device", "cpu", "--resume",
            ])
        self.assertEqual(len(calls), 2)

        # Kiểm tra chuỗi Cell 2 -> Cell 3 (cột Kaggle không có sample_id, donor dùng garment_id)
        # và kiểm tra split_dataset rebase đúng đường dẫn ca_image sang thư mục splits/
        kaggle_targets = self.root / "viton_targets.csv"
        kaggle_donors = self.root / "viton_donors.csv"
        kaggle_targets.write_text(
            "person_id,garment_id,target_image,garment_image,category,garment_photo_type\n"
            f"00001_00,00001_00,{(self.root / 't1.png').as_posix()},{(self.root / 'g1.png').as_posix()},tops,flat-lay\n"
            f"00002_00,00002_00,{(self.root / 't2.png').as_posix()},{(self.root / 'g2.png').as_posix()},tops,flat-lay\n",
            encoding="utf-8",
        )
        kaggle_donors.write_text(
            "garment_id,garment_image,category,garment_photo_type\n"
            f"00001_00,{(self.root / 'g1.png').as_posix()},tops,flat-lay\n"
            f"00099_00,{(self.root / 'donor_top.png').as_posix()},tops,flat-lay\n",
            encoding="utf-8",
        )
        kaggle_triplets = self.root / "kaggle_triplets"
        with patch.dict(sys.modules, {"fashn_vton": fake_fashn}), redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--targets-csv", str(kaggle_targets), "--donors-csv", str(kaggle_donors),
                "--out-dir", str(kaggle_triplets), "--weights-dir", str(self.root),
                "--parser-free", "--device", "cpu",
            ])
        splits_dir = self.root / "kaggle_splits"
        with redirect_stdout(io.StringIO()):
            split_dataset.main([
                "--manifest", str(kaggle_triplets / "triplets.csv"),
                "--out-dir", str(splits_dir), "--val-ratio", "0.5", "--seed", "42",
            ])
        # Đường dẫn trong splits/train.csv và splits/val.csv phải tồn tại thật khi precompute_pose_cache đọc
        found_paths = precompute_pose_cache.collect_images_needing_pose(
            [splits_dir / "train.csv", splits_dir / "val.csv"]
        )
        self.assertEqual(len(found_paths), 2)
        self.assertTrue(all(p.is_file() for p in found_paths))

    def test_precompute_pose_cache_deduplicates_and_skips_flat_lay_garments(self):
        manifest = self.root / "triplets.csv"
        manifest.write_text(
            "pair_id,person_id,garment_id,ca_image,garment_image,target_image,category,garment_photo_type,qa_status\n"
            "a,p1,g1,t1.png,g1.png,t2.png,tops,flat-lay,approved\n"
            "b,p1,g2,t1.png,g2.png,t2.png,tops,model,approved\n",
            encoding="utf-8",
        )
        paths = precompute_pose_cache.collect_images_needing_pose([manifest])
        # t1.png (dedup) + g2.png (model); g1.png (flat-lay) KHÔNG cần DWPose
        self.assertEqual(set(paths), {(self.root / "t1.png").resolve(), (self.root / "g2.png").resolve()})

        extract_calls = []

        def fake_extractor(rgb_np):
            extract_calls.append(rgb_np.shape)
            return np.full(rgb_np.shape[:2], 180, dtype=np.uint8)

        cache_dir = self.root / "pose_cache"
        stats1 = precompute_pose_cache.precompute_poses(paths, cache_dir, fake_extractor)
        self.assertEqual(stats1["computed"], 2)
        self.assertEqual(stats1["reused"], 0)
        # 600×900 -> pre_resize(864) thành (864, 576, 3)
        self.assertEqual(extract_calls, [(864, 576, 3), (864, 576, 3)])

        stats2 = precompute_pose_cache.precompute_poses(paths, cache_dir, fake_extractor)
        self.assertEqual(stats2["computed"], 0)
        self.assertEqual(stats2["reused"], 2)

    def test_sharded_pseudo_triplets_resume_and_merge_shards(self):
        # Tạo 5 mẫu target và 2 donor để chia đều cho 2 shard (3 + 2 = 5)
        target_lines = ["sample_id,person_id,garment_id,target_image,garment_image,category,garment_photo_type"]
        for i in range(5):
            t_img = self.root / f"target_{i}.png"
            g_img = self.root / f"gar_{i}.png"
            Image.new("RGB", (600, 900), (40 + i * 10, 100, 120)).save(t_img)
            Image.new("RGB", (600, 900), (140 + i * 10, 80, 90)).save(g_img)
            target_lines.append(f"s{i},p{i},g{i},{t_img.name},{g_img.name},tops,flat-lay")

        targets_csv = self.root / "sharded_targets.csv"
        targets_csv.write_text("\n".join(target_lines) + "\n", encoding="utf-8")

        donors_csv = self.root / "sharded_donors.csv"
        donors_csv.write_text(
            "donor_id,garment_image,category,garment_photo_type\n"
            "d0,donor_top.png,tops,flat-lay\n"
            "d1,g1.png,tops,flat-lay\n",
            encoding="utf-8",
        )

        seen_devices = []

        class FakePipeline:
            def __init__(self, *, weights_dir, device, allow_human_parser=True):
                seen_devices.append(device)
                self.device = device or "cpu"
                self.inference_dtype = "float32"

            def __call__(self, **kwargs):
                return SimpleNamespace(images=[Image.new("RGB", (576, 864), (70, 80, 90))])

        out_dir = self.root / "sharded_out"
        fake_fashn = SimpleNamespace(TryOnPipeline=FakePipeline, __version__="1.5.0+mori.1")

        # Chạy shard 0 và shard 1 riêng biệt vào cùng out_dir
        with patch.dict(sys.modules, {"fashn_vton": fake_fashn}), redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--targets-csv", str(targets_csv), "--donors-csv", str(donors_csv),
                "--out-dir", str(out_dir), "--weights-dir", str(self.root),
                "--device", "cpu", "--num-timesteps", "15",
                "--shard-index", "0", "--num-shards", "2", "--parser-free", "--resume",
            ])
            build_pseudo_triplets.main([
                "--targets-csv", str(targets_csv), "--donors-csv", str(donors_csv),
                "--out-dir", str(out_dir), "--weights-dir", str(self.root),
                "--device", "cpu", "--num-timesteps", "15",
                "--shard-index", "1", "--num-shards", "2", "--parser-free", "--resume",
            ])

        shard0 = out_dir / "triplets_shard0.csv"
        shard1 = out_dir / "triplets_shard1.csv"
        self.assertTrue(shard0.is_file())
        self.assertTrue(shard1.is_file())
        with shard0.open(encoding="utf-8", newline="") as h:
            r0 = list(csv.DictReader(h))
        with shard1.open(encoding="utf-8", newline="") as h:
            r1 = list(csv.DictReader(h))
        self.assertEqual([r["pair_id"] for r in r0], ["s0", "s2", "s4"])
        self.assertEqual([r["pair_id"] for r in r1], ["s1", "s3"])

        # --resume trên shard 0 không khởi tạo lại pipeline
        before_resume = len(seen_devices)
        with patch.dict(sys.modules, {"fashn_vton": fake_fashn}), redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--targets-csv", str(targets_csv), "--donors-csv", str(donors_csv),
                "--out-dir", str(out_dir), "--weights-dir", str(self.root),
                "--device", "cpu", "--num-timesteps", "15",
                "--shard-index", "0", "--num-shards", "2", "--parser-free", "--resume",
            ])
        self.assertEqual(len(seen_devices), before_resume)

        # --merge-shards gộp thành 1 triplets.csv duy nhất, không mất dòng, giữ nguyên path tương đối ca_images/
        with redirect_stdout(io.StringIO()):
            build_pseudo_triplets.main([
                "--out-dir", str(out_dir),
                "--merge-shards", str(shard0), str(shard1),
            ])
        merged_csv = out_dir / "triplets.csv"
        self.assertTrue(merged_csv.is_file())
        with merged_csv.open(encoding="utf-8", newline="") as h:
            merged = list(csv.DictReader(h))
        self.assertEqual([r["pair_id"] for r in merged], ["s0", "s1", "s2", "s3", "s4"])
        for row in merged:
            self.assertTrue(row["ca_image"].startswith("ca_images/"))
            self.assertTrue((out_dir / row["ca_image"]).is_file())

        # Gộp shard chứa pair_id trùng phải báo lỗi
        with self.assertRaisesRegex(ValueError, "id trùng"):
            build_pseudo_triplets.merge_shard_csvs([shard0, shard0], out_dir)


class KaggleNotebookAndPackagingTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"pkg-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def test_kaggle_notebook_is_valid_nbformat4_and_python_ast(self):
        nb_path = REPO / "notebooks" / "kaggle_t4_train.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 8)

        full_source = []
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"kaggle_t4_train.ipynb#cell_{idx}")
            full_source.append(src)
        joined = "\n".join(full_source)
        for token in (
            "SKIP_PARITY", "SKIP_TRIPLET_GEN", "SKIP_OVERFIT",
            "NUM_SAMPLES", "NUM_DONORS", "TRIPLET_STEPS", "OVERFIT_STEPS", "MAX_TRAIN_STEPS",
            "RESUME_FROM", "--skip-human-parser", "--merge-shards", "--mode\", \"parity\"",
            "train_lora_kaggle_t4.yaml", "discover_code_source", "discover_viton_dataset",
            "discover_artifacts_dataset", "resolve_resume_checkpoint", "verify_or_remap_prebuilt_manifest",
            "pyproject.toml", "mori-vton-code.zip", "mori-vton-v3-artifacts",
            "--lora-checkpoint", "eval_metrics.py", "comparison.json", "LoRA step-300",
        ):
            self.assertIn(token, joined)

        # Kiểm thử thực thi logic discover_* & resolve_resume_checkpoint trên layout mới /kaggle/input/datasets/<user>/<slug>
        cell2_src = "".join(code_cells[1]["source"])
        tree = ast.parse(cell2_src)
        helper_nodes = [
            node for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            and (not isinstance(node, ast.FunctionDef) or node.name in {
                "walk_dirs_max_depth", "discover_code_source", "discover_viton_dataset",
                "discover_artifacts_dataset", "resolve_resume_checkpoint", "format_input_tree",
            })
        ]
        ns = {}
        exec(compile(ast.Module(body=helper_nodes, type_ignores=[]), "cell2_helpers", "exec"), ns)

        fake_input = self.root / "kaggle_input"
        new_code_dir = fake_input / "datasets" / "cleadythomas" / "mori-vton-code"
        (new_code_dir / "scripts").mkdir(parents=True)
        (new_code_dir / "pyproject.toml").write_text("[project]\nname='mori-vton'\n", encoding="utf-8")

        new_viton_dir = fake_input / "datasets" / "marquis03" / "high-resolution-viton-zalando-dataset"
        (new_viton_dir / "train" / "image").mkdir(parents=True)
        (new_viton_dir / "train" / "cloth").mkdir(parents=True)

        new_art_dir = fake_input / "datasets" / "cleadythomas" / "mori-vton-v3-artifacts"
        (new_art_dir / "data" / "splits").mkdir(parents=True)
        (new_art_dir / "data" / "splits" / "train.csv").write_text("pair_id\n", encoding="utf-8")
        (new_art_dir / "data" / "splits" / "val.csv").write_text("pair_id\n", encoding="utf-8")
        (new_art_dir / "outputs" / "lora-viton-t4" / "checkpoint-000200").mkdir(parents=True)
        (new_art_dir / "outputs" / "lora-viton-t4" / "checkpoint-000200" / "lora_weights.safetensors").write_bytes(b"ok")

        self.assertEqual(
            ns["discover_code_source"](fake_input, fake_input / "mori-vton-code"),
            ("dir", new_code_dir),
        )
        self.assertEqual(
            ns["discover_viton_dataset"](fake_input, fake_input / "high-resolution-viton-zalando-dataset"),
            new_viton_dir,
        )
        self.assertEqual(
            ns["discover_artifacts_dataset"](fake_input, fake_input / "mori-vton-v3-artifacts"),
            ("dir", new_art_dir),
        )
        self.assertEqual(
            ns["resolve_resume_checkpoint"](new_art_dir, "auto"),
            str(new_art_dir / "outputs" / "lora-viton-t4" / "checkpoint-000200"),
        )

        # Kiểm thử helper verify_or_remap_prebuilt_manifest ở Cell 5 (đường dẫn tương đối read-only & ánh xạ prefix)
        cell5_src = "".join(code_cells[4]["source"])
        tree5 = ast.parse(cell5_src)
        helper5_nodes = [
            node for node in tree5.body
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            and (not isinstance(node, ast.FunctionDef) or node.name == "verify_or_remap_prebuilt_manifest")
        ]
        ns5 = {}
        exec(compile(ast.Module(body=helper5_nodes, type_ignores=[]), "cell5_helpers", "exec"), ns5)
        (new_art_dir / "data" / "triplets" / "ca_images").mkdir(parents=True)
        Image.new("RGB", (16, 16)).save(new_art_dir / "data" / "triplets" / "ca_images" / "00001_00.png")
        Image.new("RGB", (16, 16)).save(new_viton_dir / "train" / "image" / "00001_00.jpg")
        Image.new("RGB", (16, 16)).save(new_viton_dir / "train" / "cloth" / "00001_00.jpg")
        # Ghi đường dẫn prefix cũ khác vị trí thực để kiểm tra tự động remap
        (new_art_dir / "data" / "splits" / "val.csv").write_text(
            "pair_id,person_id,garment_id,ca_image,garment_image,target_image,category,garment_photo_type,qa_status\n"
            "00001_00,00001_00,00001_00,../triplets/ca_images/00001_00.png,/old/prefix/cloth/00001_00.jpg,/old/prefix/image/00001_00.jpg,tops,flat-lay,pending\n",
            encoding="utf-8",
        )
        remapped_csv = self.root / "remapped_val.csv"
        with redirect_stdout(io.StringIO()):
            resolved_csv = ns5["verify_or_remap_prebuilt_manifest"](
                new_art_dir / "data" / "splits" / "val.csv",
                remapped_csv,
                new_viton_dir / "train" / "image",
                new_viton_dir / "train" / "cloth",
            )
        self.assertEqual(resolved_csv, remapped_csv)
        with remapped_csv.open(encoding="utf-8", newline="") as fh:
            r = list(csv.DictReader(fh))[0]
        self.assertTrue(Path(r["ca_image"]).is_file())
        self.assertEqual(Path(r["garment_image"]), new_viton_dir / "train" / "cloth" / "00001_00.jpg")
        self.assertEqual(Path(r["target_image"]), new_viton_dir / "train" / "image" / "00001_00.jpg")

        # Trường hợp dataset chỉ chứa file mori-vton-code.zip thay vì thư mục giải nén sẵn
        (new_code_dir / "pyproject.toml").unlink()
        zip_file = new_code_dir / "mori-vton-code.zip"
        zip_file.write_bytes(b"PK")
        self.assertEqual(
            ns["discover_code_source"](fake_input, fake_input / "mori-vton-code"),
            ("zip", zip_file),
        )

    def test_package_kaggle_produces_clean_zip_and_metadata(self):
        dist_dir = self.root / "dist"
        result = package_kaggle.package_kaggle_bundle(REPO, dist_dir, username="demo_user")
        zip_path = Path(result["zip_path"])
        self.assertTrue(zip_path.is_file())
        self.assertTrue(Path(result["dataset_metadata"]).is_file())
        self.assertTrue(Path(result["kernel_metadata"]).is_file())
        self.assertTrue(Path(result["kernel_notebook"]).is_file())

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
        self.assertIn("scripts/train_lora.py", names)
        self.assertIn("configs/train_lora_kaggle_t4.yaml", names)
        self.assertIn("notebooks/kaggle_t4_train.ipynb", names)
        self.assertIn("patches/fashn-vton-parser-free.patch", names)
        for name in names:
            self.assertNotIn("__pycache__", name)
            self.assertFalse(name.endswith(".pyc"))
            self.assertFalse(name.startswith("dist/"))
            self.assertFalse(name.startswith("outputs/"))
            self.assertFalse(name.startswith(".venv/"))

        ds_meta = json.loads(Path(result["dataset_metadata"]).read_text(encoding="utf-8"))
        kr_meta = json.loads(Path(result["kernel_metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(ds_meta["id"], "demo_user/mori-vton-code")
        self.assertEqual(kr_meta["id"], "demo_user/mori-vton-t4-train")
        self.assertTrue(kr_meta["enable_gpu"])
        self.assertTrue(kr_meta["enable_internet"])
        self.assertIn("demo_user/mori-vton-code", kr_meta["dataset_sources"])
        self.assertIn("marquis03/high-resolution-viton-zalando-dataset", kr_meta["dataset_sources"])

    def test_package_v3_artifacts_and_kernel_dataset_sources(self):
        fake_v3 = self.root / "kaggle-v3"
        (fake_v3 / "data" / "triplets" / "ca_images").mkdir(parents=True)
        (fake_v3 / "data" / "splits").mkdir(parents=True)
        Image.new("RGB", (16, 16)).save(fake_v3 / "data" / "triplets" / "ca_images" / "00001_00.png")
        (fake_v3 / "data" / "triplets" / "triplets.csv").write_text("pair_id,ca_image\n00001_00,ca_images/00001_00.png\n", encoding="utf-8")
        (fake_v3 / "data" / "splits" / "train.csv").write_text("pair_id,ca_image\n00001_00,../triplets/ca_images/00001_00.png\n", encoding="utf-8")
        (fake_v3 / "data" / "splits" / "val.csv").write_text("pair_id,ca_image\n00001_00,../triplets/ca_images/00001_00.png\n", encoding="utf-8")
        for ckpt in ("checkpoint-000100", "checkpoint-000200"):
            d = fake_v3 / "outputs" / "lora-viton-t4" / ckpt
            d.mkdir(parents=True)
            (d / "lora_weights.safetensors").write_bytes(b"lora")
            (d / "ema_weights.safetensors").write_bytes(b"ema")
            (d / "training_state.pt").write_bytes(b"state")
        (fake_v3 / "outputs" / "lora-viton-t4" / "latest_checkpoint.txt").write_text("checkpoint-000200\n", encoding="utf-8")

        dist_dir = self.root / "dist_art"
        result = package_kaggle.package_kaggle_bundle(
            REPO,
            dist_dir,
            username="cleadythomas",
            kernel_slug="mori-vton-lora-training-kaggle-t4-x2",
            v3_artifacts_dir=fake_v3,
        )
        art = result["v3_artifacts"]
        art_zip = Path(art["zip_path"])
        self.assertTrue(art_zip.is_file())
        with zipfile.ZipFile(art_zip, "r") as zf:
            names = set(zf.namelist())
        self.assertIn("data/splits/train.csv", names)
        self.assertIn("data/splits/val.csv", names)
        self.assertIn("data/triplets/triplets.csv", names)
        self.assertIn("data/triplets/ca_images/00001_00.png", names)
        self.assertIn("outputs/lora-viton-t4/checkpoint-000100/lora_weights.safetensors", names)
        self.assertIn("outputs/lora-viton-t4/checkpoint-000200/ema_weights.safetensors", names)
        self.assertIn("outputs/lora-viton-t4/latest_checkpoint.txt", names)

        art_meta = json.loads(Path(art["dataset_metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(art_meta["id"], "cleadythomas/mori-vton-v3-artifacts")
        kr_meta = json.loads(Path(result["kernel_metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(
            kr_meta["dataset_sources"],
            [
                "cleadythomas/mori-vton-code",
                "marquis03/high-resolution-viton-zalando-dataset",
                "cleadythomas/mori-vton-v3-artifacts",
            ],
        )


if __name__ == "__main__":
    unittest.main()
