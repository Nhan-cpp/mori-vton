import json
import math
import shutil
import sys
import unittest
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mori_vton.dataset import TripletVTONDataset
from mori_vton.lora_model import (
    EMAModel,
    LoRAConfig,
    apply_lora_to_tryon_model,
    verify_frozen_parameters,
)
from mori_vton.rectified_flow import (
    compute_rf_loss,
    get_rf_schedule,
    rectified_flow_interpolate,
    sample_cfg_mask,
    sample_rf_timesteps,
)
from scripts import precompute_pose_cache, sanity_check_train, train_lora


# ---- Bản thu nhỏ (tiny config) trung thực với cấu trúc & forward upstream TryOnModel ----
def _tiny_rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).float()


def _tiny_apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


class _TinyEmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: tuple[int, ...]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        emb = torch.cat([_tiny_rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(ids.shape[-1])], dim=-3)
        return emb.unsqueeze(1)


class _TinySelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)


class _TinyDoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = _TinySelfAttention(hidden_size, num_heads)
        self.img_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.GELU(), nn.Linear(hidden_size * 2, hidden_size))
        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = _TinySelfAttention(hidden_size, num_heads)
        self.txt_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.GELU(), nn.Linear(hidden_size * 2, hidden_size))

    def _split_qkv(self, qkv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, l, _ = qkv.shape
        qkv = qkv.reshape(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def forward(self, img: Tensor, txt: Tensor, vec: Tensor, pe: Tensor) -> tuple[Tensor, Tensor]:
        img_q, img_k, img_v = self._split_qkv(self.img_attn.qkv(self.img_norm1(img) + vec[:, None, :]))
        txt_q, txt_k, txt_v = self._split_qkv(self.txt_attn.qkv(self.txt_norm1(txt) + vec[:, None, :]))
        q = torch.cat((txt_q, img_q), dim=2)
        k = torch.cat((txt_k, img_k), dim=2)
        v = torch.cat((txt_v, img_v), dim=2)
        q, k = _tiny_apply_rope(q, k, pe)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        attn = attn.permute(0, 2, 1, 3).reshape(img.shape[0], -1, self.num_heads * self.head_dim)
        txt_attn, img_attn = attn[:, : txt.shape[1]], attn[:, txt.shape[1] :]
        img = img + self.img_attn.proj(img_attn) + self.img_mlp(img)
        txt = txt + self.txt_attn.proj(txt_attn) + self.txt_mlp(txt)
        return img, txt


class _TinySingleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.mlp_hidden = hidden_size * 2
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden, hidden_size)

    def forward(self, x: Tensor, vec: Tensor, pe: Tensor) -> Tensor:
        h = self.pre_norm(x) + vec[:, None, :]
        qkv, mlp = torch.split(self.linear1(h), [3 * self.hidden_size, self.mlp_hidden], dim=-1)
        b, l, _ = qkv.shape
        qkv = qkv.reshape(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _tiny_apply_rope(qkv[0], qkv[1], pe)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, qkv[2])
        attn = attn.permute(0, 2, 1, 3).reshape(b, l, self.hidden_size)
        return x + self.linear2(torch.cat((attn, torch.nn.functional.gelu(mlp)), dim=-1))


def _apply_cond_dropout(tensor: Tensor, mask: Tensor) -> Tensor:
    keep = mask.view([mask.shape[0]] + [1] * (tensor.dim() - 1))
    return torch.where(keep, tensor, torch.zeros_like(tensor))


def _tiny_prepare(img: Tensor) -> tuple[Tensor, Tensor]:
    bs, c, h, w = img.shape
    tokens = img.flatten(2).transpose(1, 2)
    ids = torch.zeros(h, w, 3, device=img.device)
    ids[..., 1] = torch.arange(h, device=img.device)[:, None]
    ids[..., 2] = torch.arange(w, device=img.device)[None, :]
    ids = ids.reshape(1, h * w, 3).expand(bs, -1, -1)
    return tokens, ids


class TinyTryOnModel(nn.Module):
    """Bản TryOnModel thu nhỏ giữ nguyên cấu trúc khóa/đặt tên/forward của FASHN VTON 1.5."""

    def __init__(
        self,
        input_shape: tuple[int, int] = (48, 32),
        patch_size: int = 8,
        hidden_size: int = 32,
        n_heads: int = 2,
        channels_in: int = 3,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.patch_size = patch_size
        self.channels_in = channels_in
        self.use_patch_mixer = True

        self.t_embedder = nn.Sequential(nn.Linear(1, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.y_embedder = nn.Embedding(4, hidden_size)
        self.pe_embedder = _TinyEmbedND(dim=hidden_size // n_heads, theta=10000, axes_dim=(4, 6, 6))
        self.x_embedder = nn.Conv2d(channels_in * 2 + 1, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.garment_embedder = nn.Conv2d(channels_in + 1, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.x_patch_mixer = nn.ModuleList([_TinySingleStreamBlock(hidden_size, n_heads)])
        self.double_blocks = nn.ModuleList([_TinyDoubleStreamBlock(hidden_size, n_heads)])
        self.single_blocks = nn.ModuleList([_TinySingleStreamBlock(hidden_size, n_heads)])
        self.final_layer = nn.Linear(hidden_size, channels_in * patch_size * patch_size)

    def forward_for_cfg(self, *args, **kwargs):
        noisy = args[0]
        bsz = noisy.shape[0]
        dup_args = [torch.cat([a, a], dim=0) if isinstance(a, Tensor) else a for a in args]
        dup_kwargs = {k: torch.cat([v, v], dim=0) if isinstance(v, Tensor) else v for k, v in kwargs.items()}
        dup_kwargs["mask"] = torch.cat(
            [torch.ones(bsz, device=noisy.device, dtype=torch.bool), torch.zeros(bsz, device=noisy.device, dtype=torch.bool)],
            dim=0,
        )
        all_out = self.forward(*dup_args, **dup_kwargs)["x"]
        v_c, v_u = all_out.split(bsz)
        return {"v_c": v_c, "v_u": v_u}

    def forward(
        self,
        x: Tensor,
        times: Tensor,
        ca_images: Tensor,
        garment_images: Tensor,
        person_poses: Tensor,
        garment_poses: Tensor,
        mask: Optional[Tensor] = None,
        garment_categories: Optional[Tensor] = None,
    ):
        bsz, device = x.shape[0], x.device
        if mask is None:
            mask = torch.ones(bsz, device=device, dtype=torch.bool)

        ca_images = _apply_cond_dropout(ca_images, mask)
        person_poses = _apply_cond_dropout(person_poses, mask)
        x_in = torch.cat([x, ca_images, person_poses], dim=1)
        x_tok, x_ids = _tiny_prepare(self.x_embedder(x_in))

        garment_poses = _apply_cond_dropout(garment_poses, mask)
        garment_images = _apply_cond_dropout(garment_images, mask)
        g_in = torch.cat([garment_images, garment_poses], dim=1)
        g_tok, g_ids = _tiny_prepare(self.garment_embedder(g_in))

        vec = self.t_embedder(torch.sin(times * 1000.0)[:, None].to(x.dtype))
        y = _apply_cond_dropout(garment_categories, mask)
        vec = vec + self.y_embedder(y)

        x_pe = self.pe_embedder(x_ids)
        g_pe = self.pe_embedder(g_ids)

        img, txt = x_tok, g_tok
        for blk in self.x_patch_mixer:
            img = blk(img, vec=vec, pe=x_pe)

        pe = torch.cat([x_pe, g_pe], dim=2)
        for blk in self.double_blocks:
            img, txt = blk(img=img, txt=txt, vec=vec, pe=pe)

        seq = torch.cat((txt, img), dim=1)
        for blk in self.single_blocks:
            seq = blk(seq, vec=vec, pe=pe)
        img = seq[:, txt.shape[1] :]

        out = self.final_layer(img)
        hp, wp = self.input_shape[0] // self.patch_size, self.input_shape[1] // self.patch_size
        out = out.reshape(bsz, hp, wp, self.channels_in, self.patch_size, self.patch_size)
        out = out.permute(0, 3, 1, 4, 2, 5).reshape(bsz, self.channels_in, self.input_shape[0], self.input_shape[1])
        return {"x": out}


class DatasetAndGuardTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"ds-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

        Image.new("RGB", (600, 800), (40, 80, 120)).save(self.root / "ca.png")
        Image.new("RGB", (600, 800), (200, 150, 100)).save(self.root / "target.png")
        # Áo flat-lay có kênh alpha
        rgba = Image.new("RGBA", (500, 500), (0, 0, 0, 0))
        Image.Image.paste(rgba, Image.new("RGBA", (300, 300), (255, 0, 0, 255)), (100, 100))
        rgba.save(self.root / "garment.png")

        self.manifest = self.root / "triplets.csv"
        self.manifest.write_text(
            "pair_id,person_id,garment_id,ca_image,garment_image,target_image,category,garment_photo_type,qa_status\n"
            "p01,person_1,garment_1,ca.png,garment.png,target.png,tops,flat-lay,approved\n"
            "p02,person_2,garment_2,ca.png,garment.png,target.png,bottoms,flat-lay,pending\n",
            encoding="utf-8",
        )
        self.pose_cache = self.root / "pose_cache"
        paths = precompute_pose_cache.collect_images_needing_pose([self.manifest])
        precompute_pose_cache.precompute_poses(
            paths,
            self.pose_cache,
            lambda rgb: np.full(rgb.shape[:2], 128, dtype=np.uint8),
        )

    def test_dataset_shapes_ranges_and_dataloader_batching(self):
        ds = TripletVTONDataset(self.manifest, self.pose_cache, allowed_qa_statuses=("approved",))
        self.assertEqual(len(ds), 1)
        item = ds[0]
        self.assertEqual(tuple(item["target_images"].shape), (3, 864, 576))
        self.assertEqual(tuple(item["ca_images"].shape), (3, 864, 576))
        self.assertEqual(tuple(item["garment_images"].shape), (3, 864, 576))
        # Pose 2D đã được unsqueeze tường minh thành (1, 864, 576)
        self.assertEqual(tuple(item["person_poses"].shape), (1, 864, 576))
        self.assertEqual(tuple(item["garment_poses"].shape), (1, 864, 576))
        self.assertEqual(item["garment_categories"].item(), 1)

        for key in ("target_images", "ca_images", "garment_images", "person_poses", "garment_poses"):
            t = item[key]
            self.assertEqual(t.dtype, torch.float32)
            self.assertGreaterEqual(t.min().item(), -1.0 - 1e-6)
            self.assertLessEqual(t.max().item(), 1.0 + 1e-6)

        # garment flat-lay -> garment_pose toàn 0 -> chuẩn hóa bằng -1.0
        self.assertTrue(torch.allclose(item["garment_poses"], torch.full_like(item["garment_poses"], -1.0)))

        # DataLoader collate đúng (B, 1, 864, 576)
        ds_all = TripletVTONDataset(self.manifest, self.pose_cache, allowed_qa_statuses=None)
        batch = next(iter(DataLoader(ds_all, batch_size=2, shuffle=False)))
        self.assertEqual(tuple(batch["person_poses"].shape), (2, 1, 864, 576))
        self.assertEqual(tuple(batch["ca_images"].shape), (2, 3, 864, 576))

    def test_identity_copy_guard_and_horizontal_flip_guard(self):
        bad_manifest = self.root / "paired_bad.csv"
        bad_manifest.write_text(
            "pair_id,person_id,garment_id,ca_image,garment_image,target_image,category,garment_photo_type,qa_status\n"
            "bad,person_1,garment_1,ca.png,garment.png,ca.png,tops,flat-lay,approved\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Identity-Copy"):
            TripletVTONDataset(bad_manifest, self.pose_cache, segmentation_free=True, allow_paired_debug=False)

        # Chỉ cho qua khi bật allow_paired_debug=True
        ds_dbg = TripletVTONDataset(bad_manifest, self.pose_cache, segmentation_free=True, allow_paired_debug=True)
        self.assertEqual(len(ds_dbg), 1)

        with self.assertRaisesRegex(ValueError, "horizontal_flip"):
            TripletVTONDataset(self.manifest, self.pose_cache, horizontal_flip=True)


class RectifiedFlowAndLoRATest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"rf-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def test_rectified_flow_math_convention_and_fp16_block(self):
        x_1 = torch.ones((2, 3, 16, 16))
        eps = torch.full((2, 3, 16, 16), -0.5)

        x_t0, v0 = rectified_flow_interpolate(x_1, eps, torch.tensor([0.0, 0.0]))
        x_t1, v1 = rectified_flow_interpolate(x_1, eps, torch.tensor([1.0, 1.0]))
        self.assertTrue(torch.allclose(x_t0, eps))
        self.assertTrue(torch.allclose(x_t1, x_1))
        self.assertTrue(torch.allclose(v0, x_1 - eps))
        self.assertTrue(torch.allclose(v1, x_1 - eps))

        # Lịch lấy mẫu đi từ 0 -> 1, mật độ dày hơn về phía t nhỏ (high noise)
        sched = get_rf_schedule(30, mu=1.5, reverse=True)
        self.assertAlmostEqual(sched[0], 0.0, places=6)
        self.assertAlmostEqual(sched[-1], 1.0, places=6)
        self.assertTrue(all(a < b for a, b in zip(sched[:-1], sched[1:])))
        self.assertLess(sched[15], 0.25)  # ~0.1824 với mu=1.5

        t_train = sample_rf_timesteps(256, "cpu", mu=1.5, generator=torch.Generator().manual_seed(0))
        self.assertGreater(t_train.min().item(), 0.0)
        self.assertLess(t_train.max().item(), 1.0)
        self.assertLess(t_train.median().item(), 0.35)

        # CFG dropout mask
        self.assertTrue(sample_cfg_mask(8, 0.0, "cpu").all().item())
        self.assertFalse(sample_cfg_mask(8, 1.0, "cpu").any().item())

        # Cấm fp16 rõ ràng; cho phép bf16 và no (FP32 cho Kaggle T4)
        with self.assertRaisesRegex(ValueError, "LayerNorm"):
            train_lora.validate_mixed_precision("fp16")
        self.assertEqual(train_lora.validate_mixed_precision("bf16"), "bf16")
        self.assertEqual(train_lora.validate_mixed_precision("no"), "no")

        # Kiểm tra YAML cấu hình Kaggle T4 x2
        t4_cfg = train_lora.load_config(REPO / "configs" / "train_lora_kaggle_t4.yaml")
        self.assertEqual(t4_cfg["training"]["mixed_precision"], "no")
        self.assertEqual(t4_cfg["training"]["batch_size"], 2)
        self.assertEqual(t4_cfg["training"]["gradient_accumulation_steps"], 4)
        self.assertEqual(t4_cfg["training"]["max_train_steps"], 300)
        self.assertEqual(t4_cfg["lora"]["rank"], 16)
        self.assertTrue(t4_cfg["lora"]["gradient_checkpointing"])
        self.assertEqual(t4_cfg["checkpointing"]["save_every_steps"], 100)
        self.assertEqual(t4_cfg["validation"]["val_every_steps"], 100)
        self.assertIn("pending", t4_cfg["data"]["allowed_qa_statuses"])

    def test_resolve_checkpoint_dir_supports_kaggle_external_latest_path(self):
        ext_run = self.root / "prev_kaggle_output" / "lora-viton-t4"
        ckpt_100 = ext_run / "checkpoint-000100"
        ckpt_200 = ext_run / "checkpoint-000200"
        ckpt_100.mkdir(parents=True)
        ckpt_200.mkdir(parents=True)
        (ckpt_100 / "lora_weights.safetensors").write_bytes(b"a")
        (ckpt_200 / "lora_weights.safetensors").write_bytes(b"b")
        (ext_run / "latest_checkpoint.txt").write_text("checkpoint-000200\n", encoding="utf-8")

        new_out = self.root / "new_working_output"
        new_out.mkdir()
        # 1) .../outputs/lora-viton-t4/latest (như lệnh Kaggle Cell 5)
        self.assertEqual(train_lora.resolve_checkpoint_dir(new_out, str(ext_run / "latest")), ckpt_200.resolve())
        # 2) .../outputs/lora-viton-t4 (thư mục run cha)
        self.assertEqual(train_lora.resolve_checkpoint_dir(new_out, str(ext_run)), ckpt_200.resolve())
        # 3) trực tiếp .../checkpoint-000100
        self.assertEqual(train_lora.resolve_checkpoint_dir(new_out, str(ckpt_100)), ckpt_100.resolve())
        # 4) "latest" trong chính output_dir hiện tại
        self.assertEqual(train_lora.resolve_checkpoint_dir(ext_run, "latest"), ckpt_200.resolve())

    def test_lora_freezing_cfg_mask_grad_ckpt_parity_and_overfit(self):
        torch.manual_seed(123)
        base = TinyTryOnModel()

        # 1. Zero-init parity (Step 0) + RoPE cache + gradient checkpointing
        parity = sanity_check_train.run_parity_check(
            base,
            device=torch.device("cpu"),
            dtype=torch.float32,
            rank=4,
            alpha=4.0,
            num_timesteps=4,
            seed=42,
        )
        self.assertTrue(parity["passed"], parity)
        self.assertLess(parity["max_abs_diff"], 1e-4)

        # 2. Kiểm tra đóng băng chính xác với train_patch_mixer=False và True
        m_no_pm = TinyTryOnModel()
        apply_lora_to_tryon_model(m_no_pm, LoRAConfig(rank=4, alpha=4.0, train_patch_mixer=False, backend="native"))
        trainable_names = {n for n, p in m_no_pm.named_parameters() if p.requires_grad}
        self.assertTrue(any(n.startswith("double_blocks.") for n in trainable_names))
        self.assertTrue(any(n.startswith("single_blocks.") for n in trainable_names))
        self.assertFalse(any(n.startswith("x_patch_mixer.") for n in trainable_names))
        for frozen in ("x_embedder", "garment_embedder", "t_embedder", "y_embedder", "final_layer"):
            self.assertFalse(any(n.startswith(frozen) for n in trainable_names))
        verify_frozen_parameters(m_no_pm)

        m_with_pm = TinyTryOnModel()
        apply_lora_to_tryon_model(m_with_pm, LoRAConfig(rank=4, alpha=4.0, train_patch_mixer=True, backend="native"))
        self.assertTrue(any(n.startswith("x_patch_mixer.") and p.requires_grad for n, p in m_with_pm.named_parameters()))

        # 2b. Khi backend='auto' gặp ImportError từ peft (vd: torchao 0.10.0 trên Kaggle), tự chuyển sang native
        import io
        from contextlib import redirect_stderr
        from unittest.mock import patch
        from mori_vton import lora_model as lm

        m_fallback = TinyTryOnModel()
        with patch.object(lm.importlib.util, "find_spec", return_value=object()), patch.object(
            lm, "_inject_peft_lora", side_effect=ImportError("Found an incompatible version of torchao")
        ), redirect_stderr(io.StringIO()) as err:
            apply_lora_to_tryon_model(m_fallback, LoRAConfig(rank=4, alpha=4.0, backend="auto"))
        self.assertEqual(m_fallback._mori_lora_info["backend"], "native")
        self.assertIn("torchao", err.getvalue())
        verify_frozen_parameters(m_fallback)

        # 3. Kiểm tra mask CFG dropout khớp forward_for_cfg()
        m_no_pm.eval()
        h, w = m_no_pm.input_shape
        x = torch.randn(2, 3, h, w)
        t = torch.tensor([0.2, 0.7])
        ca = torch.randn(2, 3, h, w)
        gar = torch.randn(2, 3, h, w)
        pp = torch.randn(2, 1, h, w)
        gp = torch.full((2, 1, h, w), -1.0)
        cat = torch.tensor([1, 2], dtype=torch.long)

        with torch.no_grad():
            cfg_out = m_no_pm.forward_for_cfg(
                x, t, ca_images=ca, garment_images=gar, person_poses=pp, garment_poses=gp, garment_categories=cat
            )
            cond_out = m_no_pm(
                x, t, ca_images=ca, garment_images=gar, person_poses=pp, garment_poses=gp,
                mask=torch.ones(2, dtype=torch.bool), garment_categories=cat,
            )["x"]
            uncond_out = m_no_pm(
                x, t, ca_images=ca, garment_images=gar, person_poses=pp, garment_poses=gp,
                mask=torch.zeros(2, dtype=torch.bool), garment_categories=cat,
            )["x"]
        self.assertTrue(torch.allclose(cfg_out["v_c"], cond_out, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(cfg_out["v_u"], uncond_out, atol=1e-5, rtol=1e-5))

        # 4. Kiểm tra gradient chảy qua gradient checkpointing khi toàn bộ embedders & x_patch_mixer đều đóng băng
        m_no_pm.train()
        x_t, v_target = rectified_flow_interpolate(ca, torch.randn_like(ca), t)
        v_pred = m_no_pm(
            x_t, t, ca_images=ca, garment_images=gar, person_poses=pp, garment_poses=gp,
            mask=torch.tensor([True, False]), garment_categories=cat,
        )["x"]
        loss = compute_rf_loss(v_pred, v_target)
        loss.backward()
        b_grads = [p.grad.abs().sum().item() for n, p in m_no_pm.named_parameters() if p.requires_grad and "lora_B" in n]
        self.assertTrue(any(g > 0.0 for g in b_grads))
        for n, p in m_no_pm.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad, f"Tham số đóng băng {n} không được có gradient")

        # 5. Checkpoint save/resume đầy đủ + EMA
        opt = torch.optim.AdamW([p for p in m_no_pm.parameters() if p.requires_grad], lr=1e-3)
        sched = train_lora.build_lr_scheduler(opt, scheduler_type="cosine", warmup_steps=5, max_train_steps=20)
        ema = EMAModel(m_no_pm, decay=0.99)
        opt.step()
        sched.step()
        ema.update(m_no_pm)
        ckpt_dir = train_lora.save_training_checkpoint(
            self.root / "ckpts", model=m_no_pm, ema=ema, optimizer=opt, lr_scheduler=sched,
            global_step=7, epoch=2, config={"test": True}, keep_last_n=2,
        )
        m_restored = TinyTryOnModel()
        apply_lora_to_tryon_model(m_restored, LoRAConfig(rank=4, alpha=4.0, train_patch_mixer=False, backend="native"))
        opt2 = torch.optim.AdamW([p for p in m_restored.parameters() if p.requires_grad], lr=1e-3)
        sched2 = train_lora.build_lr_scheduler(opt2, scheduler_type="cosine", warmup_steps=5, max_train_steps=20)
        ema2 = EMAModel(m_restored, decay=0.99)
        step_r, epoch_r = train_lora.load_training_checkpoint(
            ckpt_dir, model=m_restored, ema=ema2, optimizer=opt2, lr_scheduler=sched2,
        )
        self.assertEqual((step_r, epoch_r), (7, 2))
        for (n1, p1), (n2, p2) in zip(m_no_pm.named_parameters(), m_restored.named_parameters()):
            if p1.requires_grad:
                self.assertTrue(torch.allclose(p1, p2), f"Lệch trọng số LoRA sau resume: {n1}")

        # 6. Overfit sanity check trên tiny model (25 bước)
        batch = {
            "target_images": torch.rand(2, 3, h, w) * 2.0 - 1.0,
            "ca_images": torch.rand(2, 3, h, w) * 2.0 - 1.0,
            "garment_images": torch.rand(2, 3, h, w) * 2.0 - 1.0,
            "person_poses": torch.rand(2, 1, h, w) * 2.0 - 1.0,
            "garment_poses": torch.full((2, 1, h, w), -1.0),
            "garment_categories": torch.tensor([1, 2], dtype=torch.long),
            "padding": torch.zeros((2, 4), dtype=torch.long),
            "pair_id": ["s0", "s1"],
        }
        overfit_report = sanity_check_train.run_overfit_check(
            TinyTryOnModel(),
            batch,
            device=torch.device("cpu"),
            dtype=torch.float32,
            out_dir=self.root / "overfit",
            steps=30,
            lr=1e-2,
            rank=4,
            alpha=4.0,
            val_num_timesteps=4,
            seed=42,
        )
        self.assertTrue(overfit_report["passed"], overfit_report)
        self.assertLess(overfit_report["final_loss_avg"], overfit_report["initial_loss_avg"])
        self.assertTrue((self.root / "overfit" / "s0_overfit_grid.png").is_file())


if __name__ == "__main__":
    unittest.main()
