#!/usr/bin/env python3
"""Sanity check bắt buộc trước khi chạy huấn luyện chính thức LoRA FASHN VTON 1.5.

Hai chế độ:
1. --mode parity:
   Kiểm tra Step 0 Zero-Init LoRA (+ gradient checkpointing + RoPE PE cache) cho đầu ra khớp
   tuyệt đối với TryOnModel/TryOnPipeline gốc trên cùng seed và cặp ảnh đầu vào
   (ngưỡng: max_abs_diff < 1e-4 với FP32, < 1e-2 với BF16).

2. --mode overfit:
   Tắt CFG dropout (cfg_drop_prob=0.0), cố định 1 batch (1–4 mẫu triplet), train N bước
   (mặc định 200) để xác nhận loss giảm đều không NaN/Inf, VRAM ổn định, và lưu ảnh
   tái tạo lưới (ca | garment | pred | target) chứng minh gradient chảy đúng qua cả hai nhánh.

Ví dụ trên GPU:
    python scripts/sanity_check_train.py --mode parity --weights-dir ~/mori-weights --dtype bf16
    python scripts/sanity_check_train.py --mode overfit --weights-dir ~/mori-weights \\
        --manifest data/splits/train.csv --pose-cache-dir data/pose_cache --out-dir outputs/sanity-overfit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.dataset import TripletVTONDataset
from mori_vton.image_io import atomic_write_json, unpad_pil
from mori_vton.lora_model import (
    LoRAConfig,
    apply_lora_to_tryon_model,
    cast_frozen_to_dtype,
    verify_frozen_parameters,
)
from mori_vton.rectified_flow import (
    compute_rf_loss,
    euler_sample_tryon,
    rectified_flow_interpolate,
    sample_cfg_mask,
    sample_rf_timesteps,
    tensor_to_pil_neg1_1,
)

if __package__:
    from .train_lora import load_pretrained_tryon_model, make_comparison_grid
else:
    from train_lora import load_pretrained_tryon_model, make_comparison_grid


def run_parity_check(
    base_model: torch.nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    rank: int = 16,
    alpha: float = 16.0,
    train_patch_mixer: bool = False,
    num_timesteps: int = 4,
    guidance_scale: float = 1.5,
    seed: int = 42,
    sample_inputs: dict[str, torch.Tensor] | None = None,
) -> dict:
    """So sánh trực tiếp đầu ra của base_model với bản gắn LoRA zero-init ở Step 0.

    Chạy base_model trước rồi gắn LoRA trực tiếp lên cùng instance để không nhân đôi
    ~4 GB VRAM FP32 trên GPU 16 GB (như Tesla T4).
    """
    base_model = base_model.to(device=device, dtype=dtype).eval()

    h, w = base_model.input_shape
    c = getattr(base_model, "channels_in", 3)
    gen = torch.Generator(device=device).manual_seed(seed)

    if sample_inputs is None:
        ca_images = torch.rand((1, c, h, w), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        garment_images = torch.rand((1, c, h, w), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        person_poses = torch.rand((1, 1, h, w), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        garment_poses = torch.full((1, 1, h, w), -1.0, device=device, dtype=dtype)
        garment_categories = torch.tensor([1], device=device, dtype=torch.long)
    else:
        ca_images = sample_inputs["ca_images"].to(device=device, dtype=dtype)
        garment_images = sample_inputs["garment_images"].to(device=device, dtype=dtype)
        person_poses = sample_inputs["person_poses"].to(device=device, dtype=dtype)
        garment_poses = sample_inputs["garment_poses"].to(device=device, dtype=dtype)
        garment_categories = sample_inputs["garment_categories"].to(device=device, dtype=torch.long)

    init_noise = torch.randn((ca_images.shape[0], c, h, w), device=device, dtype=dtype, generator=gen)
    t_probe = torch.full((ca_images.shape[0],), 0.35, device=device, dtype=dtype)

    with torch.inference_mode():
        base_step = base_model.forward_for_cfg(
            init_noise,
            t_probe,
            ca_images=ca_images,
            garment_images=garment_images,
            person_poses=person_poses,
            garment_poses=garment_poses,
            garment_categories=garment_categories,
        )
        base_vc = base_step["v_c"].detach().float().clone()
        base_vu = base_step["v_u"].detach().float().clone()
        base_img = euler_sample_tryon(
            base_model,
            ca_images=ca_images,
            garment_images=garment_images,
            person_poses=person_poses,
            garment_poses=garment_poses,
            garment_categories=garment_categories,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
            initial_noise=init_noise,
        ).detach().clone()

    # Gắn LoRA zero-init trực tiếp (tránh deepcopy tốn gấp đôi VRAM)
    lora_model = apply_lora_to_tryon_model(
        base_model,
        LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            train_patch_mixer=train_patch_mixer,
            gradient_checkpointing=True,
            cache_rope_pe=True,
            backend="auto",
        ),
    )
    verify_frozen_parameters(lora_model)
    cast_frozen_to_dtype(lora_model, dtype)
    lora_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.inference_mode():
        lora_step = lora_model.forward_for_cfg(
            init_noise,
            t_probe,
            ca_images=ca_images,
            garment_images=garment_images,
            person_poses=person_poses,
            garment_poses=garment_poses,
            garment_categories=garment_categories,
        )
        step_diff_vc = (base_vc - lora_step["v_c"].float()).abs().max().item()
        step_diff_vu = (base_vu - lora_step["v_u"].float()).abs().max().item()

        lora_img = euler_sample_tryon(
            lora_model,
            ca_images=ca_images,
            garment_images=garment_images,
            person_poses=person_poses,
            garment_poses=garment_poses,
            garment_categories=garment_categories,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
            initial_noise=init_noise,
        )
        sample_max_diff = (base_img - lora_img).abs().max().item()
        sample_mean_diff = (base_img - lora_img).abs().mean().item()

    threshold = 1e-4 if dtype == torch.float32 else 1e-2
    max_diff = max(step_diff_vc, step_diff_vu, sample_max_diff)
    passed = max_diff < threshold
    return {
        "mode": "parity",
        "dtype": str(dtype),
        "threshold": threshold,
        "step_max_abs_diff_vc": step_diff_vc,
        "step_max_abs_diff_vu": step_diff_vu,
        "sample_max_abs_diff": sample_max_diff,
        "sample_mean_abs_diff": sample_mean_diff,
        "max_abs_diff": max_diff,
        "passed": passed,
    }


def run_overfit_check(
    model: torch.nn.Module,
    batch: dict,
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    steps: int = 200,
    lr: float = 5e-4,
    rank: int = 16,
    alpha: float = 16.0,
    train_patch_mixer: bool = False,
    time_shift_mu: float = 1.5,
    val_num_timesteps: int = 20,
    seed: int = 42,
) -> dict:
    """Overfit 1 batch cố định (CFG dropout = 0) để xác nhận loss giảm, không NaN, VRAM ổn định."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device=device)
    apply_lora_to_tryon_model(
        model,
        LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            train_patch_mixer=train_patch_mixer,
            gradient_checkpointing=True,
            cache_rope_pe=True,
            backend="auto",
        ),
    )
    verify_frozen_parameters(model)
    cast_frozen_to_dtype(model, dtype)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

    x_1 = batch["target_images"].to(device=device, dtype=torch.float32)
    ca_images = batch["ca_images"].to(device=device, dtype=dtype)
    garment_images = batch["garment_images"].to(device=device, dtype=dtype)
    person_poses = batch["person_poses"].to(device=device, dtype=dtype)
    garment_poses = batch["garment_poses"].to(device=device, dtype=dtype)
    garment_categories = batch["garment_categories"].to(device=device, dtype=torch.long)

    bsz = x_1.shape[0]
    use_autocast = device.type == "cuda" and dtype == torch.bfloat16
    losses: list[float] = []
    vram_history: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        noise = torch.randn_like(x_1)
        t = sample_rf_timesteps(bsz, device=device, mu=time_shift_mu, method="logit_normal_shifted")
        x_t, v_target = rectified_flow_interpolate(x_1, noise, t)
        # Tắt CFG dropout (mask toàn True) cho overfit sanity check
        mask = sample_cfg_mask(bsz, 0.0, device=device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            v_pred = model(
                x_t.to(dtype=dtype),
                t.to(dtype=dtype),
                ca_images=ca_images,
                garment_images=garment_images,
                person_poses=person_poses,
                garment_poses=garment_poses,
                mask=mask,
                garment_categories=garment_categories,
            )["x"]
        loss = compute_rf_loss(v_pred, v_target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Overfit sanity check gặp loss không hữu hạn tại step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        loss_val = float(loss.detach().item())
        losses.append(loss_val)
        if device.type == "cuda":
            vram_history.append(round(torch.cuda.memory_allocated(device) / (1024 * 1024), 1))
        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            vram_str = f" | alloc_vram={vram_history[-1]}MB" if vram_history else ""
            print(f"[overfit] step {step:04d}/{steps} | loss={loss_val:.6f}{vram_str}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    preds = euler_sample_tryon(
        model,
        ca_images=ca_images,
        garment_images=garment_images,
        person_poses=person_poses,
        garment_poses=garment_poses,
        garment_categories=garment_categories,
        num_timesteps=val_num_timesteps,
        time_shift_mu=time_shift_mu,
        guidance_scale=1.0,  # Không dùng CFG vì overfit đã tắt dropout
        skip_cfg_last_n_steps=0,
        generator=gen,
    )

    saved_grids = []
    for i in range(bsz):
        pair_id = batch["pair_id"][i] if "pair_id" in batch else f"sample_{i}"
        padding = tuple(int(v) for v in batch["padding"][i].tolist()) if "padding" in batch else (0, 0, 0, 0)
        pred_pil = unpad_pil(tensor_to_pil_neg1_1(preds[i]), padding)
        ca_pil = unpad_pil(tensor_to_pil_neg1_1(batch["ca_images"][i]), padding)
        target_pil = unpad_pil(tensor_to_pil_neg1_1(batch["target_images"][i]), padding)
        garment_pil = tensor_to_pil_neg1_1(batch["garment_images"][i])
        grid_path = out_dir / f"{pair_id}_overfit_grid.png"
        make_comparison_grid(ca_pil, garment_pil, pred_pil, target_pil).save(grid_path)
        saved_grids.append(str(grid_path))

    head_window = max(1, min(10, len(losses) // 5))
    initial_loss = sum(losses[:head_window]) / head_window
    final_loss = sum(losses[-head_window:]) / head_window
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    )
    report = {
        "mode": "overfit",
        "steps": steps,
        "batch_size": bsz,
        "dtype": str(dtype),
        "initial_loss_avg": round(initial_loss, 6),
        "final_loss_avg": round(final_loss, 6),
        "loss_decreased": final_loss < initial_loss,
        "all_finite": True,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "saved_grids": saved_grids,
        "passed": final_loss < initial_loss,
    }
    atomic_write_json(out_dir / "overfit_report.json", report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=("parity", "overfit"))
    parser.add_argument("--weights-dir", required=True, type=Path, help="Thư mục chứa model.safetensors")
    parser.add_argument("--manifest", type=Path, help="Triplet CSV (bắt buộc với --mode overfit)")
    parser.add_argument("--pose-cache-dir", type=Path, help="Thư mục pose cache (bắt buộc với --mode overfit)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/sanity-check"))
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định tự chọn)")
    parser.add_argument("--batch-size", type=int, default=2, help="Số mẫu cố định khi --mode overfit (1–4)")
    parser.add_argument("--steps", type=int, default=200, help="Số bước tối ưu khi --mode overfit")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--train-patch-mixer", action="store_true")
    parser.add_argument("--allow-paired-debug", action="store_true")
    parser.add_argument("--num-timesteps", type=int, default=10, help="Số bước Euler cho kiểm tra")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("GPU hiện tại không hỗ trợ BF16. Dùng --dtype fp32 hoặc GPU Ampere+.")

    model = load_pretrained_tryon_model(args.weights_dir.expanduser().resolve())

    if args.mode == "parity":
        report = run_parity_check(
            model,
            device=device,
            dtype=dtype,
            rank=args.rank,
            alpha=args.alpha,
            train_patch_mixer=args.train_patch_mixer,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.out_dir / "parity_report.json", report)
        print(
            f"[parity] {'PASS' if report['passed'] else 'FAIL'} | "
            f"max_abs_diff={report['max_abs_diff']:.2e} (ngưỡng < {report['threshold']:.0e})"
        )
        if not report["passed"]:
            sys.exit(1)
        return

    if not args.manifest or not args.pose_cache_dir:
        parser.error("--mode overfit yêu cầu --manifest và --pose-cache-dir")

    dataset = TripletVTONDataset(
        manifest_path=args.manifest,
        pose_cache_dir=args.pose_cache_dir,
        segmentation_free=True,
        allow_paired_debug=args.allow_paired_debug,
        horizontal_flip=False,
        allowed_qa_statuses=None,
    )
    k = max(1, min(args.batch_size, len(dataset)))
    fixed_batch = next(iter(DataLoader(Subset(dataset, list(range(k))), batch_size=k, shuffle=False)))
    report = run_overfit_check(
        model,
        fixed_batch,
        device=device,
        dtype=dtype,
        out_dir=args.out_dir,
        steps=args.steps,
        lr=args.lr,
        rank=args.rank,
        alpha=args.alpha,
        train_patch_mixer=args.train_patch_mixer,
        val_num_timesteps=args.num_timesteps,
        seed=args.seed,
    )
    print(
        f"[overfit] {'PASS' if report['passed'] else 'FAIL'} | "
        f"loss: {report['initial_loss_avg']:.5f} -> {report['final_loss_avg']:.5f} | "
        f"peak_vram={report['peak_vram_mb']}MB | grids={len(report['saved_grids'])}"
    )
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
