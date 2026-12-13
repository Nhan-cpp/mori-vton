#!/usr/bin/env python3
"""Vòng lặp huấn luyện LoRA Rectified Flow cho FASHN VTON 1.5 (MORI) dùng Accelerate + BF16.

Các ràng buộc kỹ thuật đã khóa cứng theo báo cáo kiểm toán:
- CẤM mixed_precision="fp16" (raise ValueError vì LayerNorm(eps=1e-6) trong TryOnModel dễ gây NaN/Inf).
- Rectified Flow khớp 100% upstream: t in [0, 1] (KHÔNG nhân 1000 bên ngoài),
  x_t = (1 - t) * eps + t * x_1, v_target = x_1 - eps, tính MSE loss ở float32.
- Truyền mask CFG dropout vào TryOnModel.forward(mask=...) khớp forward_for_cfg().
- Gradient checkpointing + RoPE PE cache + EMA trên tham số LoRA + AdamW FP32 states.
- Checkpoint save/resume đầy đủ (lora, ema, optimizer, lr_scheduler, global_step, rng_state).
- Validation trực quan định kỳ bằng đúng Euler sampler upstream + unpad.

Ví dụ:
    accelerate launch --mixed_precision=bf16 scripts/train_lora.py --config configs/train_lora.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mori_vton.dataset import TripletVTONDataset
from mori_vton.image_io import atomic_write_json, atomic_write_text, unpad_pil
from mori_vton.lora_model import (
    EMAModel,
    LoRAConfig,
    apply_lora_to_tryon_model,
    cast_frozen_to_dtype,
    load_lora_weights,
    save_lora_weights,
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


def validate_mixed_precision(mixed_precision: str) -> str:
    """Chặn tuyệt đối fp16 do rủi ro NaN/Inf từ LayerNorm(eps=1e-6) và 28 block residual."""
    mp = (mixed_precision or "no").strip().lower()
    if mp == "fp16":
        raise ValueError(
            "mixed_precision='fp16' bị chặn cho TryOnModel: toàn bộ nn.LayerNorm(eps=1e-6) và "
            "28 block residual (x + gate * output) dễ underflow/overflow gây NaN/Inf trong FP16. "
            "Hãy dùng mixed_precision='bf16' trên GPU Ampere+ hoặc 'no' (FP32) để debug."
        )
    if mp not in {"bf16", "no"}:
        raise ValueError(f"mixed_precision không hợp lệ: {mixed_precision!r} (chỉ hỗ trợ 'bf16' hoặc 'no').")
    return mp


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"File cấu hình YAML không hợp lệ: {path}")
    return cfg


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    warmup_steps: int,
    max_train_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, int(warmup_steps))
    total = max(1, int(max_train_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(warmup)
        if scheduler_type == "constant":
            return 1.0
        if scheduler_type == "cosine":
            progress = float(current_step - warmup) / float(max(1, total - warmup))
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"lr_scheduler không hỗ trợ: {scheduler_type!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda_all" in state and torch.cuda.is_available():
        cuda_states = state["torch_cuda_all"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0], device=torch.cuda.current_device())


def save_training_checkpoint(
    output_dir: Path,
    *,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
    epoch: int,
    config: dict[str, Any],
    keep_last_n: int = 3,
) -> Path:
    ckpt_dir = output_dir / f"checkpoint-{global_step:06d}"
    tmp_dir = output_dir / f".tmp-checkpoint-{global_step:06d}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    save_lora_weights(model, tmp_dir / "lora_weights.safetensors")
    ema.save_safetensors(tmp_dir / "ema_weights.safetensors")
    torch.save(
        {
            "global_step": global_step,
            "epoch": epoch,
            "ema_num_updates": ema.num_updates,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "rng_state": capture_rng_state(),
            "config": config,
        },
        tmp_dir / "training_state.pt",
    )

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)
    atomic_write_text(output_dir / "latest_checkpoint.txt", ckpt_dir.name + "\n")

    if keep_last_n > 0:
        existing = sorted(output_dir.glob("checkpoint-*"))
        for old in existing[:-keep_last_n]:
            shutil.rmtree(old, ignore_errors=True)
    return ckpt_dir


def _find_latest_in_dir(run_dir: Path) -> Path | None:
    marker = run_dir / "latest_checkpoint.txt"
    if marker.is_file():
        name = marker.read_text(encoding="utf-8").strip()
        candidate = run_dir / name
        if candidate.is_dir():
            return candidate
    existing = sorted(p for p in run_dir.glob("checkpoint-*") if p.is_dir())
    return existing[-1] if existing else None


def resolve_checkpoint_dir(output_dir: Path, resume_arg: str) -> Path | None:
    """Phân giải checkpoint cho 4 dạng đường dẫn:
    - 'latest': tìm trong output_dir
    - '<run_dir>/latest': tìm bản mới nhất trong <run_dir> (hữu ích khi resume từ /kaggle/input/...)
    - '<run_dir>': thư mục cha chứa latest_checkpoint.txt hoặc checkpoint-*
    - '<checkpoint_dir>': thư mục chứa trực tiếp lora_weights.safetensors
    """
    if resume_arg == "latest":
        return _find_latest_in_dir(output_dir)

    raw_path = Path(resume_arg).expanduser()
    if raw_path.name == "latest" and not raw_path.is_dir():
        parent = raw_path.parent.resolve()
        if parent.is_dir():
            resolved = _find_latest_in_dir(parent)
            if resolved is not None:
                return resolved
        raise FileNotFoundError(f"Không tìm thấy checkpoint mới nhất trong: {parent}")

    candidate = raw_path.resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục checkpoint: {candidate}")
    if (candidate / "lora_weights.safetensors").is_file():
        return candidate
    nested = _find_latest_in_dir(candidate)
    if nested is not None:
        return nested
    raise FileNotFoundError(f"Thư mục không chứa lora_weights.safetensors hay checkpoint-*: {candidate}")


def load_training_checkpoint(
    ckpt_dir: Path,
    *,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, int]:
    load_lora_weights(model, ckpt_dir / "lora_weights.safetensors")
    ema.load_safetensors(ckpt_dir / "ema_weights.safetensors")
    state = torch.load(ckpt_dir / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    lr_scheduler.load_state_dict(state["lr_scheduler"])
    ema.num_updates = int(state.get("ema_num_updates", 0))
    if "rng_state" in state:
        restore_rng_state(state["rng_state"])
    return int(state["global_step"]), int(state.get("epoch", 0))


def make_comparison_grid(
    ca_img: Image.Image,
    garment_img: Image.Image,
    pred_img: Image.Image,
    target_img: Image.Image,
) -> Image.Image:
    """Ghép ngang 4 ảnh (ca | garment | pred | target) cùng chiều cao để quan sát trực quan."""
    height = pred_img.height
    panels = []
    for panel in (ca_img, garment_img, pred_img, target_img):
        if panel.height != height:
            new_w = max(1, round(panel.width * (height / panel.height)))
            panel = panel.resize((new_w, height), Image.Resampling.BICUBIC)
        panels.append(panel)
    total_w = sum(p.width for p in panels)
    canvas = Image.new("RGB", (total_w, height), (255, 255, 255))
    offset = 0
    for panel in panels:
        canvas.paste(panel, (offset, 0))
        offset += panel.width
    return canvas


@torch.inference_mode()
def run_visual_validation(
    model: torch.nn.Module,
    ema: EMAModel,
    val_dataset: TripletVTONDataset,
    *,
    device: torch.device,
    infer_dtype: torch.dtype,
    out_dir: Path,
    global_step: int,
    max_samples: int,
    num_timesteps: int,
    time_shift_mu: float,
    guidance_scale: float,
    skip_cfg_last_n_steps: int,
    seed: int,
) -> Path:
    step_dir = out_dir / "val" / f"step_{global_step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    count = min(max_samples, len(val_dataset))
    if device.type == "cuda":
        torch.cuda.empty_cache()

    try:
        with ema.apply_shadow(model):
            for idx in range(count):
                sample = val_dataset[idx]
                gen = torch.Generator(device=device).manual_seed(seed + idx)
                pred_tensor = euler_sample_tryon(
                    model,
                    ca_images=sample["ca_images"].unsqueeze(0).to(device=device, dtype=infer_dtype),
                    garment_images=sample["garment_images"].unsqueeze(0).to(device=device, dtype=infer_dtype),
                    person_poses=sample["person_poses"].unsqueeze(0).to(device=device, dtype=infer_dtype),
                    garment_poses=sample["garment_poses"].unsqueeze(0).to(device=device, dtype=infer_dtype),
                    garment_categories=sample["garment_categories"].unsqueeze(0).to(device=device),
                    num_timesteps=num_timesteps,
                    time_shift_mu=time_shift_mu,
                    guidance_scale=guidance_scale,
                    skip_cfg_last_n_steps=skip_cfg_last_n_steps,
                    generator=gen,
                )
                padding = tuple(int(v) for v in sample["padding"].tolist())
                pred_pil = unpad_pil(tensor_to_pil_neg1_1(pred_tensor[0]), padding)
                ca_pil = unpad_pil(tensor_to_pil_neg1_1(sample["ca_images"]), padding)
                target_pil = unpad_pil(tensor_to_pil_neg1_1(sample["target_images"]), padding)
                garment_pil = tensor_to_pil_neg1_1(sample["garment_images"])

                pair_id = sample["pair_id"]
                pred_pil.save(step_dir / f"{pair_id}.png")
                grid = make_comparison_grid(ca_pil, garment_pil, pred_pil, target_pil)
                grid.save(step_dir / f"{pair_id}_grid.png")
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if was_training:
            model.train()

    return step_dir


def load_pretrained_tryon_model(weights_dir: Path) -> torch.nn.Module:
    from fashn_vton.tryon_mmdit import TryOnModel
    from safetensors.torch import load_file

    model_path = weights_dir / "model.safetensors"
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số TryOnModel: {model_path}")
    model = TryOnModel()
    state_dict = load_file(str(model_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    return model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="Đường dẫn YAML (ví dụ configs/train_lora.yaml)")
    parser.add_argument("--weights-dir", type=Path, default=None, help="Ghi đè paths.weights_dir")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Ghi đè paths.train_manifest")
    parser.add_argument("--val-manifest", type=Path, default=None, help="Ghi đè paths.val_manifest")
    parser.add_argument("--pose-cache-dir", type=Path, default=None, help="Ghi đè paths.pose_cache_dir")
    parser.add_argument("--output-dir", type=Path, default=None, help="Ghi đè paths.output_dir")
    parser.add_argument("--mixed-precision", type=str, default=None, help="Ghi đè training.mixed_precision (bf16/no)")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Ghi đè training.max_train_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè training.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Ghi đè training.learning_rate")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè training.seed")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Đường dẫn thư mục checkpoint-* hoặc 'latest'",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)

    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    lora_cfg_dict = cfg["lora"]
    rf_cfg = cfg["rectified_flow"]
    train_cfg = cfg["training"]
    ckpt_cfg = cfg["checkpointing"]
    val_cfg = cfg["validation"]

    weights_dir = Path(args.weights_dir or paths_cfg["weights_dir"]).expanduser().resolve()
    train_manifest = Path(args.train_manifest or paths_cfg["train_manifest"]).expanduser().resolve()
    val_manifest_raw = args.val_manifest or paths_cfg.get("val_manifest")
    val_manifest = Path(val_manifest_raw).expanduser().resolve() if val_manifest_raw else None
    pose_cache_dir = Path(args.pose_cache_dir or paths_cfg["pose_cache_dir"]).expanduser().resolve()
    output_dir = Path(args.output_dir or paths_cfg["output_dir"]).expanduser().resolve()

    mixed_precision = validate_mixed_precision(args.mixed_precision or train_cfg.get("mixed_precision", "bf16"))
    max_train_steps = int(args.max_train_steps or train_cfg["max_train_steps"])
    batch_size = int(args.batch_size or train_cfg["batch_size"])
    learning_rate = float(args.lr or train_cfg["learning_rate"])
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    from accelerate import Accelerator
    from accelerate.utils import set_seed

    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=grad_accum,
        project_dir=str(output_dir),
    )
    set_seed(seed)

    if mixed_precision == "bf16" and accelerator.device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GPU hiện tại không hỗ trợ BF16. Không tự động hạ xuống FP16 để tránh NaN/Inf; "
            "hãy chạy trên GPU Ampere+ (RTX 3090/4090, A10, L40S, A100, H100)."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        atomic_write_json(output_dir / "resolved_config.json", cfg)

    train_dataset = TripletVTONDataset(
        manifest_path=train_manifest,
        pose_cache_dir=pose_cache_dir,
        segmentation_free=bool(data_cfg.get("segmentation_free", True)),
        allow_paired_debug=bool(data_cfg.get("allow_paired_debug", False)),
        horizontal_flip=bool(data_cfg.get("horizontal_flip", False)),
        allowed_qa_statuses=data_cfg.get("allowed_qa_statuses", ["approved"]),
    )
    val_dataset = None
    if val_manifest is not None and val_manifest.is_file():
        val_dataset = TripletVTONDataset(
            manifest_path=val_manifest,
            pose_cache_dir=pose_cache_dir,
            segmentation_free=bool(data_cfg.get("segmentation_free", True)),
            allow_paired_debug=bool(data_cfg.get("allow_paired_debug", False)),
            horizontal_flip=False,
            allowed_qa_statuses=data_cfg.get("allowed_qa_statuses", ["approved"]),
        )

    num_workers = int(data_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=bool(data_cfg.get("pin_memory", True)) and accelerator.device.type == "cuda",
        drop_last=len(train_dataset) >= batch_size,
        persistent_workers=num_workers > 0,
    )

    model = load_pretrained_tryon_model(weights_dir)
    lora_cfg = LoRAConfig(
        rank=int(lora_cfg_dict.get("rank", 16)),
        alpha=float(lora_cfg_dict.get("alpha", 16.0)),
        dropout=float(lora_cfg_dict.get("dropout", 0.0)),
        train_patch_mixer=bool(lora_cfg_dict.get("train_patch_mixer", False)),
        gradient_checkpointing=bool(lora_cfg_dict.get("gradient_checkpointing", True)),
        cache_rope_pe=bool(lora_cfg_dict.get("cache_rope_pe", True)),
        backend=str(lora_cfg_dict.get("backend", "auto")),
    )
    apply_lora_to_tryon_model(model, lora_cfg)
    trainable_count, total_count = verify_frozen_parameters(model)

    base_dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float32
    cast_frozen_to_dtype(model, base_dtype)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=learning_rate,
        betas=tuple(float(b) for b in train_cfg.get("betas", [0.9, 0.999])),
        eps=float(train_cfg.get("eps", 1e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    lr_scheduler = build_lr_scheduler(
        optimizer,
        scheduler_type=str(train_cfg.get("lr_scheduler", "cosine")),
        warmup_steps=int(train_cfg.get("warmup_steps", 100)),
        max_train_steps=max_train_steps,
    )

    # Không bọc lr_scheduler qua accelerator.prepare vì ta chủ động gọi lr_scheduler.step()
    # đúng 1 lần duy nhất bên trong `if accelerator.sync_gradients:` (tránh bị step gấp num_processes lần trên DDP).
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    unwrapped = accelerator.unwrap_model(model)
    ema = EMAModel(unwrapped, decay=float(train_cfg.get("ema_decay", 0.999)))

    global_step = 0
    start_epoch = 0
    if args.resume_from_checkpoint:
        ckpt_dir = resolve_checkpoint_dir(output_dir, args.resume_from_checkpoint)
        if ckpt_dir is not None:
            global_step, start_epoch = load_training_checkpoint(
                ckpt_dir,
                model=unwrapped,
                ema=ema,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
            )
            accelerator.wait_for_everyone()
            accelerator.print(f"Đã khôi phục checkpoint từ {ckpt_dir} tại step={global_step}, epoch={start_epoch}.")

    accelerator.print(
        f"Bắt đầu huấn luyện LoRA: trainable={trainable_count:,}/{total_count:,} "
        f"({100.0 * trainable_count / total_count:.2f}%), device={accelerator.device}, "
        f"mixed_precision={mixed_precision}, samples={len(train_dataset)}, max_steps={max_train_steps}."
    )

    time_shift_mu = float(rf_cfg.get("time_shift_mu", 1.5))
    ts_method = str(rf_cfg.get("timestep_sampling", "logit_normal_shifted"))
    logit_mean = float(rf_cfg.get("logit_mean", 0.0))
    logit_std = float(rf_cfg.get("logit_std", 1.0))
    cfg_drop_prob = float(rf_cfg.get("cfg_drop_prob", 0.1))
    log_every = int(train_cfg.get("log_every_steps", 10))
    save_every = int(ckpt_cfg.get("save_every_steps", 200))
    keep_last_n = int(ckpt_cfg.get("keep_last_n", 3))
    val_every = int(val_cfg.get("val_every_steps", 200))

    metrics_log_path = output_dir / "train_log.jsonl"
    model.train()
    epoch = start_epoch
    running_loss_sum = 0.0
    running_loss_count = 0
    t_window = time.perf_counter()

    while global_step < max_train_steps:
        epoch += 1
        for batch in train_loader:
            with accelerator.accumulate(model):
                x_1 = batch["target_images"].to(device=accelerator.device, dtype=torch.float32)
                ca_images = batch["ca_images"].to(device=accelerator.device, dtype=base_dtype)
                garment_images = batch["garment_images"].to(device=accelerator.device, dtype=base_dtype)
                person_poses = batch["person_poses"].to(device=accelerator.device, dtype=base_dtype)
                garment_poses = batch["garment_poses"].to(device=accelerator.device, dtype=base_dtype)
                garment_categories = batch["garment_categories"].to(device=accelerator.device, dtype=torch.long)

                bsz = x_1.shape[0]
                noise = torch.randn_like(x_1)
                timesteps = sample_rf_timesteps(
                    bsz,
                    device=accelerator.device,
                    mu=time_shift_mu,
                    method=ts_method,
                    logit_mean=logit_mean,
                    logit_std=logit_std,
                )
                x_t, v_target = rectified_flow_interpolate(x_1, noise, timesteps)
                cfg_mask = sample_cfg_mask(bsz, cfg_drop_prob, device=accelerator.device)

                with accelerator.autocast():
                    out = model(
                        x_t.to(dtype=base_dtype),
                        timesteps.to(dtype=base_dtype),
                        ca_images=ca_images,
                        garment_images=garment_images,
                        person_poses=person_poses,
                        garment_poses=garment_poses,
                        mask=cfg_mask,
                        garment_categories=garment_categories,
                    )
                    v_pred = out["x"]
                loss = compute_rf_loss(v_pred, v_target)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Phát hiện loss không hữu hạn ({loss.detach().item()}) tại step={global_step}."
                    )

                loss_scalar = float(loss.detach().item())
                running_loss_sum += loss_scalar
                running_loss_count += 1

                accelerator.backward(loss)

                grad_norm_scalar = None
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable_params, max_grad_norm)
                    grad_norm_scalar = float(grad_norm.detach().item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(unwrapped)
                    global_step += 1

                    if accelerator.is_main_process and (global_step % log_every == 0 or global_step == 1):
                        mean_loss = running_loss_sum / max(1, running_loss_count)
                        elapsed = time.perf_counter() - t_window
                        vram_mb = (
                            round(torch.cuda.max_memory_allocated(accelerator.device) / (1024 * 1024), 1)
                            if accelerator.device.type == "cuda"
                            else 0.0
                        )
                        record = {
                            "step": global_step,
                            "epoch": epoch,
                            "loss": round(mean_loss, 6),
                            "lr": float(lr_scheduler.get_last_lr()[0]),
                            "grad_norm": round(grad_norm_scalar, 4) if grad_norm_scalar is not None else None,
                            "peak_vram_mb": vram_mb,
                            "seconds": round(elapsed, 2),
                        }
                        with metrics_log_path.open("a", encoding="utf-8") as logf:
                            logf.write(json.dumps(record) + "\n")
                        accelerator.print(
                            f"step {global_step:05d}/{max_train_steps} | loss={record['loss']:.5f} | "
                            f"lr={record['lr']:.2e} | grad={record['grad_norm']} | vram={vram_mb}MB"
                        )
                        running_loss_sum = 0.0
                        running_loss_count = 0
                        t_window = time.perf_counter()

                    if save_every > 0 and global_step % save_every == 0:
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            ckpt_dir = save_training_checkpoint(
                                output_dir,
                                model=unwrapped,
                                ema=ema,
                                optimizer=optimizer,
                                lr_scheduler=lr_scheduler,
                                global_step=global_step,
                                epoch=epoch,
                                config=cfg,
                                keep_last_n=keep_last_n,
                            )
                            accelerator.print(f"Đã lưu checkpoint: {ckpt_dir}")
                        accelerator.wait_for_everyone()

                    if val_dataset is not None and val_every > 0 and global_step % val_every == 0:
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            val_dir = run_visual_validation(
                                unwrapped,
                                ema,
                                val_dataset,
                                device=accelerator.device,
                                infer_dtype=base_dtype,
                                out_dir=output_dir,
                                global_step=global_step,
                                max_samples=int(val_cfg.get("max_val_samples", 4)),
                                num_timesteps=int(val_cfg.get("num_timesteps", 30)),
                                time_shift_mu=time_shift_mu,
                                guidance_scale=float(val_cfg.get("guidance_scale", 1.5)),
                                skip_cfg_last_n_steps=int(val_cfg.get("skip_cfg_last_n_steps", 1)),
                                seed=int(val_cfg.get("seed", 42)),
                            )
                            accelerator.print(f"Đã lưu ảnh validation: {val_dir}")
                        accelerator.wait_for_everyone()

                    if global_step >= max_train_steps:
                        break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = save_training_checkpoint(
            output_dir,
            model=unwrapped,
            ema=ema,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            global_step=global_step,
            epoch=epoch,
            config=cfg,
            keep_last_n=keep_last_n,
        )
        save_lora_weights(unwrapped, output_dir / "final_lora.safetensors")
        ema.save_safetensors(output_dir / "final_lora_ema.safetensors")
        accelerator.print(f"Huấn luyện hoàn tất tại step={global_step}. Checkpoint cuối: {final_dir}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
