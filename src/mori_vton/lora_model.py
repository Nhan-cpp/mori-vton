"""LoRA wrapper, freezing guards, gradient checkpointing, RoPE PE cache, and EMA for TryOnModel.

Thiết kế tương thích trực tiếp với upstream `fashn_vton.tryon_mmdit.TryOnModel`:
- Đóng băng 100% trọng số gốc (đặc biệt giữ cố định x_embedder, garment_embedder,
  t_embedder, y_embedder, final_layer).
- Gắn LoRA (zero-init lora_B) vào double_blocks (img_attn/txt_attn qkv & proj) và
  single_blocks (linear1 & linear2), tùy chọn bật/tắt x_patch_mixer.
- Hỗ trợ backend 'peft' (khi đã cài trên GPU) và backend 'native' (PyTorch thuần,
  đồng nhất regex target & zero-init để chạy test/dev trên mọi môi trường).
- Bọc gradient checkpointing (use_reentrant=False) cho x_patch_mixer, double_blocks, single_blocks.
- Cache tensor RoPE `pe` và `img_ids` cố định theo (H, W) ngay trên device đích để triệt tiêu H2D sync.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

FROZEN_ROOT_PREFIXES = (
    "x_embedder",
    "garment_embedder",
    "t_embedder",
    "y_embedder",
    "guidance_embedder",
    "pe_embedder",
    "final_layer",
)


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    train_patch_mixer: bool = False
    gradient_checkpointing: bool = True
    cache_rope_pe: bool = True
    backend: str = "auto"  # "auto" | "peft" | "native"


def build_lora_target_regex(train_patch_mixer: bool = False) -> str:
    """Exact regex matching only targeted attention/MLP projections inside TryOnModel."""
    branches = [
        r"double_blocks\.\d+\.(img_attn|txt_attn)\.(qkv|proj)",
        r"single_blocks\.\d+\.linear[12]",
    ]
    if train_patch_mixer:
        branches.append(r"x_patch_mixer\.\d+\.linear[12]")
    return r"^(" + "|".join(branches) + r")$"


class LoRALinear(nn.Module):
    """Native PyTorch LoRA wrapper with strictly zero-initialized lora_B for exact Step-0 parity."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank phải >= 1, nhận {rank}")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        # Giữ trọng số LoRA ở float32 (master weights cho BF16 autocast)
        self.lora_A = nn.Parameter(torch.empty((rank, base_layer.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_layer(x)
        if self.scaling == 0.0:
            return base_out
        x_drop = self.lora_dropout(x)
        a_w = self.lora_A.to(dtype=x_drop.dtype)
        b_w = self.lora_B.to(dtype=x_drop.dtype)
        delta = F.linear(F.linear(x_drop, a_w), b_w) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle active LoRA contribution on/off without reloading base weights.

    Returns the number of LoRA modules toggled. Supports native LoRALinear and PEFT adapters.
    """
    toggled = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.scaling = (module.alpha / float(module.rank)) if enabled else 0.0
            toggled += 1
        elif hasattr(module, "disable_adapters") and hasattr(module, "enable_adapters"):
            if enabled:
                module.enable_adapters()
            else:
                module.disable_adapters()
            toggled += 1
    return toggled


def _set_submodule(root: nn.Module, dotted_name: str, module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def _inject_native_lora(model: nn.Module, pattern: re.Pattern[str], config: LoRAConfig) -> list[str]:
    matched: list[str] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and pattern.match(name):
            _set_submodule(
                model,
                name,
                LoRALinear(module, rank=config.rank, alpha=config.alpha, dropout=config.dropout),
            )
            matched.append(name)
    return matched


def _inject_peft_lora(model: nn.Module, pattern_str: str, config: LoRAConfig) -> list[str]:
    from peft import LoraConfig as PeftLoraConfig
    from peft import inject_adapter_in_model

    peft_cfg = PeftLoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=pattern_str,
        init_lora_weights=True,  # Zero-inits lora_B, Kaiming-inits lora_A
        bias="none",
    )
    inject_adapter_in_model(peft_cfg, model)

    # Bảo đảm chỉ các tham số lora_* mới mở requires_grad và dùng master float32
    matched: list[str] = []
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
            if param.dtype != torch.float32:
                param.data = param.data.float()
            matched.append(name)
        else:
            param.requires_grad = False
    return matched


def enable_gradient_checkpointing(model: nn.Module) -> None:
    """Wrap x_patch_mixer, double_blocks, and single_blocks with non-reentrant gradient checkpointing."""
    if getattr(model, "_mori_grad_ckpt_enabled", False):
        return

    def _wrap_single(block: nn.Module) -> None:
        orig_forward = block.forward

        def ckpt_forward(x: Tensor, vec: Tensor, pe: Tensor) -> Tensor:
            if model.training and torch.is_grad_enabled():
                return torch_checkpoint(orig_forward, x, vec, pe, use_reentrant=False)
            return orig_forward(x, vec=vec, pe=pe)

        block.forward = ckpt_forward  # type: ignore[method-assign]

    def _wrap_double(block: nn.Module) -> None:
        orig_forward = block.forward

        def ckpt_forward(img: Tensor, txt: Tensor, vec: Tensor, pe: Tensor) -> tuple[Tensor, Tensor]:
            if model.training and torch.is_grad_enabled():
                return torch_checkpoint(orig_forward, img, txt, vec, pe, use_reentrant=False)
            return orig_forward(img=img, txt=txt, vec=vec, pe=pe)

        block.forward = ckpt_forward  # type: ignore[method-assign]

    if getattr(model, "use_patch_mixer", False) and hasattr(model, "x_patch_mixer"):
        for block in model.x_patch_mixer:
            _wrap_single(block)
    if hasattr(model, "double_blocks"):
        for block in model.double_blocks:
            _wrap_double(block)
    if hasattr(model, "single_blocks"):
        for block in model.single_blocks:
            _wrap_single(block)

    model._mori_grad_ckpt_enabled = True


def enable_rope_pe_cache(model: nn.Module) -> None:
    """Cache fixed-resolution RoPE `pe` and `img_ids` directly on device to eliminate H2D syncs."""
    if getattr(model, "_mori_rope_cache_enabled", False):
        return

    h_in, w_in = model.input_shape
    patch_size = model.patch_size
    h_p, w_p = h_in // patch_size, w_in // patch_size
    expected_seq = h_p * w_p

    # 1. Cache pe_embedder output cho lưới (h_p, w_p) cố định theo từng device
    pe_embedder = model.pe_embedder
    orig_pe_forward = pe_embedder.forward
    pe_cache: dict[tuple[int, str], Tensor] = {}

    def cached_pe_forward(ids: Tensor) -> Tensor:
        if ids.ndim == 3 and ids.shape[1] == expected_seq and ids.shape[2] == 3:
            key = (expected_seq, str(ids.device))
            cached = pe_cache.get(key)
            if cached is None:
                base_ids = ids[:1].detach()
                cached = orig_pe_forward(base_ids).detach()
                pe_cache[key] = cached
            return cached.expand(ids.shape[0], -1, -1, -1, -1, -1)
        return orig_pe_forward(ids)

    pe_embedder.forward = cached_pe_forward  # type: ignore[method-assign]
    model._mori_pe_cache = pe_cache

    # 2. Cache img_ids ngay trên device đích trong hàm prepare() của module chứa TryOnModel
    model_mod = sys.modules.get(model.__class__.__module__)
    if model_mod is not None and hasattr(model_mod, "prepare") and not getattr(model_mod, "_mori_prepare_cached", False):
        from einops import rearrange, repeat

        orig_prepare = model_mod.prepare
        ids_cache: dict[tuple[int, int, str], Tensor] = {}

        def cached_prepare(img: Tensor, patch_size: int = 1):
            bs, _, h, w = img.shape
            packed = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch_size, pw=patch_size)
            if packed.shape[0] == 1 and bs > 1:
                packed = repeat(packed, "1 ... -> bs ...", bs=bs)
            hp, wp = h // patch_size, w // patch_size
            key = (hp, wp, str(img.device))
            base_ids = ids_cache.get(key)
            if base_ids is None:
                grid = torch.zeros((hp, wp, 3), device=img.device, dtype=torch.float32)
                grid[..., 1] = torch.arange(hp, device=img.device, dtype=torch.float32)[:, None]
                grid[..., 2] = torch.arange(wp, device=img.device, dtype=torch.float32)[None, :]
                base_ids = grid.reshape(1, hp * wp, 3)
                ids_cache[key] = base_ids
            return packed, base_ids.expand(bs, -1, -1)

        model_mod.prepare = cached_prepare
        model_mod._mori_orig_prepare = orig_prepare
        model_mod._mori_prepare_cached = True

    model._mori_rope_cache_enabled = True


def cast_frozen_to_dtype(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast frozen base parameters/buffers to target dtype (e.g. bfloat16) while keeping LoRA params in float32."""
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
        else:
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(dtype=dtype)


def verify_frozen_parameters(model: nn.Module) -> tuple[int, int]:
    """Verify all base/embedder/final_layer weights are frozen and only LoRA params are trainable."""
    violations: list[str] = []
    trainable = 0
    total = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
            if any(name == pfx or name.startswith(pfx + ".") for pfx in FROZEN_ROOT_PREFIXES):
                violations.append(f"Module cấm train đang mở grad: {name}")
            elif "lora_" not in name:
                violations.append(f"Tham số không phải LoRA đang mở grad: {name}")
    if violations:
        raise RuntimeError("Vi phạm đóng băng tham số:\n  - " + "\n  - ".join(violations[:10]))
    if trainable == 0:
        raise RuntimeError("Không có tham số LoRA nào được gắn (trainable == 0).")
    return trainable, total


def apply_lora_to_tryon_model(model: nn.Module, config: LoRAConfig) -> nn.Module:
    """Freeze TryOnModel, inject LoRA adapters, verify freezing, and apply VRAM/RoPE optimizations."""
    for param in model.parameters():
        param.requires_grad = False

    pattern_str = build_lora_target_regex(train_patch_mixer=config.train_patch_mixer)
    pattern = re.compile(pattern_str)

    backend = config.backend
    if backend == "auto":
        if importlib.util.find_spec("peft") is not None:
            try:
                matched = _inject_peft_lora(model, pattern_str, config)
                backend = "peft"
            except ImportError as exc:
                print(
                    f"Cảnh báo: Không thể dùng backend 'peft' ({exc}). "
                    "Tự động chuyển sang backend LoRA 'native' (tương đương về toán học và zero-init).",
                    file=sys.stderr,
                )
                for param in model.parameters():
                    param.requires_grad = False
                matched = _inject_native_lora(model, pattern, config)
                backend = "native"
        else:
            matched = _inject_native_lora(model, pattern, config)
            backend = "native"
    elif backend == "peft":
        matched = _inject_peft_lora(model, pattern_str, config)
    elif backend == "native":
        matched = _inject_native_lora(model, pattern, config)
    else:
        raise ValueError(f"LoRA backend không hợp lệ: {backend!r}")

    if not matched:
        raise RuntimeError(f"Không khớp module nào với regex LoRA: {pattern_str}")

    if config.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    if config.cache_rope_pe:
        enable_rope_pe_cache(model)

    trainable, total = verify_frozen_parameters(model)
    model._mori_lora_info = {
        "backend": backend,
        "rank": config.rank,
        "alpha": config.alpha,
        "dropout": config.dropout,
        "train_patch_mixer": config.train_patch_mixer,
        "trainable_params": trainable,
        "total_params": total,
        "matched_count": len(matched),
    }
    return model


def extract_lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Return a CPU float32 state dict containing ONLY trainable LoRA parameters."""
    return {
        name: param.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad and "lora_" in name
    }


def save_lora_weights(model: nn.Module, path: str | Path) -> Path:
    """Save ONLY LoRA weights to safetensors."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(extract_lora_state_dict(model), str(out_path))
    return out_path


def _canonical_lora_key(key: str) -> str:
    """Normalize PEFT vs native LoRA parameter key to `<module_path>.lora_<A|B>`."""
    normalized = key.replace(".default.weight", "")
    if normalized.endswith(".weight") and ".lora_" in normalized:
        normalized = normalized[: -len(".weight")]
    return normalized


def load_lora_weights(model: nn.Module, path: str | Path) -> list[str]:
    """Load LoRA weights from safetensors strictly matching trainable LoRA keys.

    Hỗ trợ tự động ánh xạ giữa khóa PEFT (`*.lora_A.default.weight`) và khóa native
    (`*.lora_A`) để checkpoint train trên GPU (PEFT) dùng được ở mọi môi trường.
    """
    loaded = safetensors_load_file(str(path), device="cpu")
    param_map = dict(model.named_parameters())
    trainable_lora_keys = [k for k in param_map if param_map[k].requires_grad and "lora_" in k]

    # Khớp trực tiếp trước; nếu lệch định dạng khóa PEFT <-> native thì chuẩn hóa theo tên gốc
    if set(loaded.keys()) == set(trainable_lora_keys):
        matched_pairs = [(k, loaded[k]) for k in sorted(trainable_lora_keys)]
    else:
        loaded_by_canon = {_canonical_lora_key(k): (k, v) for k, v in loaded.items()}
        target_by_canon = {_canonical_lora_key(k): k for k in trainable_lora_keys}
        missing = sorted(set(target_by_canon.keys()) - set(loaded_by_canon.keys()))
        unexpected = sorted(set(loaded_by_canon.keys()) - set(target_by_canon.keys()))
        if missing or unexpected:
            raise RuntimeError(f"Lệch khóa LoRA: missing={missing[:5]}, unexpected={unexpected[:5]}")
        matched_pairs = [
            (target_by_canon[canon], loaded_by_canon[canon][1])
            for canon in sorted(target_by_canon.keys())
        ]

    with torch.no_grad():
        for name, tensor in matched_pairs:
            param = param_map[name]
            if tuple(param.shape) != tuple(tensor.shape):
                raise RuntimeError(
                    f"Lệch shape trọng số LoRA tại {name}: model={tuple(param.shape)}, file={tuple(tensor.shape)}"
                )
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    return [name for name, _ in matched_pairs]


def resolve_lora_weights_file(
    checkpoint_path: str | Path,
    *,
    weights_mode: str = "ema",
) -> tuple[Path, Path | None]:
    """Phân giải đường dẫn file .safetensors và file training_state.pt (nếu có) từ checkpoint dir/file.

    Hỗ trợ:
    - File `.safetensors` trực tiếp
    - Thư mục checkpoint (`checkpoint-000200`) chứa `ema_weights.safetensors` / `lora_weights.safetensors`
    - Thư mục cha chứa `latest_checkpoint.txt` hoặc `checkpoint-*`, hoặc đường dẫn kết thúc bằng `/latest`
    """
    if weights_mode not in ("ema", "raw"):
        raise ValueError(f"weights_mode không hợp lệ: {weights_mode!r} (chỉ hỗ trợ 'ema' hoặc 'raw')")

    raw = Path(checkpoint_path).expanduser()
    if raw.name == "latest" and not raw.exists():
        parent = raw.parent.resolve()
        marker = parent / "latest_checkpoint.txt"
        if marker.is_file():
            target_dir = parent / marker.read_text(encoding="utf-8").strip()
        else:
            candidates = sorted(p for p in parent.glob("checkpoint-*") if p.is_dir())
            target_dir = candidates[-1] if candidates else Path()
        if not target_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy checkpoint mới nhất trong {parent}")
        raw = target_dir

    resolved = raw.resolve()
    if resolved.is_file():
        if resolved.suffix.lower() != ".safetensors":
            raise ValueError(f"File trọng số LoRA phải có đuôi .safetensors: {resolved}")
        state_file = resolved.parent / "training_state.pt"
        return resolved, (state_file if state_file.is_file() else None)

    if not resolved.is_dir():
        raise FileNotFoundError(f"Không tìm thấy checkpoint LoRA: {resolved}")

    ckpt_dir = resolved
    if not (ckpt_dir / "lora_weights.safetensors").is_file() and not (ckpt_dir / "ema_weights.safetensors").is_file():
        marker = ckpt_dir / "latest_checkpoint.txt"
        if marker.is_file():
            candidate = ckpt_dir / marker.read_text(encoding="utf-8").strip()
            if candidate.is_dir():
                ckpt_dir = candidate
        else:
            candidates = sorted(p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir())
            if candidates:
                ckpt_dir = candidates[-1]

    preferred = "ema_weights.safetensors" if weights_mode == "ema" else "lora_weights.safetensors"
    fallback = "lora_weights.safetensors" if weights_mode == "ema" else "ema_weights.safetensors"
    weights_file = ckpt_dir / preferred
    if not weights_file.is_file():
        alt = ckpt_dir / fallback
        if alt.is_file() and weights_mode == "ema":
            weights_file = alt
        else:
            raise FileNotFoundError(f"Không thấy {preferred} trong thư mục checkpoint: {ckpt_dir}")
    state_file = ckpt_dir / "training_state.pt"
    return weights_file, (state_file if state_file.is_file() else None)


def load_lora_checkpoint_into_model(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    weights_mode: str = "ema",
    alpha_override: float | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    backend: str = "auto",
) -> dict[str, object]:
    """Attach LoRA adapters to an already-loaded TryOnModel and load checkpoint weights for inference."""
    weights_file, state_file = resolve_lora_weights_file(checkpoint_path, weights_mode=weights_mode)
    raw_tensors = safetensors_load_file(str(weights_file), device="cpu")
    if not raw_tensors:
        raise RuntimeError(f"File LoRA rỗng: {weights_file}")

    # Suy luận rank & train_patch_mixer từ tensor, ưu tiên config lưu trong training_state.pt nếu có
    inferred_rank = None
    inferred_patch_mixer = False
    for k, t in raw_tensors.items():
        canon = _canonical_lora_key(k)
        if canon.startswith("x_patch_mixer."):
            inferred_patch_mixer = True
        if canon.endswith(".lora_A") and inferred_rank is None:
            inferred_rank = int(t.shape[0])
    if inferred_rank is None:
        raise RuntimeError(f"Không suy luận được LoRA rank từ {weights_file}")

    rank = inferred_rank
    alpha = float(rank)
    train_patch_mixer = inferred_patch_mixer
    global_step: int | None = None
    if state_file is not None:
        state = torch.load(str(state_file), map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            if "global_step" in state:
                global_step = int(state["global_step"])
            lora_cfg_dict = (state.get("config") or {}).get("lora") or {}
            if "rank" in lora_cfg_dict:
                rank = int(lora_cfg_dict["rank"])
            if "alpha" in lora_cfg_dict:
                alpha = float(lora_cfg_dict["alpha"])
            if "train_patch_mixer" in lora_cfg_dict:
                train_patch_mixer = bool(lora_cfg_dict["train_patch_mixer"])
    if alpha_override is not None:
        alpha = float(alpha_override)

    lora_cfg = LoRAConfig(
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        train_patch_mixer=train_patch_mixer,
        gradient_checkpointing=False,
        cache_rope_pe=False,
        backend=backend,
    )
    apply_lora_to_tryon_model(model, lora_cfg)
    loaded_keys = load_lora_weights(model, weights_file)

    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    target_dtype = dtype
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = False
                if target_dtype is not None:
                    param.data = param.data.to(device=target_device, dtype=target_dtype)
                else:
                    param.data = param.data.to(device=target_device)
    model.eval()
    return {
        "weights_file": str(weights_file),
        "weights_mode": "ema" if weights_file.name == "ema_weights.safetensors" else "raw",
        "rank": rank,
        "alpha": alpha,
        "train_patch_mixer": train_patch_mixer,
        "global_step": global_step,
        "loaded_tensors": len(loaded_keys),
        "backend": getattr(model, "_mori_lora_info", {}).get("backend", backend),
    }


class EMAModel:
    """Exponential Moving Average tracking ONLY trainable LoRA parameters in float32."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay phải nằm trong [0, 1), nhận {decay}")
        self.decay = decay
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        effective_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, param in model.named_parameters():
            if name in self.shadow:
                src = param.detach().to(device=self.shadow[name].device, dtype=torch.float32)
                self.shadow[name].mul_(effective_decay).add_(src, alpha=1.0 - effective_decay)

    @contextmanager
    def apply_shadow(self, model: nn.Module):
        """Temporarily swap EMA weights into model (e.g. for validation) and restore afterwards."""
        backup: dict[str, Tensor] = {}
        param_map = dict(model.named_parameters())
        with torch.no_grad():
            for name, shadow_tensor in self.shadow.items():
                param = param_map[name]
                backup[name] = param.detach().clone()
                param.copy_(shadow_tensor.to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, orig in backup.items():
                    param_map[name].copy_(orig)

    def state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.shadow.items()}

    def save_safetensors(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        safetensors_save_file(self.state_dict(), str(out_path))
        return out_path

    def load_safetensors(self, path: str | Path) -> None:
        loaded = safetensors_load_file(str(path), device="cpu")
        for name in self.shadow:
            if name not in loaded:
                raise RuntimeError(f"Thiếu khóa EMA: {name}")
            self.shadow[name].copy_(loaded[name].to(device=self.shadow[name].device, dtype=torch.float32))
