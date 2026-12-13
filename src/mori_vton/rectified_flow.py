"""Rectified Flow math, CFG dropout mask, loss, and Euler sampler matching upstream FASHN VTON 1.5.

Upstream convention (fashn-AI/fashn-vton-1.5 commit 7c0f10af3f91ad4048fe9729c470a13ef905d25a):
- t = 0.0: pure Gaussian noise eps ~ N(0, I)
- t = 1.0: clean RGB pixel image x_1 in [-1, 1]
- Linear trajectory: x_t = (1 - t) * eps + t * x_1
- Target velocity:   v_target = dx_t / dt = x_1 - eps
- Inference Euler:   dt = t_next - t_curr > 0; x <- x + dt * v_guided
- Time embedding inside TryOnModel multiplies t by time_factor=1000.0, so t MUST stay in [0, 1].
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from PIL import Image


def time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    """Apply Rectified Flow time shift matching upstream fashn_vton.utils.sampling.time_shift."""
    exp_mu = math.exp(mu)
    return exp_mu / (exp_mu + (1.0 / t - 1.0) ** sigma)


def get_rf_schedule(num_steps: int, mu: float = 1.5, reverse: bool = True) -> list[float]:
    """Generate shifted Rectified Flow schedule from t=0 to t=1 (reverse=True).

    Exact match with upstream fashn_vton/utils/sampling.py#L23-L43.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps phải >= 1, nhận {num_steps}")
    shift_mu = -mu if reverse else mu
    timesteps = torch.linspace(1.0, 0.0, num_steps + 1)
    timesteps = time_shift(shift_mu, 1.0, timesteps)
    values = timesteps.tolist()
    return values[::-1] if reverse else values


def sample_rf_timesteps(
    batch_size: int,
    device: torch.device | str,
    *,
    mu: float = 1.5,
    method: str = "logit_normal_shifted",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    eps: float = 1e-5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample training timesteps t in (0, 1) aligned with FASHN's t=0 (noise) -> t=1 (data) schedule.

    Note: Because FASHN defines t=0 as high noise and shifts inference via mu_eff = -mu
    (get_rf_schedule with reverse=True), applying time_shift(-mu, 1.0, u) concentrates
    training steps in the same high-noise region (smaller t) as inference.
    """
    if method == "logit_normal_shifted":
        z = torch.randn((batch_size,), device=device, dtype=torch.float32, generator=generator)
        u = torch.sigmoid(logit_mean + logit_std * z)
    elif method == "uniform_shifted":
        u = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
    elif method == "uniform":
        u = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
        return u.clamp(eps, 1.0 - eps)
    else:
        raise ValueError(f"method lấy mẫu timestep không hợp lệ: {method!r}")

    u = u.clamp(eps, 1.0 - eps)
    t = time_shift(-mu, 1.0, u)
    return t.clamp(eps, 1.0 - eps).to(dtype=torch.float32)


def rectified_flow_interpolate(
    x_1: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute x_t = (1 - t) * noise + t * x_1 and velocity target v_target = x_1 - noise."""
    if x_1.shape != noise.shape:
        raise ValueError(f"Shape x_1 {tuple(x_1.shape)} != noise {tuple(noise.shape)}")
    if t.ndim != 1 or t.shape[0] != x_1.shape[0]:
        raise ValueError(f"t phải có shape (B,), nhận {tuple(t.shape)} cho B={x_1.shape[0]}")
    t_view = t.view(-1, 1, 1, 1).to(device=x_1.device, dtype=x_1.dtype)
    x_t = (1.0 - t_view) * noise + t_view * x_1
    v_target = x_1 - noise
    return x_t, v_target


def sample_cfg_mask(
    batch_size: int,
    cfg_drop_prob: float,
    device: torch.device | str,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return boolean keep-mask (B,) matching TryOnModel.forward(mask=...).

    True keeps all conditions; False triggers apply_conditional_dropout (zeros all 4 conditioning
    image/pose tensors and sets garment_categories to null class 0).
    """
    if not (0.0 <= cfg_drop_prob <= 1.0):
        raise ValueError(f"cfg_drop_prob phải nằm trong [0, 1], nhận {cfg_drop_prob}")
    if cfg_drop_prob == 0.0:
        return torch.ones(batch_size, device=device, dtype=torch.bool)
    if cfg_drop_prob == 1.0:
        return torch.zeros(batch_size, device=device, dtype=torch.bool)
    return torch.rand(batch_size, device=device, generator=generator) >= cfg_drop_prob


def compute_rf_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
    """Compute Rectified Flow velocity MSE strictly in float32 for numerical stability."""
    return F.mse_loss(v_pred.float(), v_target.float())


def tensor_to_pil_neg1_1(tensor: torch.Tensor) -> Image.Image:
    """Convert a single (3, H, W) tensor in [-1, 1] to an RGB PIL Image matching upstream tensor_to_pil."""
    img = tensor.detach().float().clamp(-1.0, 1.0)
    img = ((img + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)
    arr = img.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


@torch.inference_mode()
def euler_sample_tryon(
    model: torch.nn.Module,
    *,
    ca_images: torch.Tensor,
    garment_images: torch.Tensor,
    person_poses: torch.Tensor,
    garment_poses: torch.Tensor,
    garment_categories: torch.Tensor,
    num_timesteps: int = 30,
    time_shift_mu: float = 1.5,
    guidance_scale: float = 1.5,
    skip_cfg_last_n_steps: int = 1,
    generator: torch.Generator | None = None,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Euler Rectified Flow sampler matching upstream TryOnPipeline._sample().

    Returns generated float32 tensor in [-1, 1] with shape (B, C, H, W).
    """
    device, dtype = ca_images.device, ca_images.dtype
    batch_size = ca_images.shape[0]
    channels_in = getattr(model, "channels_in", 3)
    h, w = model.input_shape

    if initial_noise is not None:
        images = initial_noise.to(device=device, dtype=dtype).clone()
    else:
        images = torch.randn((batch_size, channels_in, h, w), dtype=dtype, device=device, generator=generator)

    timesteps = get_rf_schedule(num_steps=num_timesteps, mu=time_shift_mu, reverse=True)
    model_kwargs = {
        "person_poses": person_poses,
        "garment_poses": garment_poses,
        "ca_images": ca_images,
        "garment_images": garment_images,
        "garment_categories": garment_categories,
    }

    for step_idx, (t_curr, t_next) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        dt = t_next - t_curr
        t_vec = torch.full((batch_size,), t_curr, dtype=dtype, device=device)

        pred = model.forward_for_cfg(images, t_vec, **model_kwargs)
        v_c, v_u = pred["v_c"], pred["v_u"]

        if skip_cfg_last_n_steps > 0 and step_idx >= num_timesteps - skip_cfg_last_n_steps:
            v_guided = v_c
        else:
            v_guided = v_u + guidance_scale * (v_c - v_u)

        images = images + dt * v_guided

    return images.to(dtype=torch.float32).clamp_(-1.0, 1.0)
