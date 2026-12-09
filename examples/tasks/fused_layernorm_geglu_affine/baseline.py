"""Fixed starting PyTorch eager baseline for Task 2."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def kernel_forward(
    x: torch.Tensor,
    residual: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    up: torch.Tensor,
    up_bias: torch.Tensor,
    out_scale: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    hf = x.to(torch.float32) + residual.to(torch.float32)
    h = hf.to(x.dtype)
    mu = hf.mean(dim=-1, keepdim=True)
    diff = hf - mu
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps) * ln_weight.to(torch.float32) + ln_bias.to(torch.float32)
    gelu_y = F.gelu(y, approximate="tanh")
    out = (gelu_y * (up.to(torch.float32) + up_bias.to(torch.float32)) * out_scale.to(torch.float32)).to(x.dtype)
    return out, h
