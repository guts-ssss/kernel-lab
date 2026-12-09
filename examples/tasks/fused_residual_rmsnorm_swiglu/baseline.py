"""Fixed starting PyTorch eager baseline for Task 1."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def kernel_forward(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    gate_bias: torch.Tensor,
    up: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x + residual
    hf = h.to(torch.float32)
    inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (hf * inv_rms) * weight.to(torch.float32) + gate_bias.to(torch.float32)
    out = (F.silu(y) * up.to(torch.float32)).to(x.dtype)
    return out, h
