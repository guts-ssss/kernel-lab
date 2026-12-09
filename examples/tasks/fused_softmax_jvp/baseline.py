"""Fixed starting PyTorch eager baseline for Task 3."""
from __future__ import annotations

import torch


def kernel_forward(
    logits: torch.Tensor,
    bias: torch.Tensor,
    grad_out: torch.Tensor,
    inv_temp: float = 0.5,
) -> torch.Tensor:
    z = (logits.to(torch.float32) + bias.to(torch.float32)) * inv_temp
    p = torch.softmax(z, dim=-1)
    go = grad_out.to(torch.float32)
    dot = torch.sum(p * go, dim=-1, keepdim=True)
    return (p * (go - dot) * inv_temp).to(logits.dtype)
