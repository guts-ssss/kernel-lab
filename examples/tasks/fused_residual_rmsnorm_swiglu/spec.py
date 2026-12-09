"""Task 1: Fused Residual-Add + RMSNorm + SwiGLU Gating (BF16).

Mathematical contract:
  h = x + residual                                   (returned as residual_out, bf16)
  rms = rsqrt(mean(h^2, dim=-1, keepdim=True) + eps) (fp32/fp64 reduction)
  y_norm = h * rms * weight
  out = silu(y_norm + gate_bias) * up                (returned as out, bf16)
"""
from __future__ import annotations

from typing import Any
import torch
import torch.nn.functional as F

EPS = 1e-6


def get_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "m2048_n2048", "M": 2048, "N": 2048},
        {"case_id": "m4096_n3584", "M": 4096, "N": 3584},
        {"case_id": "m4099_n4096", "M": 4099, "N": 4096},
        {"case_id": "m8192_n5120", "M": 8192, "N": 5120},
        {"case_id": "m4096_n7168", "M": 4096, "N": 7168},
        {"case_id": "m8192_n8192", "M": 8192, "N": 8192},
    ]


def get_robustness_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "rob_small_odd", "M": 17, "N": 1537, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_unaligned_wide", "M": 1029, "N": 6145, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_large_scale", "M": 512, "N": 4096, "dist": "large", "tol_scale": 3.0},
        {"case_id": "rob_zeros", "M": 128, "N": 2048, "dist": "zeros", "tol_scale": 1.0},
        {"case_id": "rob_skewed", "M": 257, "N": 9217, "dist": "skewed", "tol_scale": 2.0},
    ]


def make_inputs(case: dict[str, Any], seed: int, device: str = "cuda") -> dict[str, Any]:
    M = int(case["M"])
    N = int(case["N"])
    dist = case.get("dist", "normal")
    g = torch.Generator(device=device).manual_seed(seed)
    if dist == "zeros":
        x = torch.zeros((M, N), device=device, dtype=torch.bfloat16)
        residual = torch.zeros((M, N), device=device, dtype=torch.bfloat16)
        up = torch.zeros((M, N), device=device, dtype=torch.bfloat16)
    elif dist == "large":
        x = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 15.0).to(torch.bfloat16)
        residual = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 15.0).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 2.0).to(torch.bfloat16)
    elif dist == "skewed":
        x = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 2.0 + 3.0).to(torch.bfloat16)
        residual = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.5 - 1.0).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.5 + 0.5).to(torch.bfloat16)
    else:
        x = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
        residual = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)

    weight = (1.0 + 0.2 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    gate_bias = (0.1 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    return {
        "x": x,
        "residual": residual,
        "weight": weight,
        "gate_bias": gate_bias,
        "up": up,
        "eps": EPS,
    }


def golden_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    gate_bias: torch.Tensor,
    up: torch.Tensor,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 mathematical golden reference."""
    xf = x.to(torch.float64)
    rf = residual.to(torch.float64)
    wf = weight.to(torch.float64)
    bf = gate_bias.to(torch.float64)
    uf = up.to(torch.float64)

    h = xf + rf
    rms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + float(eps))
    y = h * rms * wf + bf
    out = (y * torch.sigmoid(y)) * uf
    return out.to(torch.bfloat16), h.to(torch.bfloat16)
