"""Task 2 (Cross-Operator Holdout): Fused Residual + Affine LayerNorm + GeGLU + Scale (BF16).

Mathematical contract (distinct from Task 1):
  h = x + residual                                   (returned as residual_out, bf16)
  mu = mean(h, dim=-1, keepdim=True)                 (fp32/fp64 reduction)
  var = mean((h - mu)^2, dim=-1, keepdim=True)       (numerically stable centered variance!)
  y_ln = (h - mu) * rsqrt(var + eps) * ln_weight + ln_bias
  gelu(y) = 0.5 * y * (1 + tanh(sqrt(2/pi) * (y + 0.044715 * y^3)))
  out = (gelu(y_ln) * (up + up_bias)) * out_scale    (returned as out, bf16)
"""
from __future__ import annotations

import math
from typing import Any
import torch

EPS = 1e-5
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def get_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "m2048_n1536", "M": 2048, "N": 1536},
        {"case_id": "m3077_n3072", "M": 3077, "N": 3072},
        {"case_id": "m6144_n4608", "M": 6144, "N": 4608},
        {"case_id": "m4096_n6144", "M": 4096, "N": 6144},
        {"case_id": "m6144_n8192", "M": 6144, "N": 8192},
        {"case_id": "m4096_n10240", "M": 4096, "N": 10240},
    ]


def get_robustness_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "rob_small_prime", "M": 23, "N": 1279, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_wide_unaligned", "M": 517, "N": 9217, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_shifted_mean_cancel", "M": 256, "N": 4096, "dist": "shifted_mean", "tol_scale": 2.0},
        {"case_id": "rob_zeros", "M": 128, "N": 3072, "dist": "zeros", "tol_scale": 1.0},
        {"case_id": "rob_large_scale", "M": 512, "N": 5120, "dist": "large", "tol_scale": 3.0},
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
    elif dist == "shifted_mean":
        # Shifted large-mean input: traps naive E[x^2] - E[x]^2 variance cancellation
        # while staying well-resolved in BF16/FP32 for centered variance.
        x = (40.0 + 1.0 * torch.randn((M, N), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
        residual = (10.0 + 1.0 * torch.randn((M, N), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    elif dist == "large":
        x = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 12.0).to(torch.bfloat16)
        residual = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 12.0).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    else:
        x = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        residual = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        up = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)

    ln_weight = (1.0 + 0.2 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    ln_bias = (0.1 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    up_bias = (0.1 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    out_scale = (1.0 + 0.15 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    return {
        "x": x,
        "residual": residual,
        "ln_weight": ln_weight,
        "ln_bias": ln_bias,
        "up": up,
        "up_bias": up_bias,
        "out_scale": out_scale,
        "eps": EPS,
    }


def golden_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    up: torch.Tensor,
    up_bias: torch.Tensor,
    out_scale: torch.Tensor,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 mathematical golden reference."""
    h = x.to(torch.float64) + residual.to(torch.float64)
    mu = torch.mean(h, dim=-1, keepdim=True)
    diff = h - mu
    var = torch.mean(diff * diff, dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + float(eps)) * ln_weight.to(torch.float64) + ln_bias.to(torch.float64)
    gelu_y = 0.5 * y * (1.0 + torch.tanh(SQRT_2_OVER_PI * (y + 0.044715 * y * y * y)))
    out = (gelu_y * (up.to(torch.float64) + up_bias.to(torch.float64))) * out_scale.to(torch.float64)
    return out.to(torch.bfloat16), h.to(torch.bfloat16)
