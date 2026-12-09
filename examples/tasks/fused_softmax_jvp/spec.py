"""Task 3 (Cross-Family Holdout): Fused Temperature-Scaled Softmax JVP (BF16).

Mathematical contract (router / attention backward core):
  z = (logits + bias) * inv_temp
  p = softmax(z, dim=-1)                              (fp32/fp64 max-stabilized)
  dot = sum(p * grad_out, dim=-1, keepdim=True)
  grad_logits = p * (grad_out - dot) * inv_temp       (returned as bf16)
"""
from __future__ import annotations

from typing import Any
import torch


def get_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "m2048_n2048", "M": 2048, "N": 2048, "inv_temp": 0.5},
        {"case_id": "m4096_n3072", "M": 4096, "N": 3072, "inv_temp": 0.25},
        {"case_id": "m8192_n4096", "M": 8192, "N": 4096, "inv_temp": 1.0},
        {"case_id": "m4096_n6144", "M": 4096, "N": 6144, "inv_temp": 0.75},
        {"case_id": "m8192_n8192", "M": 8192, "N": 8192, "inv_temp": 0.5},
        {"case_id": "m4096_n12288", "M": 4096, "N": 12288, "inv_temp": 0.5},
    ]


def get_robustness_workloads() -> list[dict[str, Any]]:
    return [
        {"case_id": "rob_small_odd", "M": 19, "N": 1027, "inv_temp": 0.5, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_unaligned_wide", "M": 513, "N": 7777, "inv_temp": 0.5, "dist": "normal", "tol_scale": 1.5},
        {"case_id": "rob_extreme_logits", "M": 256, "N": 4096, "inv_temp": 1.0, "dist": "extreme", "tol_scale": 2.0},
        {"case_id": "rob_zeros", "M": 128, "N": 2048, "inv_temp": 1.0, "dist": "zeros", "tol_scale": 1.0},
    ]


def make_inputs(case: dict[str, Any], seed: int, device: str = "cuda") -> dict[str, Any]:
    M = int(case["M"])
    N = int(case["N"])
    inv_temp = float(case.get("inv_temp", 0.5))
    dist = case.get("dist", "normal")
    g = torch.Generator(device=device).manual_seed(seed)
    if dist == "zeros":
        logits = torch.zeros((M, N), device=device, dtype=torch.bfloat16)
        grad_out = torch.zeros((M, N), device=device, dtype=torch.bfloat16)
    elif dist == "extreme":
        logits = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 30.0 + 80.0).to(torch.bfloat16)
        grad_out = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 5.0).to(torch.bfloat16)
    else:
        logits = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 2.0).to(torch.bfloat16)
        grad_out = (torch.randn((M, N), generator=g, device=device, dtype=torch.float32) * 2.0).to(torch.bfloat16)
    bias = (0.2 * torch.randn((N,), generator=g, device=device, dtype=torch.float32)).to(torch.bfloat16)
    return {
        "logits": logits,
        "bias": bias,
        "grad_out": grad_out,
        "inv_temp": inv_temp,
    }


def golden_reference(
    logits: torch.Tensor,
    bias: torch.Tensor,
    grad_out: torch.Tensor,
    inv_temp: float = 0.5,
) -> torch.Tensor:
    z = (logits.to(torch.float64) + bias.to(torch.float64)) * float(inv_temp)
    z_max = torch.max(z, dim=-1, keepdim=True).values
    exp_z = torch.exp(z - z_max)
    p = exp_z / torch.sum(exp_z, dim=-1, keepdim=True)
    go = grad_out.to(torch.float64)
    dot = torch.sum(p * go, dim=-1, keepdim=True)
    return (p * (go - dot) * float(inv_temp)).to(torch.bfloat16)
