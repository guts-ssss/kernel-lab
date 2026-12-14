"""Thin SOL-ExecBench adapter for cklab.

Provides clean B200 (`sm_100a`) submission sanitization, SOL score computation,
and Solution packaging helpers without coupling cklab's core modules to benchmark scripts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import dump_json, load_json


def sanitize_b200_solution(solution: dict[str, Any]) -> dict[str, Any]:
    """Produce a clean B200-ready SOL-ExecBench `solution.json` (`sm_100f` -> `sm_100a`)."""
    out = json.loads(json.dumps(solution))
    spec = out.get("spec") or {}
    spec["target_hardware"] = ["B200"]
    co = spec.get("compile_options") or {}
    cuda_cflags = co.get("cuda_cflags")
    if isinstance(cuda_cflags, list) and cuda_cflags:
        cleaned: list[str] = []
        for flag in cuda_cflags:
            s = str(flag)
            if "compute_100f" in s or "sm_100f" in s:
                cleaned.append("-gencode=arch=compute_100a,code=sm_100a")
            else:
                cleaned.append(s)
        co["cuda_cflags"] = cleaned
        spec["compile_options"] = co
    out["spec"] = spec
    return out


def compute_sol_score(
    candidate_ms: float,
    baseline_ms: float,
    sol_bound_ms: float,
) -> float:
    """Piecewise-linear SOL-ExecBench score: 0.5 at baseline, 1.0 at SOL bound."""
    if candidate_ms <= 0.0:
        return 0.0
    if sol_bound_ms > 0.0 and candidate_ms <= sol_bound_ms:
        return 1.0
    if baseline_ms > sol_bound_ms > 0.0 and candidate_ms <= baseline_ms:
        return 0.5 + 0.5 * (baseline_ms - candidate_ms) / (baseline_ms - sol_bound_ms)
    if baseline_ms > 0.0:
        return max(0.0, 0.5 * (baseline_ms / candidate_ms))
    return 0.0


def export_b200_solution_file(src_solution_json: Path, dst_solution_json: Path) -> dict[str, Any]:
    """Read a locally evaluated solution JSON and write its sanitized B200 submission copy."""
    raw = load_json(Path(src_solution_json))
    clean = sanitize_b200_solution(raw)
    dump_json(Path(dst_solution_json), clean)
    return clean
