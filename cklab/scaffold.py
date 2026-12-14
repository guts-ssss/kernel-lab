"""Ergonomic task scaffolding, 10-line YAML config loader, and PyTorch adapter helpers."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from .models import MetricBudget, TaskContract

DEFAULT_PROD_PLAYBOOK_DIR = os.environ.get("CKLAB_PLAYBOOK_DIR", "./playbook")
DEFAULT_WORKSPACE = os.environ.get("CKLAB_WORKSPACE", "infra-flex")
DEFAULT_LLM_MODEL = os.environ.get("CKLAB_LLM_MODEL", "")
DEFAULT_LLM_URL = os.environ.get("CKLAB_LLM_BASE_URL", "")

VALID_TEMPLATES = ("forward", "fwd_bwd", "quant_gemm", "attention")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", text.strip().lower()).strip("_")
    return s or "custom_kernel"


def from_torch_module(
    fn_or_module: Callable[..., Any],
    workloads: list[dict[str, Any]],
    make_inputs: Callable[[dict[str, Any], int, str], Any],
    *,
    robustness_workloads: list[dict[str, Any]] | None = None,
    golden_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Build a standard `spec.py` hook dictionary from an existing PyTorch function or nn.Module.

    Typical 10-line onboarding in your task's `spec.py`:
        from cklab.scaffold import from_torch_module
        _SPEC = from_torch_module(my_op, WORKLOADS, make_inputs)
        get_workloads = _SPEC["get_workloads"]
        get_robustness_workloads = _SPEC["get_robustness_workloads"]
        make_inputs = _SPEC["make_inputs"]
        golden_reference = _SPEC["golden_reference"]
    """
    import torch

    def _to_fp64(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().to(torch.float64) if obj.is_floating_point() else obj.detach().clone()
        if isinstance(obj, tuple):
            return tuple(_to_fp64(x) for x in obj)
        if isinstance(obj, list):
            return [_to_fp64(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _to_fp64(v) for k, v in obj.items()}
        return obj

    def _default_golden(*args: Any, **kwargs: Any) -> Any:
        if golden_fn is not None:
            return golden_fn(*args, **kwargs)
        with torch.no_grad():
            if isinstance(fn_or_module, torch.nn.Module):
                mod64 = fn_or_module.to(dtype=torch.float64)
                return mod64(*_to_fp64(args), **_to_fp64(kwargs))
            return fn_or_module(*_to_fp64(args), **_to_fp64(kwargs))

    rob_wls = list(robustness_workloads) if robustness_workloads is not None else list(workloads[:2])
    return {
        "get_workloads": lambda: list(workloads),
        "get_robustness_workloads": lambda: list(rob_wls),
        "make_inputs": make_inputs,
        "golden_reference": _default_golden,
    }


def _render_yaml(data: dict[str, Any]) -> str:
    try:
        import yaml

        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    except Exception:
        lines = []
        for k, v in data.items():
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
        return "\n".join(lines) + "\n"


def _parse_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml

            data = yaml.safe_load(text)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse YAML config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must decode to a mapping/object")
    return data


def load_task_config(path_or_dir: Path) -> tuple[TaskContract, dict[str, Any], Path]:
    """Load either a compact `cklab.yaml` or a legacy `contract.json` (or a task directory).

    Returns `(TaskContract, run_defaults, resolved_config_path)`.
    """
    target = Path(path_or_dir).resolve()
    if target.is_dir():
        for cand in ("cklab.yaml", "cklab.yml", "contract.json"):
            p = target / cand
            if p.exists():
                cfg_path = p
                break
        else:
            raise FileNotFoundError(
                f"No cklab.yaml, cklab.yml, or contract.json found in directory {target}"
            )
    else:
        cfg_path = target
        if not cfg_path.exists():
            raise FileNotFoundError(f"Task config not found: {cfg_path}")

    raw = _parse_yaml_or_json(cfg_path)
    base_dir = cfg_path.parent

    def _resolve_rel(val: str | None, default_name: str) -> str:
        chosen = val or default_name
        p = Path(chosen)
        return str(p if p.is_absolute() else (base_dir / p).resolve())

    name = str(raw.get("name") or raw.get("task_id") or base_dir.name)
    task_id = str(raw.get("task_id") or _slugify(name))
    operator_family = str(raw.get("operator_family") or raw.get("family") or "fused_elementwise")
    hardware_target = str(raw.get("hardware_target") or raw.get("hardware") or "B300_sm103")
    dtype = str(raw.get("dtype") or "bf16")
    entry = str(raw.get("public_entry_symbol") or raw.get("entry") or "kernel_forward")

    spec_path = _resolve_rel(raw.get("problem_spec_path") or raw.get("spec"), "spec.py")
    baseline_path = _resolve_rel(raw.get("baseline_source_path") or raw.get("baseline"), "baseline.py")
    ref_path = _resolve_rel(raw.get("reference_spec_path") or raw.get("reference"), spec_path)

    budget_raw = dict(raw.get("budget") or {})
    if "atol" in raw and "max_abs_error" not in budget_raw:
        budget_raw["max_abs_error"] = float(raw["atol"])
    if "rtol" in raw and "max_rel_error" not in budget_raw:
        budget_raw["max_rel_error"] = float(raw["rtol"])
    if "target_speedup" in raw and "endpoint_target_speedup" not in budget_raw:
        budget_raw["endpoint_target_speedup"] = float(raw["target_speedup"])
    budget = MetricBudget.from_dict(budget_raw)

    btags = raw.get("bottleneck_tags") or raw.get("tags") or []
    if isinstance(btags, str):
        btags = [t.strip() for t in btags.split(",") if t.strip()]

    contract = TaskContract(
        task_id=task_id,
        name=name,
        operator_family=operator_family,
        hardware_target=hardware_target,
        dtype=dtype,
        problem_spec_path=spec_path,
        baseline_source_path=baseline_path,
        reference_spec_path=ref_path,
        public_entry_symbol=entry,
        target_release_count=raw.get("target_release_count"),
        budget=budget,
        bottleneck_tags=[str(x) for x in btags],
        notes=str(raw.get("notes") or ""),
    )

    run_defaults: dict[str, Any] = {
        "workspace": str(raw.get("workspace") or DEFAULT_WORKSPACE),
        "gpus": int(raw.get("gpus") if raw.get("gpus") is not None else 1),
        "trials": int(raw.get("trials") or raw.get("max_trials") or 16),
        "parallel": int(raw.get("parallel") or raw.get("parallel_children") or 2),
        "playbook_dir": str(raw.get("playbook_dir") or raw.get("playbook") or DEFAULT_PROD_PLAYBOOK_DIR),
        "playbook_mode": str(raw.get("playbook_mode") or "prior"),
        "model": str(raw.get("model") or DEFAULT_LLM_MODEL),
        "llm_url": str(raw.get("llm_url") or DEFAULT_LLM_URL),
        "temperature": float(raw.get("temperature") if raw.get("temperature") is not None else 0.2),
        "seed": raw.get("seed"),
        "warmup": int(raw.get("warmup") if raw.get("warmup") is not None else 8),
        "iters": int(raw.get("iters") if raw.get("iters") is not None else 24),
        "deadline": int(raw.get("deadline") if raw.get("deadline") is not None else 3600),
        "idle_timeout": int(raw.get("idle_timeout") if raw.get("idle_timeout") is not None else 900),
        "request_timeout": float(raw.get("request_timeout") if raw.get("request_timeout") is not None else 360.0),
        "extra_pythonpath": str(raw.get("extra_pythonpath") or ""),
        "bootstrap_cmd": str(raw.get("bootstrap_cmd") or ""),
        "runs_dir": str(
            (base_dir / raw["runs_dir"]).resolve()
            if raw.get("runs_dir") and not Path(raw["runs_dir"]).is_absolute()
            else (raw.get("runs_dir") or str((base_dir / "runs").resolve()))
        ),
    }
    return contract, run_defaults, cfg_path


_TEMPLATES: dict[str, dict[str, Any]] = {
    "forward": {
        "family": "rmsnorm_swiglu",
        "dtype": "bf16",
        "tags": ["memory_bound", "fusion", "reduction"],
        "atol": 2e-2,
        "rtol": 2e-2,
        "spec_py": '''"""cklab task spec: Fused RMSNorm + Residual Add (forward template)."""
from __future__ import annotations
import torch


def get_workloads() -> list[dict]:
    return [
        {"case_id": "decode_b8_h4096", "rows": 8, "cols": 4096},
        {"case_id": "prefill_b1024_h4096", "rows": 1024, "cols": 4096},
        {"case_id": "wide_b512_h6144", "rows": 512, "cols": 6144},
    ]


def get_robustness_workloads() -> list[dict]:
    return [
        {"case_id": "unaligned_r7_c1537", "rows": 7, "cols": 1537},
        {"case_id": "single_row_c2051", "rows": 1, "cols": 2051},
    ]


def make_inputs(case: dict, seed: int = 0, device: str = "cuda") -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
    r, c = int(case["rows"]), int(case["cols"])
    x = torch.randn((r, c), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
    res = torch.randn((r, c), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
    w = (1.0 + 0.1 * torch.randn((c,), generator=g, dtype=torch.float32)).to(device=device, dtype=dt)
    return {"x": x, "residual": res, "weight": w}


def golden_reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    h = x.to(torch.float64) + residual.to(torch.float64)
    rms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
    return (h * rms * weight.to(torch.float64)).to(x.dtype)
''',
        "baseline_py": '''"""Frozen PyTorch baseline for Fused RMSNorm + Residual Add."""
from __future__ import annotations
import torch


def kernel_forward(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    h = x + residual
    h_f32 = h.float()
    rms = torch.rsqrt(torch.mean(h_f32 * h_f32, dim=-1, keepdim=True) + 1e-6)
    return (h_f32 * rms).to(x.dtype) * weight
''',
    },
    "fwd_bwd": {
        "family": "fused_fwd_bwd",
        "dtype": "bf16",
        "tags": ["memory_bound", "autograd", "fusion", "backward"],
        "atol": 3e-2,
        "rtol": 3e-2,
        "spec_py": '''"""cklab task spec: Joint Forward + Backward SiLU-Gated MLP Activation (fwd_bwd template)."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def get_workloads() -> list[dict]:
    return [
        {"case_id": "s256_h4096", "rows": 256, "cols": 4096},
        {"case_id": "s1024_h4096", "rows": 1024, "cols": 4096},
        {"case_id": "s2048_h3072", "rows": 2048, "cols": 3072},
    ]


def get_robustness_workloads() -> list[dict]:
    return [
        {"case_id": "unaligned_r13_c1029", "rows": 13, "cols": 1029},
        {"case_id": "small_r3_c513", "rows": 3, "cols": 513},
    ]


def make_inputs(case: dict, seed: int = 0, device: str = "cuda") -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
    r, c = int(case["rows"]), int(case["cols"])
    gate = torch.randn((r, c), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
    up = torch.randn((r, c), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
    dout = torch.randn((r, c), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
    return {"gate": gate, "up": up, "dout": dout}


def golden_reference(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g64 = gate.to(torch.float64)
    u64 = up.to(torch.float64)
    d64 = dout.to(torch.float64)
    sig = torch.sigmoid(g64)
    silu_g = g64 * sig
    out = silu_g * u64
    dup = d64 * silu_g
    dgate = d64 * u64 * (sig * (1.0 + g64 * (1.0 - sig)))
    return out.to(gate.dtype), dgate.to(gate.dtype), dup.to(up.dtype)
''',
        "baseline_py": '''"""Frozen PyTorch baseline computing forward output and exact backward gradients."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def kernel_forward(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = gate.float()
    u = up.float()
    d = dout.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig
    out = silu_g * u
    dup = d * silu_g
    dgate = d * u * (sig * (1.0 + g * (1.0 - sig)))
    return out.to(gate.dtype), dgate.to(gate.dtype), dup.to(up.dtype)
''',
    },
    "quant_gemm": {
        "family": "fp8_gemm",
        "dtype": "fp8_bf16",
        "tags": ["tensor_core", "blockwise_quant", "gemm"],
        "atol": 5e-2,
        "rtol": 5e-2,
        "spec_py": '''"""cklab task spec: Block-Scaled Quantized GEMM (quant_gemm template)."""
from __future__ import annotations
import torch


def get_workloads() -> list[dict]:
    return [
        {"case_id": "m16_n1024_k1024", "m": 16, "n": 1024, "k": 1024},
        {"case_id": "m256_n1024_k1024", "m": 256, "n": 1024, "k": 1024},
        {"case_id": "m512_n2048_k1024", "m": 512, "n": 2048, "k": 1024},
    ]


def get_robustness_workloads() -> list[dict]:
    return [
        {"case_id": "unaligned_m17_n256_k256", "m": 17, "n": 256, "k": 256},
        {"case_id": "small_m4_n128_k128", "m": 4, "n": 128, "k": 128},
    ]


def make_inputs(case: dict, seed: int = 0, device: str = "cuda") -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
    blk = 128
    use_fp8 = device.startswith("cuda") and hasattr(torch, "float8_e4m3fn")
    qdt = torch.float8_e4m3fn if use_fp8 else torch.float32
    a = (0.25 * torch.randn((m, k), generator=g, dtype=torch.float32)).to(device=device, dtype=qdt)
    b = (0.25 * torch.randn((n, k), generator=g, dtype=torch.float32)).to(device=device, dtype=qdt)
    sa = (0.5 + 0.5 * torch.rand((m, k // blk), generator=g, dtype=torch.float32)).to(device=device)
    sb = (0.5 + 0.5 * torch.rand((n // blk, k // blk), generator=g, dtype=torch.float32)).to(device=device)
    return {"a": a, "b": b, "scale_a": sa, "scale_b": sb}


def golden_reference(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[0]
    blk = 128
    a64 = a.to(torch.float64).view(m, k // blk, blk) * scale_a.to(torch.float64).unsqueeze(-1)
    b64 = b.to(torch.float64).view(n // blk, blk, k // blk, blk) * scale_b.to(torch.float64)[:, None, :, None]
    out = a64.reshape(m, k) @ b64.reshape(n, k).T
    out_dt = torch.bfloat16 if a.is_cuda else torch.float32
    return out.to(out_dt)
''',
        "baseline_py": '''"""Frozen PyTorch baseline for 1x128 / 128x128 block-scaled quantized GEMM."""
from __future__ import annotations
import torch


def kernel_forward(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[0]
    blk = 128
    a32 = (a.float().view(m, k // blk, blk) * scale_a.float().unsqueeze(-1)).reshape(m, k)
    b32 = (b.float().view(n // blk, blk, k // blk, blk) * scale_b.float()[:, None, :, None]).reshape(n, k)
    out = a32 @ b32.T
    out_dt = torch.bfloat16 if a.is_cuda else torch.float32
    return out.to(out_dt)
''',
    },
    "attention": {
        "family": "attention",
        "dtype": "bf16",
        "tags": ["attention", "online_softmax", "tensor_core"],
        "atol": 2e-2,
        "rtol": 2e-2,
        "spec_py": '''"""cklab task spec: Scaled Dot-Product Causal Attention (attention template)."""
from __future__ import annotations
import math
import torch


def get_workloads() -> list[dict]:
    return [
        {"case_id": "b2_h8_s256_d64", "b": 2, "h": 8, "s": 256, "d": 64},
        {"case_id": "b4_h8_s512_d64", "b": 4, "h": 8, "s": 512, "d": 64},
    ]


def get_robustness_workloads() -> list[dict]:
    return [
        {"case_id": "unaligned_b1_h4_s137_d64", "b": 1, "h": 4, "s": 137, "d": 64},
        {"case_id": "short_b2_h2_s19_d64", "b": 2, "h": 2, "s": 19, "d": 64},
    ]


def make_inputs(case: dict, seed: int = 0, device: str = "cuda") -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
    shape = (int(case["b"]), int(case["h"]), int(case["s"]), int(case["d"]))
    q = (0.3 * torch.randn(shape, generator=g, dtype=torch.float32)).to(device=device, dtype=dt)
    k = (0.3 * torch.randn(shape, generator=g, dtype=torch.float32)).to(device=device, dtype=dt)
    v = (0.3 * torch.randn(shape, generator=g, dtype=torch.float32)).to(device=device, dtype=dt)
    return {"q": q, "k": k, "v": v}


def golden_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    s = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.to(torch.float64), k.to(torch.float64).transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones((s, s), dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.to(torch.float64)).to(q.dtype)
''',
        "baseline_py": '''"""Frozen PyTorch baseline for Scaled Dot-Product Causal Attention."""
from __future__ import annotations
import math
import torch


def kernel_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    s = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones((s, s), dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(q.dtype)
''',
    },
}


def init_task_scaffold(
    dest_dir: Path,
    *,
    template: str = "forward",
    name: str | None = None,
    dtype: str | None = None,
    family: str | None = None,
    hardware: str = "B300_sm103",
    workspace: str = DEFAULT_WORKSPACE,
    gpus: int = 1,
    trials: int = 16,
    playbook_dir: str = DEFAULT_PROD_PLAYBOOK_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a ready-to-run cklab task directory (`cklab.yaml`, `spec.py`, `baseline.py`)."""
    if template not in _TEMPLATES:
        raise ValueError(f"Unsupported template {template!r}; choose one of {VALID_TEMPLATES}")
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    tpl = _TEMPLATES[template]

    task_name = name or dest.name
    task_id = _slugify(task_name)
    cfg_data = {
        "name": task_name,
        "task_id": task_id,
        "family": family or tpl["family"],
        "dtype": dtype or tpl["dtype"],
        "hardware": hardware,
        "entry": "kernel_forward",
        "spec": "spec.py",
        "baseline": "baseline.py",
        "workspace": workspace,
        "gpus": int(gpus),
        "trials": int(trials),
        "parallel": 2,
        "playbook_dir": playbook_dir,
        "bottleneck_tags": list(tpl["tags"]),
        "atol": tpl["atol"],
        "rtol": tpl["rtol"],
    }

    written: list[str] = []
    files = {
        "cklab.yaml": _render_yaml(cfg_data),
        "spec.py": tpl["spec_py"],
        "baseline.py": tpl["baseline_py"],
    }
    for fname, content in files.items():
        p = dest / fname
        if p.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file {p} (pass --overwrite to replace)")
        p.write_text(content, encoding="utf-8")
        written.append(str(p))

    return {
        "task_dir": str(dest),
        "template": template,
        "task_id": task_id,
        "files": written,
        "next_command": f"cklab run {dest}",
    }
