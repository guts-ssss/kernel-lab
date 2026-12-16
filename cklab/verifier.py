"""External verification, anti-cheat, numerical dual-gate, timing & memory harness.

Runs completely outside the LLM. Designed to run inside an isolated worker
process on the target GPU (or CPU for unit tests / mock tasks).
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import statistics
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .hardware_model import estimate_workload_roofline, tensor_bytes
from .models import MetricBudget, sha256_file, sha256_text, utc_now

FORBIDDEN_IMPORT_ROOTS = {
    "subprocess",
    "urllib",
    "http",
    "requests",
    "socket",
    "ftplib",
    "shutil",
    "multiprocessing",
}

FORBIDDEN_CALL_NAMES = {
    "eval",
    "exec",
    "__import__",
    "open",
    "compile",
}

RUNTIME_TIMING_ATTRS = {
    "perf_counter",
    "perf_counter_ns",
    "monotonic",
    "Event",  # torch.cuda.Event runtime timing hack (CompoundingKernel §7)
}

SAFE_READONLY_ENV_VARS = {
    "CUTLASS_DIR",
    "CUTLASS_ROOT",
    "CUDA_HOME",
    "CUDA_PATH",
}


def _collect_safe_readonly_env_attr_ids(tree: ast.AST) -> set[int]:
    """Collect node ids of `os.environ` Attribute nodes used strictly as `os.environ.get(<WHITELIST>, ...)`."""
    safe_ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "environ"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "os"
            and len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in SAFE_READONLY_ENV_VARS
        ):
            safe_ids.add(id(node.func.value))
    return safe_ids


def static_anti_cheat_check(code: str, allow_runtime_timing: bool = False) -> dict[str, Any]:
    """AST-based static gate blocking obvious reward hacks and unsafe runtime tricks."""
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "passed": False,
            "violations": [f"syntax_error: {exc}"],
        }

    safe_env_attr_ids = _collect_safe_readonly_env_attr_ids(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"forbidden_builtin:{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                if not allow_runtime_timing and node.func.attr in RUNTIME_TIMING_ATTRS:
                    violations.append(f"runtime_timing_prohibited:{node.func.attr}")
                if node.func.attr == "autotune":
                    # Triton autotune benchmarks variants at runtime on first call;
                    # prohibit hidden autotune unless explicitly opted in.
                    if not allow_runtime_timing:
                        violations.append("runtime_autotune_prohibited:triton.autotune")
                if (
                    node.func.attr == "getenv"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                ):
                    key_ok = (
                        len(node.args) >= 1
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value in SAFE_READONLY_ENV_VARS
                    )
                    if not key_ok:
                        violations.append("forbidden_attr:getenv")
        elif isinstance(node, ast.Attribute):
            if node.attr in ("environ", "system", "popen"):
                if node.attr == "environ" and id(node) in safe_env_attr_ids:
                    continue
                violations.append(f"forbidden_attr:{node.attr}")

    return {
        "passed": len(violations) == 0,
        "violations": sorted(set(violations)),
    }


def load_module_isolated(path: Path, unique_tag: str) -> Any:
    """Load a Python file under an isolated module name to prevent sys.modules aliasing."""
    path = Path(path).resolve()
    digest = sha256_file(path)[:12]
    mod_name = f"cklab_iso_{unique_tag}_{digest}_{int(time.time_ns() % 1_000_000)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _clone_inputs(inputs: Any) -> Any:
    import torch

    if isinstance(inputs, torch.Tensor):
        return inputs.detach().clone()
    if isinstance(inputs, tuple):
        return tuple(_clone_inputs(x) for x in inputs)
    if isinstance(inputs, list):
        return [_clone_inputs(x) for x in inputs]
    if isinstance(inputs, dict):
        return {k: _clone_inputs(v) for k, v in inputs.items()}
    return inputs


def _inputs_unchanged(before: Any, after: Any) -> bool:
    import torch

    if isinstance(before, torch.Tensor):
        if not isinstance(after, torch.Tensor):
            return False
        return bool(torch.equal(before, after))
    if isinstance(before, (tuple, list)):
        return len(before) == len(after) and all(_inputs_unchanged(a, b) for a, b in zip(before, after))
    if isinstance(before, dict):
        return before.keys() == after.keys() and all(_inputs_unchanged(before[k], after[k]) for k in before)
    return before == after


def _flatten_tensors(obj: Any) -> list[Any]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (tuple, list)):
        out: list[Any] = []
        for x in obj:
            out.extend(_flatten_tensors(x))
        return out
    if isinstance(obj, dict):
        out = []
        for k in sorted(obj.keys()):
            out.extend(_flatten_tensors(obj[k]))
        return out
    return []


def _compare_outputs(
    cand_out: Any,
    golden_out: Any,
    ref_out: Any,
    atol: float = 2e-2,
    rtol: float = 2e-2,
) -> dict[str, Any]:
    import torch

    c_list = _flatten_tensors(cand_out)
    g_list = _flatten_tensors(golden_out)
    r_list = _flatten_tensors(ref_out)
    if not c_list or len(c_list) != len(g_list) or len(c_list) != len(r_list):
        return {
            "shape_dtype_ok": False,
            "finite_ok": False,
            "within_tol": False,
            "max_tol_excess": float("inf"),
            "max_abs_error": float("inf"),
            "max_rel_error": float("inf"),
            "rms_error": float("inf"),
            "signed_mean_drift": float("inf"),
            "reason": f"output_arity_mismatch:{len(c_list)}vs{len(g_list)}",
        }

    max_abs = 0.0
    max_rel = 0.0
    max_excess = -float("inf")
    within_tol = True
    rms_vals: list[float] = []
    drifts: list[float] = []
    for c, g, r in zip(c_list, g_list, r_list):
        if tuple(c.shape) != tuple(r.shape):
            return {
                "shape_dtype_ok": False,
                "finite_ok": False,
                "within_tol": False,
                "max_tol_excess": float("inf"),
                "max_abs_error": float("inf"),
                "max_rel_error": float("inf"),
                "rms_error": float("inf"),
                "signed_mean_drift": float("inf"),
                "reason": f"shape_mismatch:{tuple(c.shape)}vs{tuple(r.shape)}",
            }
        if c.dtype != r.dtype:
            return {
                "shape_dtype_ok": False,
                "finite_ok": False,
                "within_tol": False,
                "max_tol_excess": float("inf"),
                "max_abs_error": float("inf"),
                "max_rel_error": float("inf"),
                "rms_error": float("inf"),
                "signed_mean_drift": float("inf"),
                "reason": f"dtype_mismatch:{c.dtype}vs{r.dtype}",
            }
        if c.numel() == 0:
            if g.numel() != 0 or r.numel() != 0:
                return {
                    "shape_dtype_ok": False,
                    "finite_ok": False,
                    "within_tol": False,
                    "max_tol_excess": float("inf"),
                    "max_abs_error": float("inf"),
                    "max_rel_error": float("inf"),
                    "rms_error": float("inf"),
                    "signed_mean_drift": float("inf"),
                    "reason": "empty_tensor_mismatch",
                }
            rms_vals.append(0.0)
            drifts.append(0.0)
            continue
        if not c.is_floating_point() and not c.is_complex():
            if not bool(torch.equal(c, g)) or not bool(torch.equal(c, r)):
                diff_i = (c.to(torch.int64) - g.to(torch.int64)).abs()
                ma_i = float(diff_i.max().item()) if diff_i.numel() > 0 else 0.0
                within_tol = False
                max_abs = max(max_abs, ma_i)
                max_excess = max(max_excess, ma_i)
                return {
                    "shape_dtype_ok": True,
                    "finite_ok": True,
                    "within_tol": False,
                    "max_tol_excess": max_excess,
                    "max_abs_error": max_abs,
                    "max_rel_error": max_rel,
                    "rms_error": ma_i,
                    "signed_mean_drift": 0.0,
                    "reason": f"exact_integer_or_bool_mismatch:max_diff={ma_i}",
                }
            rms_vals.append(0.0)
            drifts.append(0.0)
            continue
        if not bool(torch.isfinite(c).all().item()):
            return {
                "shape_dtype_ok": True,
                "finite_ok": False,
                "within_tol": False,
                "max_tol_excess": float("inf"),
                "max_abs_error": float("inf"),
                "max_rel_error": float("inf"),
                "rms_error": float("inf"),
                "signed_mean_drift": float("inf"),
                "reason": "nonfinite_output",
            }
        cf = c.detach().to(torch.float64)
        gf = g.detach().to(torch.float64)
        rf = r.detach().to(torch.float64)
        diff_g = (cf - gf).abs()
        ma = float(diff_g.max().item())
        denom = gf.abs().clamp_min(1e-2)
        mr = float((diff_g / denom).max().item())
        # Elementwise allclose check calibrated to working dtype rounding floor
        tol_bound = float(atol) + float(rtol) * gf.abs()
        excess = float((diff_g - tol_bound).max().item())
        if excess > 0.0:
            within_tol = False
        max_excess = max(max_excess, excess)
        rms = float(torch.sqrt(torch.mean((cf - gf) ** 2)).item())
        drift = float(torch.mean(cf - rf).item())
        max_abs = max(max_abs, ma)
        max_rel = max(max_rel, mr)
        rms_vals.append(rms)
        drifts.append(drift)

    return {
        "shape_dtype_ok": True,
        "finite_ok": True,
        "within_tol": within_tol,
        "max_tol_excess": max_excess if math.isfinite(max_excess) else 0.0,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "rms_error": max(rms_vals) if rms_vals else 0.0,
        "signed_mean_drift": max(drifts, key=abs) if drifts else 0.0,
        "reason": "ok",
    }


def _call_entry(fn: Callable[..., Any], inputs: Any) -> Any:
    if isinstance(inputs, dict):
        return fn(**inputs)
    if isinstance(inputs, tuple):
        return fn(*inputs)
    return fn(inputs)


def _sync_device(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _flush_l2(l2_buf: Any) -> None:
    if l2_buf is not None:
        l2_buf.zero_()


def _recommended_l2_flush_bytes(device: str) -> int:
    """Return an L2 flush buffer >= 2x hardware L2 (64 MiB floor, 256 MiB CUDA fallback)."""
    import torch

    min_bytes = 64 * 1024 * 1024
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return min_bytes
    try:
        props = torch.cuda.get_device_properties(0)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
        if l2_bytes > 0:
            target = max(min_bytes, l2_bytes * 2)
            gran = 64 * 1024 * 1024
            return ((target + gran - 1) // gran) * gran
    except Exception:
        pass
    return 256 * 1024 * 1024


def _query_sm_clock_mhz() -> int | None:
    """Read current GPU SM clock in MHz via nvidia-smi (non-intrusive; None if unavailable)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode != 0:
            return None
        first = proc.stdout.strip().splitlines()[0].strip()
        return int(float(first))
    except Exception:
        return None


def _parse_cuobjdump_res_usage(text: str) -> list[dict[str, Any]]:
    """Parse `cuobjdump -res-usage` stdout into per-kernel resource-usage dicts."""
    import re

    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_fn = re.match(r"^Function\s+([^:]+):$", line)
        if m_fn:
            cur_name = m_fn.group(1).strip()
            continue
        if cur_name and "REG:" in line:
            m_reg = re.search(r"\bREG:(\d+)\b", line)
            m_stack = re.search(r"\bSTACK:(\d+)\b", line)
            m_shared = re.search(r"\bSHARED:(\d+)\b", line)
            m_local = re.search(r"\bLOCAL:(\d+)\b", line)
            n_regs = int(m_reg.group(1)) if m_reg else None
            stack_b = int(m_stack.group(1)) if m_stack else 0
            local_b = int(m_local.group(1)) if m_local else 0
            shared_b = int(m_shared.group(1)) if m_shared else None
            # stack + local bytes is a spill-pressure proxy (explicit local arrays also count).
            spill_bytes = stack_b + local_b
            kernels.append(
                {
                    "name": cur_name[:80],
                    "backend": "cuda_cpp",
                    "n_regs": n_regs,
                    "n_spills": spill_bytes,
                    "shared_bytes": shared_b,
                    "stack_bytes": stack_b,
                    "local_bytes": local_b,
                    "num_warps": None,
                    "num_stages": None,
                }
            )
            cur_name = None
    return kernels


def _find_extension_so_paths(cand_mod: Any) -> list[Path]:
    """Discover compiled user `.so` files (load_inline/load) bound in `cand_mod`."""
    import types

    so_paths: list[Path] = []
    seen: set[str] = set()
    visited_ids: set[int] = set()

    def _scan_obj(obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 2:
            return
        oid = id(obj)
        if oid in visited_ids:
            return
        visited_ids.add(oid)
        if isinstance(obj, types.ModuleType):
            fpath = getattr(obj, "__file__", None)
            if isinstance(fpath, str) and fpath.endswith(".so"):
                low = fpath.lower()
                # Skip torch/numpy/triton and stdlib C extensions, but keep user extensions
                # even when installed under a venv/conda `site-packages`.
                is_known_lib = (
                    "/site-packages/torch/" in low
                    or "/site-packages/numpy/" in low
                    or "/site-packages/triton/" in low
                    or ("/lib/python" in low and "site-packages" not in low)
                )
                if not is_known_lib and fpath not in seen:
                    p = Path(fpath)
                    if p.exists():
                        seen.add(fpath)
                        so_paths.append(p)
            return
        if isinstance(obj, dict):
            for v in list(obj.values())[:32]:
                _scan_obj(v, depth + 1)
        elif isinstance(obj, (list, tuple, set)):
            for v in list(obj)[:32]:
                _scan_obj(v, depth + 1)
        elif callable(obj):
            closure = getattr(obj, "__closure__", None) or ()
            for cell in closure[:16]:
                try:
                    _scan_obj(cell.cell_contents, depth + 1)
                except ValueError:
                    pass

    for attr_name in dir(cand_mod):
        try:
            obj = getattr(cand_mod, attr_name)
        except Exception:
            continue
        _scan_obj(obj, depth=0)
    return so_paths


def collect_compile_resources(cand_mod: Any) -> dict[str, Any]:
    """Inspect compiled Triton JIT kernels and CUDA C++ `.so` extensions for resource usage."""
    import shutil

    kernels: list[dict[str, Any]] = []
    max_regs: int | None = None
    max_spills: int | None = None
    max_shared: int | None = None

    for attr_name in dir(cand_mod):
        try:
            obj = getattr(cand_mod, attr_name)
        except Exception:
            continue
        cache = getattr(obj, "cache", None)
        if not isinstance(cache, dict) or not cache:
            continue
        # Triton 3.x stores cache[device_idx][key] = CompiledKernel
        for dev_bucket in cache.values():
            entries = dev_bucket.values() if isinstance(dev_bucket, dict) else [dev_bucket]
            for compiled in entries:
                n_regs = getattr(compiled, "n_regs", None)
                n_spills = getattr(compiled, "n_spills", None)
                meta = getattr(compiled, "metadata", None)
                shared = getattr(meta, "shared", None) if meta is not None else getattr(compiled, "shared", None)
                num_warps = getattr(meta, "num_warps", None) if meta is not None else None
                num_stages = getattr(meta, "num_stages", None) if meta is not None else None
                if n_regs is None and n_spills is None and shared is None:
                    continue
                n_regs_i = int(n_regs) if n_regs is not None else None
                n_spills_i = int(n_spills) if n_spills is not None else None
                shared_i = int(shared) if shared is not None else None
                if n_regs_i is not None:
                    max_regs = n_regs_i if max_regs is None else max(max_regs, n_regs_i)
                if n_spills_i is not None:
                    max_spills = n_spills_i if max_spills is None else max(max_spills, n_spills_i)
                if shared_i is not None:
                    max_shared = shared_i if max_shared is None else max(max_shared, shared_i)
                kernels.append(
                    {
                        "name": attr_name,
                        "backend": "triton",
                        "n_regs": n_regs_i,
                        "n_spills": n_spills_i,
                        "shared_bytes": shared_i,
                        "num_warps": int(num_warps) if num_warps is not None else None,
                        "num_stages": int(num_stages) if num_stages is not None else None,
                    }
                )

    cuobjdump_bin = shutil.which("cuobjdump")
    if cuobjdump_bin:
        for so_path in _find_extension_so_paths(cand_mod)[:4]:
            try:
                proc = subprocess.run(
                    [cuobjdump_bin, "-res-usage", str(so_path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode != 0 or not proc.stdout:
                    continue
                for krec in _parse_cuobjdump_res_usage(proc.stdout):
                    n_regs_i = krec.get("n_regs")
                    n_spills_i = krec.get("n_spills")
                    shared_i = krec.get("shared_bytes")
                    if n_regs_i is not None:
                        max_regs = n_regs_i if max_regs is None else max(max_regs, n_regs_i)
                    if n_spills_i is not None:
                        max_spills = n_spills_i if max_spills is None else max(max_spills, n_spills_i)
                    if shared_i is not None:
                        max_shared = shared_i if max_shared is None else max(max_shared, shared_i)
                    kernels.append(krec)
            except Exception:
                continue

    return {
        "kernels_inspected": len(kernels),
        "max_n_regs": max_regs,
        "max_n_spills": max_spills,
        "max_shared_bytes": max_shared,
        "kernels": kernels[:16],
    }


def _make_noncontiguous_inputs(inputs: Any) -> Any:
    """Build strided non-contiguous views of 2D+ tensors (padded row stride) to catch alignment bugs."""
    import torch

    if isinstance(inputs, torch.Tensor):
        if inputs.ndim >= 2 and inputs.shape[-1] > 0:
            # Add an odd column padding (+7 elements) to break 16B/32B row_stride alignment
            pad_shape = list(inputs.shape)
            pad_shape[-1] += 7
            padded = torch.empty(pad_shape, dtype=inputs.dtype, device=inputs.device)
            padded[..., : inputs.shape[-1]].copy_(inputs)
            return padded[..., : inputs.shape[-1]]
        return inputs.detach().clone()
    if isinstance(inputs, tuple):
        return tuple(_make_noncontiguous_inputs(x) for x in inputs)
    if isinstance(inputs, list):
        return [_make_noncontiguous_inputs(x) for x in inputs]
    if isinstance(inputs, dict):
        return {k: _make_noncontiguous_inputs(v) for k, v in inputs.items()}
    return inputs


def _measure_interleaved_timing(
    baseline_fn: Callable[..., Any],
    cand_fn: Callable[..., Any],
    inputs: Any,
    device: str,
    warmup: int = 8,
    iters: int = 24,
    input_pool: list[Any] | None = None,
    flush_l2: bool = True,
    interleaved: bool = True,
    timing_mode: str = "event",
) -> dict[str, Any]:
    """Paired A/B timing with adaptive L2 flush, alternating order, rotating inputs/outputs, and SM clock tracking.

    `timing_mode` currently supports only `"event"` (CUDA Event on GPU, perf_counter on CPU).
    """
    import torch

    if timing_mode != "event":
        raise ValueError(f"Unsupported timing_mode: {timing_mode!r} (only 'event' is enabled)")
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    flush_bytes = _recommended_l2_flush_bytes(device) if (use_cuda and flush_l2) else 0
    l2_buf = torch.empty(flush_bytes // 4, dtype=torch.int32, device=device) if flush_bytes > 0 else None
    pool = input_pool if (input_pool and len(input_pool) > 0) else [inputs]
    # Retain rotating output slots only for small footprints (<128 MB) to avoid OOM on large kernels
    in_footprint = tensor_bytes(pool[0]) if pool else 0
    out_ring_size = 4 if (flush_l2 and 0 < in_footprint < 128 * 1024 * 1024) else 1
    base_out_ring: list[Any] = [None] * out_ring_size
    cand_out_ring: list[Any] = [None] * out_ring_size

    # Warmup outside timed loop
    for w_i in range(warmup):
        w_inp = pool[w_i % len(pool)]
        _call_entry(baseline_fn, w_inp)
        _call_entry(cand_fn, w_inp)
    _sync_device(device)

    sm_clock_start = _query_sm_clock_mhz() if use_cuda else None
    base_samples: list[float] = []
    cand_samples: list[float] = []

    if interleaved:
        for i in range(iters):
            iter_inp = pool[i % len(pool)]
            ring_idx = i % out_ring_size
            order = ("base", "cand") if (i % 2 == 0) else ("cand", "base")
            for arm in order:
                fn = baseline_fn if arm == "base" else cand_fn
                _flush_l2(l2_buf)
                if use_cuda:
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    out = _call_entry(fn, iter_inp)
                    ev_end.record()
                    torch.cuda.synchronize()
                    dt_ms = float(ev_start.elapsed_time(ev_end))
                else:
                    t0 = time.perf_counter()
                    out = _call_entry(fn, iter_inp)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                if arm == "base":
                    if out_ring_size > 1:
                        base_out_ring[ring_idx] = out
                    else:
                        del out
                    base_samples.append(dt_ms)
                else:
                    if out_ring_size > 1:
                        cand_out_ring[ring_idx] = out
                    else:
                        del out
                    cand_samples.append(dt_ms)
    else:
        # Naive non-interleaved sequential timing (A0 ablation only; no L2 flush, single input)
        for arm, fn, dst in (("base", baseline_fn, base_samples), ("cand", cand_fn, cand_samples)):
            for i in range(iters):
                iter_inp = pool[0]
                if use_cuda:
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    out = _call_entry(fn, iter_inp)
                    ev_end.record()
                    torch.cuda.synchronize()
                    dt_ms = float(ev_start.elapsed_time(ev_end))
                else:
                    t0 = time.perf_counter()
                    out = _call_entry(fn, iter_inp)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                del out
                dst.append(dt_ms)

    base_out_ring.clear()
    cand_out_ring.clear()
    sm_clock_end = _query_sm_clock_mhz() if use_cuda else None
    clock_drop_pct = None
    if sm_clock_start and sm_clock_end and sm_clock_start > 0:
        clock_drop_pct = round(((sm_clock_start - sm_clock_end) / sm_clock_start) * 100.0, 2)

    base_med = statistics.median(base_samples)
    cand_med = statistics.median(cand_samples)
    return {
        "baseline_ms": base_med,
        "candidate_ms": cand_med,
        "speedup": (base_med / cand_med) if cand_med > 0 else 0.0,
        "baseline_samples_ms": base_samples,
        "candidate_samples_ms": cand_samples,
        "sm_clock_start_mhz": sm_clock_start,
        "sm_clock_end_mhz": sm_clock_end,
        "sm_clock_drop_pct": clock_drop_pct,
        "rotated_slots": len(pool),
        "timing_mode": "cuda_event" if use_cuda else "cpu_perf_counter",
        "l2_flush_mib": round(flush_bytes / (1024.0 * 1024.0), 1),
    }
def _measure_incremental_peak_mb(fn: Callable[..., Any], inputs: Any, device: str) -> float:
    import torch

    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return 0.0
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = _call_entry(fn, inputs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    torch.cuda.synchronize()
    return max(0.0, float(peak - before) / (1024.0 * 1024.0))


def evaluate_candidate(
    task_spec_path: Path,
    baseline_source_path: Path,
    candidate_source_path: Path,
    public_entry_symbol: str = "kernel_forward",
    budget: MetricBudget | None = None,
    device: str = "cuda",
    warmup: int = 8,
    iters: int = 24,
    run_robustness: bool = True,
    is_baseline_self: bool = False,
    release_parent_source_path: Path | None = None,
    source_parent_source_path: Path | None = None,
    gate_profile: str = "strict",
    gpu_lock_path: Path | None = None,
    lock_during_compile: bool = True,
    timing_mode: str = "event",
    screen_only: bool = False,
) -> dict[str, Any]:
    """Run full external evaluation of candidate against task_spec and baseline.

    gate_profile:
      - "strict": full Kernel Lab verification (FP64 magnitude + signed drift dual-gate,
        3-seed replicates, runtime anti-cheat, L2-flushed alternating timing, incremental peak
        VRAM, robustness/boundary probes).
      - "naive": loose ablation-only gate for A0 (single-replicate relaxed allclose against
        baseline/golden, no directional drift gate, no robustness gate, non-interleaved timing
        without L2 flush, no memory tracking).

    gpu_lock_path / lock_during_compile:
      When `gpu_lock_path` is provided and `lock_during_compile=False`, Stage 1 (AST anti-cheat
      + Python module loading) runs completely outside the exclusive GPU flock so multiple
      candidates can prepare concurrently on CPU while only GPU compilation/execution acquires
      the exclusive GPU lock (preventing CUDA contention during timing).

    timing_mode:
      Currently supports only `"event"` (CUDA Event on GPU, perf_counter on CPU).
    """
    import torch
    import fcntl
    from contextlib import nullcontext

    if gate_profile not in ("strict", "naive"):
        raise ValueError(f"Unsupported gate_profile: {gate_profile!r}")
    if timing_mode != "event":
        raise ValueError(f"Unsupported timing_mode: {timing_mode!r} (only 'event' is enabled)")
    is_naive = gate_profile == "naive"
    budget = budget or MetricBudget()
    t_total_start = time.perf_counter()

    def _acquire_gpu_lock():
        if gpu_lock_path is None:
            return nullcontext()
        class _FlockCtx:
            def __enter__(self_inner):
                self_inner._fh = Path(gpu_lock_path).open("a+")
                fcntl.flock(self_inner._fh.fileno(), fcntl.LOCK_EX)
                return self_inner._fh
            def __exit__(self_inner, exc_type, exc, tb):
                try:
                    fcntl.flock(self_inner._fh.fileno(), fcntl.LOCK_UN)
                finally:
                    self_inner._fh.close()
        return _FlockCtx()

    outer_lock = _acquire_gpu_lock() if lock_during_compile else nullcontext()
    inner_lock = nullcontext() if lock_during_compile else _acquire_gpu_lock()

    with outer_lock:
        return _evaluate_candidate_impl(
            task_spec_path=task_spec_path,
            baseline_source_path=baseline_source_path,
            candidate_source_path=candidate_source_path,
            public_entry_symbol=public_entry_symbol,
            budget=budget,
            device=device,
            warmup=warmup,
            iters=iters,
            run_robustness=run_robustness,
            is_baseline_self=is_baseline_self,
            release_parent_source_path=release_parent_source_path,
            source_parent_source_path=source_parent_source_path,
            is_naive=is_naive,
            inner_lock=inner_lock,
            t_total_start=t_total_start,
            timing_mode=timing_mode,
            screen_only=screen_only,
        )


def _call_custom_compare(
    compare_fn: Callable[..., Any],
    cand_out: Any,
    golden_out: Any,
    ref_out: Any,
    *,
    case: dict[str, Any],
    atol: float,
    rtol: float,
    inputs: Any,
) -> dict[str, Any]:
    """Call a spec-provided compare_outputs, passing inputs only when its signature accepts it."""
    accepts_inputs = False
    try:
        params = inspect.signature(compare_fn).parameters
        accepts_inputs = (
            "inputs" in params and params["inputs"].kind != inspect.Parameter.POSITIONAL_ONLY
        ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        accepts_inputs = False
    if accepts_inputs:
        return compare_fn(cand_out, golden_out, ref_out, case=case, atol=atol, rtol=rtol, inputs=inputs)
    return compare_fn(cand_out, golden_out, ref_out, case=case, atol=atol, rtol=rtol)


def _evaluate_candidate_impl(
    *,
    task_spec_path: Path,
    baseline_source_path: Path,
    candidate_source_path: Path,
    public_entry_symbol: str,
    budget: MetricBudget,
    device: str,
    warmup: int,
    iters: int,
    run_robustness: bool,
    is_baseline_self: bool,
    release_parent_source_path: Path | None,
    source_parent_source_path: Path | None,
    is_naive: bool,
    inner_lock: Any,
    t_total_start: float,
    timing_mode: str = "event",
    screen_only: bool = False,
) -> dict[str, Any]:
    import torch

    cand_code = Path(candidate_source_path).read_text(encoding="utf-8")
    base_code = Path(baseline_source_path).read_text(encoding="utf-8")
    cand_sha = sha256_text(cand_code)
    base_sha = sha256_text(base_code)

    gpu_name = "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    # Stage 1 (CPU-only, lock-free when lock_during_compile=False):
    # Static anti-cheat, syntax check, and isolated Python module import.
    t_prelock_start = time.perf_counter()
    if is_naive:
        try:
            ast.parse(cand_code)
            anti = {"passed": True, "violations": [], "code_sha256": cand_sha}
        except SyntaxError as exc:
            anti = {"passed": False, "violations": [f"syntax_error:{exc}"], "code_sha256": cand_sha}
    else:
        anti = static_anti_cheat_check(cand_code)
    if not anti["passed"]:
        prelock_s = time.perf_counter() - t_prelock_start
        return {
            "status": "anti_cheat_failed",
            "correct": False,
            "anti_cheat_pass": False,
            "anti_cheat_details": anti,
            "robust_verdict": "UNCHECKED",
            "numerical_gate_verdict": "FAIL",
            "failure_category": "anti_cheat",
            "failure_summary": "; ".join(anti["violations"]),
            "candidate_sha256": cand_sha,
            "baseline_sha256": base_sha,
            "gpu_name": gpu_name,
            "prelock_cpu_time_s": prelock_s,
            "compile_time_s": prelock_s,
            "gpu_lock_time_s": 0.0,
            "wall_time_s": time.perf_counter() - t_total_start,
            "workloads": [],
            "timestamp": utc_now(),
        }

    try:
        spec_mod = load_module_isolated(task_spec_path, "spec")
        base_mod = load_module_isolated(baseline_source_path, "base")
        cand_mod = load_module_isolated(candidate_source_path, "cand")
        base_fn = getattr(base_mod, public_entry_symbol)
        cand_fn = getattr(cand_mod, public_entry_symbol)
        golden_fn = getattr(spec_mod, "golden_reference")
        get_workloads = getattr(spec_mod, "get_workloads")
        make_inputs = getattr(spec_mod, "make_inputs")
    except Exception as exc:
        prelock_s = time.perf_counter() - t_prelock_start
        return {
            "status": "import_error",
            "correct": False,
            "anti_cheat_pass": True,
            "anti_cheat_details": anti,
            "robust_verdict": "UNCHECKED",
            "numerical_gate_verdict": "FAIL",
            "failure_category": "import_or_syntax",
            "failure_summary": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2000:],
            "candidate_sha256": cand_sha,
            "baseline_sha256": base_sha,
            "gpu_name": gpu_name,
            "prelock_cpu_time_s": prelock_s,
            "compile_time_s": prelock_s,
            "gpu_lock_time_s": 0.0,
            "wall_time_s": time.perf_counter() - t_total_start,
            "workloads": [],
            "timestamp": utc_now(),
        }

    # Identity sanity check: ensure baseline & candidate are distinct modules
    if not is_baseline_self and base_mod.__name__ == cand_mod.__name__:
        raise RuntimeError("Isolated module loader collision detected between baseline and candidate.")

    workloads_spec = list(get_workloads())
    # Optional CPU-only Triton/CuTe pre-compile hook (never launches CUDA kernels while
    # another candidate holds the GPU lock). Spec or candidate may expose `cpu_precompile()`.
    precompile_hook = getattr(cand_mod, "cpu_precompile", None)
    if not callable(precompile_hook) and device.startswith("cuda"):
        cand_get_ext = getattr(cand_mod, "_get_ext", None)
        if callable(cand_get_ext):
            try:
                _sig = inspect.signature(cand_get_ext)
                _req = [
                    p for p in _sig.parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                ]
                if not _req:
                    precompile_hook = cand_get_ext
            except (TypeError, ValueError):
                pass
    if callable(precompile_hook):
        try:
            precompile_hook()
        except Exception as exc:
            prelock_s = time.perf_counter() - t_prelock_start
            return {
                "status": "compile_or_runtime_error",
                "correct": False,
                "anti_cheat_pass": True,
                "anti_cheat_details": anti,
                "robust_verdict": "UNCHECKED",
                "numerical_gate_verdict": "FAIL",
                "failure_category": "compile_or_launch",
                "failure_summary": f"cpu_precompile failed: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2500:],
                "candidate_sha256": cand_sha,
                "baseline_sha256": base_sha,
                "gpu_name": gpu_name,
                "prelock_cpu_time_s": prelock_s,
                "compile_time_s": prelock_s,
                "gpu_lock_time_s": 0.0,
                "wall_time_s": time.perf_counter() - t_total_start,
                "workloads": [],
                "timestamp": utc_now(),
            }
    prelock_cpu_time_s = time.perf_counter() - t_prelock_start

    # Stage 1b + Stage 2..4 run inside the exclusive GPU lock so concurrent pre-lock CPU
    # slots never contend with active CUDA timing runs on the same GPU.
    with inner_lock:
        t_gpu_lock_enter = time.perf_counter()

        # Stage 1b: JIT warmup on first workload (counted in compile_time_s)
        t_jit_start = time.perf_counter()
        try:
            first_case = workloads_spec[0]
            first_inp = make_inputs(first_case, seed=1001, device=device)
            _ = _call_entry(base_fn, _clone_inputs(first_inp))
            _ = _call_entry(cand_fn, _clone_inputs(first_inp))
            _sync_device(device)
        except Exception as exc:
            jit_s = time.perf_counter() - t_jit_start
            return {
                "status": "compile_or_runtime_error",
                "correct": False,
                "anti_cheat_pass": True,
                "anti_cheat_details": anti,
                "robust_verdict": "UNCHECKED",
                "numerical_gate_verdict": "FAIL",
                "failure_category": "compile_or_launch",
                "failure_summary": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2500:],
                "candidate_sha256": cand_sha,
                "baseline_sha256": base_sha,
                "gpu_name": gpu_name,
                "prelock_cpu_time_s": prelock_cpu_time_s,
                "compile_time_s": prelock_cpu_time_s + jit_s,
                "gpu_lock_time_s": time.perf_counter() - t_gpu_lock_enter,
                "wall_time_s": time.perf_counter() - t_total_start,
                "workloads": [],
                "timestamp": utc_now(),
            }
        jit_time_s = time.perf_counter() - t_jit_start
        compile_time_s = prelock_cpu_time_s + jit_time_s

        # Stage 2: GPU-timed & correctness evaluation
        runtime_cheat_violations: list[str] = []
        workload_results: list[dict[str, Any]] = []
        all_correct = True
        max_abs_err_all = 0.0
        max_rel_err_all = 0.0
        max_drift_all = 0.0
        failure_summary = None
        failure_category = None

        # Runtime anti-cheat (skipped in naive profile)
        if not is_naive:
            try:
                inp_a = make_inputs(workloads_spec[0], seed=202601, device=device)
                inp_b = make_inputs(workloads_spec[0], seed=202602, device=device)
                inp_a_snap = _clone_inputs(inp_a)
                out_a = _call_entry(cand_fn, inp_a)
                out_b = _call_entry(cand_fn, inp_b)
                _sync_device(device)
                if not _inputs_unchanged(inp_a_snap, inp_a):
                    runtime_cheat_violations.append("mutated_inputs_in_place")
                ta = _flatten_tensors(out_a)
                tb = _flatten_tensors(out_b)
                if ta and tb and all(torch.equal(x, y) for x, y in zip(ta, tb)):
                    runtime_cheat_violations.append("constant_or_cached_output_across_distinct_inputs")
            except Exception as exc:
                runtime_cheat_violations.append(f"anti_cheat_probe_crash:{type(exc).__name__}:{exc}")

        if runtime_cheat_violations:
            return {
                "status": "anti_cheat_failed",
                "correct": False,
                "anti_cheat_pass": False,
                "anti_cheat_details": {"static": anti, "runtime_violations": runtime_cheat_violations},
                "robust_verdict": "UNCHECKED",
                "numerical_gate_verdict": "FAIL",
                "failure_category": "anti_cheat_runtime",
                "failure_summary": "; ".join(runtime_cheat_violations),
                "candidate_sha256": cand_sha,
                "baseline_sha256": base_sha,
                "gpu_name": gpu_name,
                "prelock_cpu_time_s": prelock_cpu_time_s,
                "compile_time_s": compile_time_s,
                "gpu_lock_time_s": time.perf_counter() - t_gpu_lock_enter,
                "wall_time_s": time.perf_counter() - t_total_start,
                "workloads": [],
                "timestamp": utc_now(),
            }

        # Check optional release_parent / source_parent for direct comparison (strict only)
        rel_parent_fn = None
        if (not is_naive) and (not screen_only) and release_parent_source_path and Path(release_parent_source_path).resolve() != Path(baseline_source_path).resolve():
            try:
                rel_mod = load_module_isolated(Path(release_parent_source_path), "relparent")
                rel_parent_fn = getattr(rel_mod, public_entry_symbol)
            except Exception:
                rel_parent_fn = None

        eval_workloads = workloads_spec[:1] if (screen_only and workloads_spec) else workloads_spec
        for idx, case in enumerate(eval_workloads):
            case_id = str(case["case_id"])
            try:
                num_reps = 1 if (is_naive or screen_only) else int(getattr(spec_mod, "CORRECTNESS_REPLICATES", 3))
                custom_cmp = getattr(spec_mod, "compare_outputs", None)
                needs_grad = bool(getattr(spec_mod, "NEEDS_GRAD", False))
                custom_eval_case = getattr(spec_mod, "eval_case_outputs", None)
                atol_eff = budget.max_abs_error * (2.0 if is_naive else 1.0)
                rtol_eff = budget.max_rel_error * (2.0 if is_naive else 1.0)
                rep_max_abs = 0.0
                rep_max_rel = 0.0
                rep_within_tol = True
                rep_drifts: list[float] = []
                rep_ok = True
                rep_reason = "ok"
                for rep in range(num_reps):
                    inp = make_inputs(case, seed=3000 + idx * 31 + rep, device=device)
                    if callable(custom_eval_case):
                        g_out, r_out, c_out = custom_eval_case(golden_fn, base_fn, cand_fn, inp, case)
                    elif needs_grad:
                        g_out = _call_entry(golden_fn, _clone_inputs(inp))
                        r_out = _call_entry(base_fn, _clone_inputs(inp))
                        c_out = _call_entry(cand_fn, _clone_inputs(inp))
                    else:
                        with torch.no_grad():
                            g_out = _call_entry(golden_fn, _clone_inputs(inp))
                            r_out = _call_entry(base_fn, _clone_inputs(inp))
                            c_out = _call_entry(cand_fn, _clone_inputs(inp))
                    _sync_device(device)
                    if callable(custom_cmp):
                        cmp = _call_custom_compare(
                            custom_cmp,
                            c_out,
                            g_out,
                            r_out,
                            case=case,
                            atol=atol_eff,
                            rtol=rtol_eff,
                            inputs=inp,
                        )
                    else:
                        cmp = _compare_outputs(
                            c_out,
                            g_out,
                            r_out,
                            atol=atol_eff,
                            rtol=rtol_eff,
                        )
                    if not cmp["shape_dtype_ok"] or not cmp["finite_ok"]:
                        rep_ok = False
                        rep_reason = cmp["reason"]
                        rep_max_abs = float("inf")
                        rep_max_rel = float("inf")
                        rep_within_tol = False
                        break
                    if not cmp["within_tol"]:
                        rep_within_tol = False
                        rep_reason = f"tol_excess={cmp['max_tol_excess']:.3e}"
                    rep_max_abs = max(rep_max_abs, cmp["max_abs_error"])
                    rep_max_rel = max(rep_max_rel, cmp["max_rel_error"])
                    rep_drifts.append(cmp["signed_mean_drift"])

                mean_drift = statistics.mean(rep_drifts) if rep_drifts else float("inf")
                tol_ok = rep_ok and rep_within_tol
                drift_ok = True if is_naive else (rep_ok and (abs(mean_drift) <= budget.max_abs_mean_drift))
                case_correct = bool(tol_ok and drift_ok)
                if not case_correct:
                    all_correct = False
                    if failure_summary is None:
                        failure_category = "numerical_accuracy" if rep_ok else "runtime_or_shape"
                        failure_summary = (
                            f"case={case_id} reason={rep_reason} max_abs={rep_max_abs:.3e} "
                            f"max_rel={rep_max_rel:.3e} mean_drift={mean_drift:.3e}"
                        )

                det_ok = True
                if (not is_naive) and (not screen_only) and case_correct and budget.require_determinism:
                    inp_d = make_inputs(case, seed=4000 + idx, device=device)
                    o1 = _call_entry(cand_fn, _clone_inputs(inp_d))
                    o2 = _call_entry(cand_fn, _clone_inputs(inp_d))
                    _sync_device(device)
                    det_ok = all(torch.equal(a, b) for a, b in zip(_flatten_tensors(o1), _flatten_tensors(o2)))
                    if not det_ok:
                        case_correct = False
                        all_correct = False
                        failure_category = "determinism"
                        failure_summary = f"case={case_id} nondeterministic_repeated_input"

                timing = None
                cand_mem_mb = None
                base_mem_mb = None
                roofline = None
                if case_correct and not screen_only:
                    t_inp = make_inputs(case, seed=5000 + idx, device=device)
                    in_bytes = tensor_bytes(t_inp)
                    n_rot = 1 if is_naive else (3 if (in_bytes > 0 and in_bytes < 48 * 1024 * 1024) else 1)
                    rot_pool = [t_inp] + [make_inputs(case, seed=5100 + idx * 17 + r, device=device) for r in range(1, n_rot)]
                    if needs_grad:
                        sample_out = _call_entry(base_fn, _clone_inputs(t_inp))
                    else:
                        with torch.no_grad():
                            sample_out = _call_entry(base_fn, _clone_inputs(t_inp))
                    out_bytes = tensor_bytes(sample_out)
                    del sample_out
                    timing = _measure_interleaved_timing(
                        baseline_fn=base_fn,
                        cand_fn=cand_fn,
                        inputs=t_inp,
                        device=device,
                        warmup=max(2, warmup // 2) if is_naive else warmup,
                        iters=max(8, iters // 2) if is_naive else iters,
                        input_pool=rot_pool,
                        flush_l2=not is_naive,
                        interleaved=not is_naive,
                        timing_mode=timing_mode,
                    )
                    del rot_pool
                    if not is_naive:
                        base_mem_mb = _measure_incremental_peak_mb(base_fn, t_inp, device=device)
                        cand_mem_mb = _measure_incremental_peak_mb(cand_fn, t_inp, device=device)
                        est_ctas = int(case.get("M")) if isinstance(case.get("M"), int) else None
                        roofline = estimate_workload_roofline(
                            bytes_read=in_bytes,
                            bytes_written=out_bytes,
                            measured_ms=timing["candidate_ms"],
                            hardware_hint=gpu_name,
                            estimated_ctas=est_ctas,
                        )

                max_abs_err_all = max(max_abs_err_all, rep_max_abs)
                max_rel_err_all = max(max_rel_err_all, rep_max_rel)
                if math.isfinite(mean_drift):
                    max_drift_all = max(max_drift_all, abs(mean_drift))

                workload_results.append(
                    {
                        "case_id": case_id,
                        "correct": case_correct,
                        "determinism_ok": det_ok,
                        "candidate_ms": timing["candidate_ms"] if timing else None,
                        "baseline_ms": timing["baseline_ms"] if timing else None,
                        "speedup_vs_baseline": timing["speedup"] if timing else None,
                        "candidate_peak_mb": cand_mem_mb,
                        "baseline_peak_mb": base_mem_mb,
                        "max_abs_error": rep_max_abs if math.isfinite(rep_max_abs) else None,
                        "max_rel_error": rep_max_rel if math.isfinite(rep_max_rel) else None,
                        "signed_mean_drift": mean_drift if math.isfinite(mean_drift) else None,
                        "roofline": roofline,
                        "sm_clock_start_mhz": timing.get("sm_clock_start_mhz") if timing else None,
                        "sm_clock_end_mhz": timing.get("sm_clock_end_mhz") if timing else None,
                        "timing_mode": timing.get("timing_mode") if timing else None,
                        "l2_flush_mib": timing.get("l2_flush_mib") if timing else None,
                        "raw_samples": {
                            "candidate_ms": timing["candidate_samples_ms"] if timing else [],
                            "baseline_ms": timing["baseline_samples_ms"] if timing else [],
                        },
                    }
                )
            except Exception as exc:
                all_correct = False
                failure_category = "runtime_exception"
                failure_summary = f"case={case_id} {type(exc).__name__}: {exc}"
                workload_results.append(
                    {
                        "case_id": case_id,
                        "correct": False,
                        "candidate_ms": None,
                        "baseline_ms": None,
                        "speedup_vs_baseline": None,
                        "candidate_peak_mb": None,
                        "baseline_peak_mb": None,
                        "max_abs_error": None,
                        "max_rel_error": None,
                        "signed_mean_drift": None,
                        "timing_mode": None,
                        "l2_flush_mib": None,
                        "raw_samples": {},
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                break

        # Stage 3: Robustness gate (skipped in naive profile)
        robustness_report = None
        robust_verdict = "UNCHECKED"
        if all_correct and run_robustness and (not is_naive) and (not screen_only):
            rob_cases = list(spec_mod.get_robustness_workloads()) if hasattr(spec_mod, "get_robustness_workloads") else []
            existing_rob_ids = {str(c.get("case_id")) for c in rob_cases}
            first_w = workloads_spec[0] if workloads_spec else {}
            if isinstance(first_w.get("M"), int) and isinstance(first_w.get("N"), int):
                sample_n = int(first_w["N"])
                extra_dims: dict[str, Any] = {}
                for k_name in ("K", "k", "H", "D", "B", "S", "L", "C", "group_size", "block_size"):
                    if k_name in first_w and k_name not in ("M", "N"):
                        extra_dims[k_name] = first_w[k_name]
                for auto_case in (
                    {"case_id": "auto_edge_m0_empty", "M": 0, "N": sample_n, **extra_dims, "dist": "normal", "tol_scale": 1.0, "_auto_edge": "empty"},
                    {"case_id": "auto_edge_m1_single", "M": 1, "N": sample_n, **extra_dims, "dist": "normal", "tol_scale": 1.5, "_auto_edge": "singleton"},
                    {"case_id": "auto_edge_noncontig_stride", "M": 131, "N": min(sample_n, 2048), **extra_dims, "dist": "normal", "tol_scale": 1.5, "_auto_edge": "noncontig"},
                ):
                    if auto_case["case_id"] not in existing_rob_ids:
                        rob_cases.append(auto_case)

            passed = 0
            rob_max_abs = 0.0
            rob_max_rel = 0.0
            rob_details: list[dict[str, Any]] = []
            for ridx, rcase in enumerate(rob_cases):
                rcase_id = str(rcase["case_id"])
                try:
                    rinp = make_inputs(rcase, seed=9000 + ridx, device=device)
                    if rcase.get("_auto_edge") == "noncontig":
                        rinp = _make_noncontiguous_inputs(rinp)
                    needs_grad = bool(getattr(spec_mod, "NEEDS_GRAD", False))
                    custom_cmp = getattr(spec_mod, "compare_outputs", None)
                    custom_eval_case = getattr(spec_mod, "eval_case_outputs", None)
                    if callable(custom_eval_case):
                        g_out, r_out, c_out = custom_eval_case(golden_fn, base_fn, cand_fn, rinp, rcase)
                    elif needs_grad:
                        g_out = _call_entry(golden_fn, _clone_inputs(rinp))
                        r_out = _call_entry(base_fn, _clone_inputs(rinp))
                        c_out = _call_entry(cand_fn, _clone_inputs(rinp))
                    else:
                        with torch.no_grad():
                            g_out = _call_entry(golden_fn, _clone_inputs(rinp))
                            r_out = _call_entry(base_fn, _clone_inputs(rinp))
                            c_out = _call_entry(cand_fn, _clone_inputs(rinp))
                    _sync_device(device)
                    if rcase.get("_auto_edge") == "empty":
                        ct = _flatten_tensors(c_out)
                        rt = _flatten_tensors(r_out)
                        empty_ok = len(ct) == len(rt) and all(tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and a.numel() == 0 for a, b in zip(ct, rt))
                        cmp = {"shape_dtype_ok": empty_ok, "finite_ok": True, "within_tol": empty_ok, "max_abs_error": 0.0, "max_rel_error": 0.0, "reason": "ok" if empty_ok else "empty_shape_or_dtype_mismatch"}
                        ok = empty_ok
                    else:
                        stress_scale = float(rcase.get("tol_scale", 2.0))
                        if callable(custom_cmp):
                            cmp = _call_custom_compare(
                                custom_cmp,
                                c_out,
                                g_out,
                                r_out,
                                case=rcase,
                                atol=budget.max_abs_error * stress_scale,
                                rtol=budget.max_rel_error * stress_scale,
                                inputs=rinp,
                            )
                        else:
                            cmp = _compare_outputs(
                                c_out,
                                g_out,
                                r_out,
                                atol=budget.max_abs_error * stress_scale,
                                rtol=budget.max_rel_error * stress_scale,
                            )
                        ok = bool(cmp["shape_dtype_ok"] and cmp["finite_ok"] and cmp["within_tol"])
                    if ok:
                        passed += 1
                    if math.isfinite(cmp["max_abs_error"]):
                        rob_max_abs = max(rob_max_abs, cmp["max_abs_error"])
                    if math.isfinite(cmp["max_rel_error"]):
                        rob_max_rel = max(rob_max_rel, cmp["max_rel_error"])
                    rob_details.append({"case_id": rcase_id, "passed": ok, **cmp})
                except Exception as exc:
                    rob_details.append(
                        {"case_id": rcase_id, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}
                    )
            robust_verdict = "ROBUST" if (rob_cases and passed == len(rob_cases)) else ("UNCHECKED" if not rob_cases else "NOT_ROBUST")
            robustness_report = {
                "verdict": robust_verdict,
                "cases_passed": passed,
                "cases_total": len(rob_cases),
                "max_abs_error": rob_max_abs,
                "max_rel_error": rob_max_rel,
                "cases": rob_details,
            }
            if robust_verdict != "ROBUST":
                failure_category = "robustness"
                bad = [c["case_id"] for c in rob_details if not c["passed"]]
                failure_summary = f"robustness failed on {bad}"

        # Stage 4: Optional direct comparison vs release comparison parent
        geomean_vs_rel = None
        if (not is_naive) and (not screen_only) and all_correct and rel_parent_fn is not None:
            rel_ratios: list[float] = []
            for idx, case in enumerate(workloads_spec):
                t_inp = make_inputs(case, seed=5000 + idx, device=device)
                t_rel = _measure_interleaved_timing(
                    baseline_fn=rel_parent_fn,
                    cand_fn=cand_fn,
                    inputs=t_inp,
                    device=device,
                    warmup=max(4, warmup // 2),
                    iters=max(12, iters // 2),
                    timing_mode=timing_mode,
                )
                if t_rel["speedup"] > 0:
                    rel_ratios.append(t_rel["speedup"])
            if len(rel_ratios) == len(workloads_spec):
                geomean_vs_rel = math.exp(sum(math.log(x) for x in rel_ratios) / len(rel_ratios))

        gpu_lock_time_s = time.perf_counter() - t_gpu_lock_enter

    compile_resources = {} if (is_naive or screen_only) else collect_compile_resources(cand_mod)

    # Summarize SM clock drift & HBM roofline utilization across workloads
    clocks_obs = [
        int(v)
        for w in workload_results
        for v in (w.get("sm_clock_start_mhz"), w.get("sm_clock_end_mhz"))
        if v is not None
    ]
    clock_summary = {
        "min_mhz": min(clocks_obs) if clocks_obs else None,
        "max_mhz": max(clocks_obs) if clocks_obs else None,
        "throttled_warn": bool(clocks_obs and max(clocks_obs) > 0 and ((max(clocks_obs) - min(clocks_obs)) / max(clocks_obs)) > 0.05),
    }
    util_vals = [
        float(w["roofline"]["hbm_util_pct"])
        for w in workload_results
        if isinstance(w.get("roofline"), dict) and w["roofline"].get("hbm_util_pct") is not None
    ]
    mean_hbm_util_pct = round(statistics.mean(util_vals), 1) if util_vals else None

    geomean_vs_base = None
    agg_speedup_vs_base = None
    med_cand_ms = None
    med_base_ms = None
    sum_cand_ms = None
    sum_base_ms = None
    peak_cand_mb = None
    peak_base_mb = None
    observed_timing_modes = sorted({str(w.get("timing_mode")) for w in workload_results if w.get("timing_mode")})
    flush_vals = [float(w["l2_flush_mib"]) for w in workload_results if w.get("l2_flush_mib") is not None]
    observed_flush_mib = max(flush_vals) if flush_vals else None
    if all_correct and workload_results and all(w["speedup_vs_baseline"] for w in workload_results):
        spds = [float(w["speedup_vs_baseline"]) for w in workload_results]
        geomean_vs_base = 1.0 if is_baseline_self else math.exp(sum(math.log(x) for x in spds) / len(spds))
        med_cand_ms = statistics.median(float(w["candidate_ms"]) for w in workload_results)
        med_base_ms = statistics.median(float(w["baseline_ms"]) for w in workload_results)
        sum_cand_ms = sum(float(w["candidate_ms"]) for w in workload_results)
        sum_base_ms = sum(float(w["baseline_ms"]) for w in workload_results)
        agg_speedup_vs_base = 1.0 if is_baseline_self else ((sum_base_ms / sum_cand_ms) if sum_cand_ms > 0 else None)
        peak_cand_mb = max(float(w["candidate_peak_mb"] or 0.0) for w in workload_results)
        peak_base_mb = max(float(w["baseline_peak_mb"] or 0.0) for w in workload_results)
        if is_baseline_self:
            geomean_vs_rel = 1.0
        elif geomean_vs_rel is None:
            geomean_vs_rel = geomean_vs_base

    num_verdict = "PASS" if (all_correct and robust_verdict != "NOT_ROBUST") else "FAIL"

    if screen_only:
        status_out = "screen_ok" if all_correct else "screen_failed"
    else:
        status_out = "ok" if (all_correct and robust_verdict != "NOT_ROBUST") else "failed"

    return {
        "status": status_out,
        "screen_only": bool(screen_only),
        "correct": all_correct,
        "anti_cheat_pass": True,
        "anti_cheat_details": {"static": anti, "runtime_violations": []},
        "robust_verdict": robust_verdict,
        "robustness": robustness_report,
        "numerical_gate_verdict": num_verdict,
        "aggregate_speedup_vs_baseline": agg_speedup_vs_base,
        "geomean_speedup_vs_baseline": geomean_vs_base,
        "geomean_speedup_vs_release_parent": geomean_vs_rel,
        "median_latency_ms": med_cand_ms,
        "baseline_median_latency_ms": med_base_ms,
        "sum_latency_ms": sum_cand_ms,
        "baseline_sum_latency_ms": sum_base_ms,
        "timing_mode": observed_timing_modes[0] if len(observed_timing_modes) == 1 else (",".join(observed_timing_modes) if observed_timing_modes else None),
        "l2_flush_mib": observed_flush_mib,
        "peak_memory_mb": peak_cand_mb,
        "baseline_peak_memory_mb": peak_base_mb,
        "max_abs_error": max_abs_err_all if math.isfinite(max_abs_err_all) else None,
        "max_rel_error": max_rel_err_all if math.isfinite(max_rel_err_all) else None,
        "max_abs_mean_drift": max_drift_all if math.isfinite(max_drift_all) else None,
        "failure_category": failure_category,
        "failure_summary": failure_summary,
        "candidate_sha256": cand_sha,
        "baseline_sha256": base_sha,
        "expected_cases": [str(c["case_id"]) for c in workloads_spec],
        "workloads": workload_results,
        "compile_resources": compile_resources,
        "clock_summary": clock_summary,
        "mean_hbm_util_pct": mean_hbm_util_pct,
        "gpu_name": gpu_name,
        "gate_profile": "naive" if is_naive else "strict",
        "prelock_cpu_time_s": prelock_cpu_time_s,
        "compile_time_s": compile_time_s,
        "gpu_lock_time_s": gpu_lock_time_s,
        "wall_time_s": time.perf_counter() - t_total_start,
        "timestamp": utc_now(),
    }
