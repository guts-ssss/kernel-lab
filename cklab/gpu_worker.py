"""Persistent GPU evaluation worker communicating over a shared FSx queue.

Implements CompoundingKernel's lock-decoupled evaluation lesson (§5.1):
  - One long-lived GPU job avoids per-trial pod scheduling / container startup overhead.
  - Static anti-cheat and isolated-subprocess verification run cleanly per request.
  - Exclusive per-GPU flock wraps only the actual GPU execution phase.
  - Atomic claim/write prevents duplicate execution or half-written results.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .models import MetricBudget, dump_json, load_json, utc_now
from .release_checker import verify_fresh_public_entry_local
from .verifier import evaluate_candidate

_STOP = False


def _handle_signal(signum: int, frame: Any) -> None:
    global _STOP
    _STOP = True


def run_single_eval_request(
    req_path: Path,
    out_path: Path,
    gpu_lock_path: Path,
    device: str = "cuda",
    lock_during_compile: bool = False,
) -> int:
    """Execute one request JSON in this process (typically invoked in an isolated subprocess).

    When `lock_during_compile=False`, Stage 1 (AST anti-cheat, isolated Python imports, and
    optional CPU-only `cpu_precompile()`) runs outside `gpu_lock_path`, while Stage 1b..4
    (CUDA JIT warmup, correctness, timing, memory, robustness) strictly acquire `gpu_lock_path`.
    When `lock_during_compile=True`, `gpu_lock_path` wraps the entire evaluation from Stage 1
    through Stage 4 (used by ablation B1 to measure in-lock serialization overhead).
    """
    # Avoid compiling 6 legacy CUDA architectures (sm_75..sm_120) on every load_inline call
    # (base container images often pre-set a broad TORCH_CUDA_ARCH_LIST): target only the
    # active GPU arch so nvcc is ~5-6x faster and sm_80+/sm_100+ intrinsics compile cleanly.
    if device.startswith("cuda") and not os.environ.get("CKLAB_KEEP_TORCH_CUDA_ARCH_LIST"):
        try:
            import torch

            if torch.cuda.is_available():
                maj, minor = torch.cuda.get_device_capability(0)
                arch_str = f"{maj}.{minor}" if (maj, minor) != (10, 3) else "10.0"
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
        except Exception:
            pass
    req = load_json(req_path)
    if str(req.get("request_type") or "evaluate") == "probe_entry":
        probe_res = verify_fresh_public_entry_local(
            entry_pointer_path=Path(req["entry_pointer_path"]),
            expected_source_path=Path(req["expected_source_path"]),
            expected_sha256=str(req["expected_sha256"]),
            public_entry_symbol=str(req.get("public_entry_symbol", "kernel_forward")),
            timeout_s=float(req.get("probe_timeout_s", 180.0)),
        )
        probe_res["probe_mode"] = f"remote_worker:{probe_res.get('probe_mode', 'local_direct')}"
        probe_res["request_id"] = req.get("request_id")
        probe_res["worker_host"] = socket.gethostname()
        dump_json(out_path, probe_res)
        return 0
    budget = MetricBudget.from_dict(req.get("budget") or {})
    effective_lock_during_compile = bool(req.get("lock_during_compile", lock_during_compile))
    result = evaluate_candidate(
        task_spec_path=Path(req["task_spec_path"]),
        baseline_source_path=Path(req["baseline_source_path"]),
        candidate_source_path=Path(req["candidate_source_path"]),
        public_entry_symbol=str(req.get("public_entry_symbol", "kernel_forward")),
        budget=budget,
        device=device,
        warmup=int(req.get("warmup", 8)),
        iters=int(req.get("iters", 24)),
        run_robustness=bool(req.get("run_robustness", True)),
        is_baseline_self=bool(req.get("is_baseline_self", False)),
        release_parent_source_path=(
            Path(req["release_parent_source_path"]) if req.get("release_parent_source_path") else None
        ),
        gate_profile=str(req.get("gate_profile", "strict")),
        gpu_lock_path=gpu_lock_path,
        lock_during_compile=effective_lock_during_compile,
        timing_mode=str(req.get("timing_mode", "event")),
        screen_only=bool(req.get("screen_only", False)),
    )
    result["request_id"] = req.get("request_id")
    result["worker_host"] = socket.gethostname()
    result["lock_during_compile"] = effective_lock_during_compile
    dump_json(out_path, result)
    return 0


def _detect_gpu_info() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda_available": True,
                "device_count": torch.cuda.device_count(),
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_gib": round(props.total_memory / (1024**3), 2),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            }
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}
    return {"cuda_available": False}


def run_worker_daemon(
    queue_dir: Path,
    device: str = "cuda",
    poll_interval_s: float = 0.5,
    idle_timeout_s: float = 1800.0,
    per_request_timeout_s: float = 240.0,
    prelock_workers: int = 1,
    lock_during_compile: bool = False,
    gpu_lock_path: Path | None = None,
) -> int:
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    queue_dir = Path(queue_dir).resolve()
    pending_dir = queue_dir / "pending"
    running_dir = queue_dir / "running"
    done_dir = queue_dir / "done"
    os.umask(0o002)
    for d in (pending_dir, running_dir, done_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Crash/preemption recovery: requeue orphaned requests left in running/ from a prior pod
    for orphan in sorted(running_dir.glob("*.json")):
        if not (done_dir / f"{orphan.stem}.result.json").exists():
            try:
                os.replace(orphan, pending_dir / orphan.name)
                print(f"[cklab-worker] requeued orphaned request {orphan.stem}", flush=True)
            except OSError:
                pass

    prelock_workers = max(1, int(prelock_workers))
    gpu_lock_path = Path(gpu_lock_path) if gpu_lock_path is not None else Path("/tmp/cklab_gpu0.lock")
    stop_flag = queue_dir / "STOP"
    hb_path = queue_dir / "worker_heartbeat.json"
    gpu_info = _detect_gpu_info()
    started_at = time.time()
    last_active = started_at
    processed = 0
    active_reqs: set[str] = set()
    state_lock = threading.Lock()

    def write_hb(state: str) -> None:
        with state_lock:
            cur_list = sorted(active_reqs)
            dump_json(
                hb_path,
                {
                    "state": state,
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "device": device,
                    "gpu_info": gpu_info,
                    "prelock_workers": prelock_workers,
                    "lock_during_compile": lock_during_compile,
                    "processed_requests": processed,
                    "current_request": cur_list[0] if cur_list else None,
                    "active_requests": cur_list,
                    "started_at": started_at,
                    "updated_at": utc_now(),
                    "epoch": time.time(),
                },
            )

    def _exec_claimed(req_id: str, claimed: Path) -> None:
        nonlocal processed, last_active
        out_path = done_dir / f"{req_id}.result.json"
        with state_lock:
            active_reqs.add(req_id)
            last_active = time.time()
        write_hb("busy")
        print(f"[cklab-worker] evaluating {req_id} (active={len(active_reqs)}/{prelock_workers})", flush=True)

        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            "-m",
            "cklab.gpu_worker",
            "exec-one",
            "--request",
            str(claimed),
            "--output",
            str(out_path),
            "--gpu-lock",
            str(gpu_lock_path),
            "--device",
            device,
        ]
        if lock_during_compile:
            cmd.append("--lock-during-compile")
        sub_env = os.environ.copy()
        pkg_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = sub_env.get("PYTHONPATH", "")
        if pkg_root not in existing_pp.split(os.pathsep):
            sub_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=per_request_timeout_s,
                env=sub_env,
            )
            if proc.returncode != 0 or not out_path.exists():
                dump_json(
                    out_path,
                    {
                        "request_id": req_id,
                        "status": "worker_subprocess_error",
                        "correct": False,
                        "anti_cheat_pass": False,
                        "robust_verdict": "UNCHECKED",
                        "numerical_gate_verdict": "FAIL",
                        "failure_category": "worker_crash",
                        "failure_summary": (proc.stderr or proc.stdout or f"exit={proc.returncode}")[-2000:],
                        "wall_time_s": time.perf_counter() - t0,
                        "timestamp": utc_now(),
                    },
                )
        except subprocess.TimeoutExpired:
            dump_json(
                out_path,
                {
                    "request_id": req_id,
                    "status": "timeout",
                    "correct": False,
                    "anti_cheat_pass": False,
                    "robust_verdict": "UNCHECKED",
                    "numerical_gate_verdict": "FAIL",
                    "failure_category": "timeout",
                    "failure_summary": f"Evaluation exceeded {per_request_timeout_s}s timeout",
                    "wall_time_s": time.perf_counter() - t0,
                    "timestamp": utc_now(),
                },
            )
        except Exception as exc:
            dump_json(
                out_path,
                {
                    "request_id": req_id,
                    "status": "worker_exception",
                    "correct": False,
                    "anti_cheat_pass": False,
                    "robust_verdict": "UNCHECKED",
                    "numerical_gate_verdict": "FAIL",
                    "failure_category": "worker_exception",
                    "failure_summary": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                    "wall_time_s": time.perf_counter() - t0,
                    "timestamp": utc_now(),
                },
            )
        finally:
            try:
                claimed.unlink(missing_ok=True)
            except OSError:
                pass
            with state_lock:
                active_reqs.discard(req_id)
                processed += 1
                last_active = time.time()
                still_busy = bool(active_reqs)
            write_hb("busy" if still_busy else "ready")
            print(f"[cklab-worker] finished {req_id} in {time.perf_counter() - t0:.2f}s", flush=True)

    write_hb("ready")
    print(
        f"[cklab-worker] ready on {socket.gethostname()} queue={queue_dir} "
        f"prelock_workers={prelock_workers} lock_during_compile={lock_during_compile} gpu={gpu_info}",
        flush=True,
    )

    in_flight: set[concurrent.futures.Future[None]] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=prelock_workers) as pool:
        while not _STOP:
            done_futs = {f for f in in_flight if f.done()}
            for f in done_futs:
                in_flight.discard(f)
                try:
                    f.result()
                except Exception as exc:
                    print(f"[cklab-worker] worker thread error: {exc}", flush=True)

            if stop_flag.exists():
                print("[cklab-worker] STOP file detected; draining in-flight tasks...", flush=True)
                concurrent.futures.wait(in_flight)
                write_hb("stopped")
                return 0

            free_slots = prelock_workers - len(in_flight)
            claimed_any = False
            if free_slots > 0:
                pending_files = sorted(pending_dir.glob("*.json"))
                for req_file in pending_files[:free_slots]:
                    req_id = req_file.stem
                    claimed = running_dir / req_file.name
                    try:
                        os.replace(req_file, claimed)
                    except FileNotFoundError:
                        continue
                    claimed_any = True
                    in_flight.add(pool.submit(_exec_claimed, req_id, claimed))

            if not claimed_any:
                if not in_flight:
                    if time.time() - last_active > idle_timeout_s:
                        print("[cklab-worker] idle timeout reached; exiting cleanly.", flush=True)
                        write_hb("idle_exit")
                        return 0
                    write_hb("idle")
                time.sleep(poll_interval_s)

        concurrent.futures.wait(in_flight)

    write_hb("stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cklab GPU evaluation worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run persistent FSx-queue GPU worker daemon")
    p_serve.add_argument("--queue-dir", required=True, type=Path)
    p_serve.add_argument("--device", default="cuda")
    p_serve.add_argument("--poll-interval", type=float, default=0.5)
    p_serve.add_argument("--idle-timeout", type=float, default=1800.0)
    p_serve.add_argument("--request-timeout", type=float, default=240.0)
    p_serve.add_argument(
        "--prelock-workers",
        type=int,
        default=1,
        help="Number of concurrent isolated subprocesses overlapping Stage 1 CPU prep outside GPU flock",
    )
    p_serve.add_argument(
        "--lock-during-compile",
        action="store_true",
        help="Hold exclusive GPU flock across Stage 1 CPU prep as well (for B1 lock-coupled ablation)",
    )
    p_serve.add_argument("--gpu-lock", default=Path("/tmp/cklab_gpu0.lock"), type=Path)

    p_one = sub.add_parser("exec-one", help="Run one evaluation request in this process")
    p_one.add_argument("--request", required=True, type=Path)
    p_one.add_argument("--output", required=True, type=Path)
    p_one.add_argument("--gpu-lock", default=Path("/tmp/cklab_gpu0.lock"), type=Path)
    p_one.add_argument("--device", default="cuda")
    p_one.add_argument("--lock-during-compile", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        return run_worker_daemon(
            queue_dir=args.queue_dir,
            device=args.device,
            poll_interval_s=args.poll_interval,
            idle_timeout_s=args.idle_timeout,
            per_request_timeout_s=args.request_timeout,
            prelock_workers=args.prelock_workers,
            lock_during_compile=args.lock_during_compile,
            gpu_lock_path=args.gpu_lock,
        )
    if args.cmd == "exec-one":
        return run_single_eval_request(
            req_path=args.request,
            out_path=args.output,
            gpu_lock_path=args.gpu_lock,
            device=args.device,
            lock_during_compile=args.lock_during_compile,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
