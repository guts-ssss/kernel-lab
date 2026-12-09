"""Persistent GPU evaluation worker communicating over a shared filesystem queue.

Implements CompoundingKernel's lock-decoupled evaluation lesson (§5.1):
  - One long-lived GPU job avoids per-trial pod scheduling / container startup overhead.
  - Static anti-cheat and isolated-subprocess verification run cleanly per request.
  - Exclusive per-GPU flock wraps only the actual GPU execution phase.
  - Atomic claim/write prevents duplicate execution or half-written results.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .models import MetricBudget, dump_json, load_json, utc_now
from .verifier import evaluate_candidate

_STOP = False


def _handle_signal(signum: int, frame: Any) -> None:
    global _STOP
    _STOP = True


def run_single_eval_request(req_path: Path, out_path: Path, gpu_lock_path: Path, device: str = "cuda") -> int:
    """Execute one request JSON in this process (typically invoked in an isolated subprocess)."""
    req = load_json(req_path)
    budget = MetricBudget.from_dict(req.get("budget") or {})
    with gpu_lock_path.open("a+") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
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
            )
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    result["request_id"] = req.get("request_id")
    result["worker_host"] = socket.gethostname()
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
) -> int:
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

    gpu_lock_path = Path("/tmp/cklab_gpu0.lock")
    stop_flag = queue_dir / "STOP"
    hb_path = queue_dir / "worker_heartbeat.json"
    gpu_info = _detect_gpu_info()
    started_at = time.time()
    last_active = started_at
    processed = 0

    def write_hb(state: str, current_req: str | None = None) -> None:
        dump_json(
            hb_path,
            {
                "state": state,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "device": device,
                "gpu_info": gpu_info,
                "processed_requests": processed,
                "current_request": current_req,
                "started_at": started_at,
                "updated_at": utc_now(),
                "epoch": time.time(),
            },
        )

    write_hb("ready")
    print(f"[cklab-worker] ready on {socket.gethostname()} queue={queue_dir} gpu={gpu_info}", flush=True)

    while not _STOP:
        if stop_flag.exists():
            print("[cklab-worker] STOP file detected; exiting cleanly.", flush=True)
            write_hb("stopped")
            return 0

        pending_files = sorted(pending_dir.glob("*.json"))
        if not pending_files:
            if time.time() - last_active > idle_timeout_s:
                print("[cklab-worker] idle timeout reached; exiting cleanly.", flush=True)
                write_hb("idle_exit")
                return 0
            write_hb("idle")
            time.sleep(poll_interval_s)
            continue

        req_file = pending_files[0]
        req_id = req_file.stem
        claimed = running_dir / req_file.name
        try:
            os.replace(req_file, claimed)
        except FileNotFoundError:
            continue

        last_active = time.time()
        out_path = done_dir / f"{req_id}.result.json"
        write_hb("busy", current_req=req_id)
        print(f"[cklab-worker] evaluating {req_id}", flush=True)

        # Run each evaluation in an isolated subprocess so CUDA/Triton/import state
        # cannot leak across candidates and fatal GPU errors cannot kill the worker.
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
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=per_request_timeout_s,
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
            processed += 1
            last_active = time.time()
            write_hb("ready")
            print(f"[cklab-worker] finished {req_id} in {time.perf_counter() - t0:.2f}s", flush=True)

    write_hb("stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cklab GPU evaluation worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run persistent shared-queue GPU worker daemon")
    p_serve.add_argument("--queue-dir", required=True, type=Path)
    p_serve.add_argument("--device", default="cuda")
    p_serve.add_argument("--poll-interval", type=float, default=0.5)
    p_serve.add_argument("--idle-timeout", type=float, default=1800.0)
    p_serve.add_argument("--request-timeout", type=float, default=240.0)

    p_one = sub.add_parser("exec-one", help="Run one evaluation request in this process")
    p_one.add_argument("--request", required=True, type=Path)
    p_one.add_argument("--output", required=True, type=Path)
    p_one.add_argument("--gpu-lock", default=Path("/tmp/cklab_gpu0.lock"), type=Path)
    p_one.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        return run_worker_daemon(
            queue_dir=args.queue_dir,
            device=args.device,
            poll_interval_s=args.poll_interval,
            idle_timeout_s=args.idle_timeout,
            per_request_timeout_s=args.request_timeout,
        )
    if args.cmd == "exec-one":
        return run_single_eval_request(
            req_path=args.request,
            out_path=args.output,
            gpu_lock_path=args.gpu_lock,
            device=args.device,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
