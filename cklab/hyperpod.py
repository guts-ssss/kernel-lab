"""Remote GPU worker lifecycle (HyperPod-compatible REST API) & shared-queue pool client.

Launches persistent GPU evaluation worker(s) via a configurable cluster API
(HYPERPOD_API / HYPERPOD_API_TOKEN), dispatches evaluation jobs over a shared
filesystem queue (with multi-worker preemption relay & stale-orphan rescue),
and stops jobs cleanly when finished.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .models import MetricBudget, dump_json, load_json, utc_now

DEFAULT_HYPERPOD_API = os.environ.get("HYPERPOD_API", "")
DEFAULT_IMAGE = os.environ.get("CKLAB_WORKER_IMAGE", "")
DEFAULT_TOPIC_ID = os.environ.get("CKLAB_TOPIC_ID", "")


def _load_hyperpod_token() -> str:
    for key in ("HYPERPOD_API_TOKEN", "HYPERPOD_TOKEN_APS2_PROD"):
        if os.environ.get(key):
            return os.environ[key]
    env_path = os.environ.get("HYPERPOD_ENV_FILE")
    if env_path and Path(env_path).exists():
        env_file = Path(env_path)
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k in ("HYPERPOD_TOKEN_APS2_PROD", "HYPERPOD_API_TOKEN") and v:
                return v
    raise RuntimeError("Missing HYPERPOD_API_TOKEN (or HYPERPOD_ENV_FILE) credential")


class HyperPodClient:
    def __init__(self, api_base: str | None = None) -> None:
        base = api_base or os.environ.get("HYPERPOD_API") or DEFAULT_HYPERPOD_API
        if not base:
            raise ValueError("Missing cluster API endpoint: pass --api-base or set HYPERPOD_API")
        self.api_base = base.rstrip("/")
        self._token = _load_hyperpod_token()

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Authorization": f"Bearer {self._token}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.api_base}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"HyperPod {method} {path} HTTP {exc.code}: {detail}") from exc

    def resolve_workspace_id(self, workspace_name: str) -> str:
        ws_list = self._req("GET", "/api/v1/workspaces")
        for w in ws_list:
            if w.get("name") == workspace_name:
                return str(w["id"])
        raise ValueError(f"Workspace not found: {workspace_name}")

    def resolve_resource_template(self, ws_id: str, gpus: int) -> dict[str, Any]:
        templates = self._req("GET", f"/api/v1/workspaces/{ws_id}/resource-templates")
        matches = [
            t for t in templates
            if (t.get("resource") or {}).get("gpu") == gpus
        ]
        if not matches:
            raise ValueError(f"No resource template with gpu={gpus} in workspace {ws_id}")
        matches.sort(key=lambda t: (0 if t.get("creator_username") == "system" else 1, t.get("name", "")))
        return matches[0]

    def submit_worker_job(
        self,
        workspace_name: str,
        queue_dir: Path,
        repo_root: Path,
        display_name: str,
        topic_id: str = DEFAULT_TOPIC_ID,
        gpus: int = 1,
        deadline_s: int = 1800,
        idle_timeout_s: int = 900,
        image: str = DEFAULT_IMAGE,
        instance_type: str = "ml.p6-b300.48xlarge",
        shared_mount_pvc: str | None = None,
        shared_mount_check_path: str | None = None,
        extra_pythonpath: str = "",
        per_request_timeout_s: float = 360.0,
        bootstrap_cmd: str = "",
        extra_env: dict[str, str] | None = None,
        prelock_workers: int = 2,
        lock_during_compile: bool = False,
    ) -> dict[str, Any]:
        if not image:
            raise ValueError("Missing worker container image: pass --image or set CKLAB_WORKER_IMAGE")
        ws_id = self.resolve_workspace_id(workspace_name)
        tpl = self.resolve_resource_template(ws_id, gpus)
        queue_dir = Path(queue_dir).resolve()
        repo_root = Path(repo_root).resolve()
        queue_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("pending", "running", "done"):
            d = queue_dir / sub
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(d, 0o775)
        os.chmod(queue_dir, 0o775)

        py_entries = [str(repo_root)]
        if extra_pythonpath:
            py_entries.extend([p for p in extra_pythonpath.split(":") if p])
        py_prefix = ":".join(py_entries)
        bootstrap_prefix = f"{bootstrap_cmd.strip().rstrip(';')}; " if bootstrap_cmd.strip() else ""
        lock_flag = " --lock-during-compile" if lock_during_compile else ""
        mount_guard = (
            f"test \"$(stat -f -c %T {shared_mount_check_path} 2>/dev/null || echo missing)\" = lustre; "
            if shared_mount_check_path
            else ""
        )
        cmd_str = (
            "set -euo pipefail; "
            "umask 0002; "
            f"{mount_guard}"
            "export PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH; "
            f"export PYTHONPATH={py_prefix}:${{PYTHONPATH:-}}; "
            "export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1; "
            f"export TRITON_CACHE_DIR=/tmp/cklab_triton_cache; mkdir -p \"$TRITON_CACHE_DIR\" {queue_dir}; "
            f"{bootstrap_prefix}"
            f"python -u -m cklab.gpu_worker serve --queue-dir {queue_dir} --device cuda "
            f"--idle-timeout {idle_timeout_s} --request-timeout {per_request_timeout_s} "
            f"--prelock-workers {max(1, int(prelock_workers))}{lock_flag} 2>&1 | tee -a {queue_dir}/worker.log"
        )
        job_env = {
            "OMP_NUM_THREADS": "4",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if extra_env:
            job_env.update(extra_env)
        labels: dict[str, str] = {"tool": "cklab"}
        if topic_id:
            labels["topic_id"] = topic_id
        fsx_mounts = [{"pvc_name": shared_mount_pvc}] if shared_mount_pvc else []
        payload = {
            "display_name": display_name[:29],
            "description": f"cklab persistent GPU evaluation worker ({display_name})",
            "image": image,
            "instance_type": instance_type,
            "node_count": 1,
            "template_id": tpl["template_id"],
            "template_updated_at": tpl["updated_at"],
            "command": ["/bin/bash", "-lc", cmd_str],
            "env": job_env,
            "fsx_mounts": fsx_mounts,
            "priority_class": "common-priority",
            "clean_pod_policy": "All",
            "ttl_seconds_after_finished": 60,
            "active_deadline_seconds": deadline_s,
            "job_max_retry_count": 0,
            "labels": labels,
            "run_policy_override": {
                "cleanPodPolicy": "All",
                "ttlSecondsAfterFinished": 60,
                "jobMaxRetryCount": 0,
                "activeDeadlineSeconds": deadline_s,
                "restartPolicy": {
                    "numRestartBeforeFullJobRestart": 0,
                    "maxFullJobRestarts": 0,
                    "evalPeriodSeconds": 3600,
                },
            },
        }
        dump_json(queue_dir / "hyperpod_payload.json", payload)
        created = self._req("POST", f"/api/v1/workspaces/{ws_id}/training-jobs", payload=payload)
        dump_json(queue_dir / "hyperpod_job.json", created)
        return created

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._req("GET", f"/api/v1/training-jobs/{job_id}")

    def stop_job(self, job_id: str) -> dict[str, Any]:
        return self._req("POST", f"/api/v1/training-jobs/{job_id}/stop", payload={})

    def list_training_jobs(
        self,
        workspace_name: str,
        *,
        page: int = 1,
        page_size: int = 50,
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        ws_id = self.resolve_workspace_id(workspace_name)
        resp = self._req(
            "GET",
            f"/api/v1/workspaces/{ws_id}/training-jobs?page={int(page)}&page_size={int(page_size)}",
        )
        items: list[dict[str, Any]]
        if isinstance(resp, list):
            items = resp
        elif isinstance(resp, dict):
            items = list(resp.get("items") or resp.get("jobs") or resp.get("data") or [])
        else:
            items = []
        if active_only:
            items = [
                j
                for j in items
                if j.get("ended_at") is None
                and str(j.get("phase") or j.get("status") or "").lower()
                not in ("succeeded", "failed", "stopped", "cancelled", "canceled", "completed")
            ]
        return items

    def cleanup_cklab_jobs(
        self,
        workspace_name: str = "infra-flex",
        *,
        name_prefix: str = "cklab",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Stop all active cklab HyperPod jobs in a workspace and verify zero remain."""
        active = self.list_training_jobs(workspace_name, active_only=True)
        matched: list[dict[str, Any]] = []
        for j in active:
            labels = j.get("labels") or {}
            dname = str(j.get("display_name") or j.get("name") or "")
            if labels.get("tool") == "cklab" or (name_prefix and dname.startswith(name_prefix)):
                matched.append(j)

        stopped: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        if not dry_run:
            for j in matched:
                jid = str(j.get("id") or "")
                if not jid:
                    continue
                try:
                    self.stop_job(jid)
                    stopped.append({"id": jid, "display_name": j.get("display_name") or j.get("name")})
                except Exception as exc:
                    errors.append({"id": jid, "error": str(exc)})

        remaining = self.list_training_jobs(workspace_name, active_only=True)
        remaining_cklab = [
            {"id": j.get("id"), "display_name": j.get("display_name") or j.get("name"), "phase": j.get("phase")}
            for j in remaining
            if (j.get("labels") or {}).get("tool") == "cklab"
            or (name_prefix and str(j.get("display_name") or j.get("name") or "").startswith(name_prefix))
        ]
        return {
            "workspace": workspace_name,
            "dry_run": dry_run,
            "matched_count": len(matched),
            "stopped": stopped,
            "errors": errors,
            "remaining_active_cklab": remaining_cklab,
            "zero_remaining": len(remaining_cklab) == 0,
        }


class FSxQueueEvaluator:
    """Client that submits candidate evaluation requests to a running GPU worker via FSx."""

    def __init__(self, queue_dir: Path, timeout_s: float = 240.0, poll_interval_s: float = 0.5) -> None:
        self.queue_dir = Path(queue_dir).resolve()
        self.pending_dir = self.queue_dir / "pending"
        self.running_dir = self.queue_dir / "running"
        self.done_dir = self.queue_dir / "done"
        self.hb_path = self.queue_dir / "worker_heartbeat.json"
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.running_dir.mkdir(parents=True, exist_ok=True)
        self.done_dir.mkdir(parents=True, exist_ok=True)

    def read_heartbeat(self) -> dict[str, Any] | None:
        if not self.hb_path.exists():
            return None
        try:
            return load_json(self.hb_path)
        except Exception:
            return None

    def is_worker_alive(self, max_stale_s: float = 90.0) -> bool:
        hb = self.read_heartbeat()
        if not hb:
            return False
        try:
            age = time.time() - float(hb.get("epoch", 0))
            return hb.get("state") in ("ready", "idle", "busy") and age < max_stale_s
        except Exception:
            return False

    def wait_for_worker_ready(self, timeout_s: float = 300.0) -> dict[str, Any]:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            hb = self.read_heartbeat()
            if hb:
                try:
                    age = time.time() - float(hb.get("epoch", 0))
                    if hb.get("state") in ("ready", "idle", "busy") and age < 120:
                        return hb
                except Exception:
                    pass
            time.sleep(min(2.0, max(0.05, self.poll_interval_s)))
        raise TimeoutError(f"GPU worker did not become ready within {timeout_s}s at {self.queue_dir}")

    def signal_stop(self) -> None:
        (self.queue_dir / "STOP").write_text(utc_now() + "\n", encoding="utf-8")

    def evaluate(
        self,
        task_spec_path: Path,
        baseline_source_path: Path,
        candidate_source_path: Path,
        public_entry_symbol: str,
        budget: MetricBudget,
        warmup: int = 8,
        iters: int = 24,
        run_robustness: bool = True,
        is_baseline_self: bool = False,
        release_parent_source_path: Path | None = None,
        gate_profile: str = "strict",
        lock_during_compile: bool | None = None,
        timing_mode: str = "event",
        screen_only: bool = False,
    ) -> dict[str, Any]:
        req_id = f"req_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        payload = {
            "request_id": req_id,
            "task_spec_path": str(Path(task_spec_path).resolve()),
            "baseline_source_path": str(Path(baseline_source_path).resolve()),
            "candidate_source_path": str(Path(candidate_source_path).resolve()),
            "public_entry_symbol": public_entry_symbol,
            "budget": budget.to_dict(),
            "warmup": warmup,
            "iters": iters,
            "run_robustness": run_robustness,
            "is_baseline_self": is_baseline_self,
            "release_parent_source_path": str(Path(release_parent_source_path).resolve()) if release_parent_source_path else None,
            "gate_profile": gate_profile,
            "timing_mode": timing_mode,
            "screen_only": bool(screen_only),
            "submitted_at": utc_now(),
        }
        if lock_during_compile is not None:
            payload["lock_during_compile"] = bool(lock_during_compile)
        tmp_req = self.pending_dir / f".{req_id}.json.tmp"
        final_req = self.pending_dir / f"{req_id}.json"
        tmp_req.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_req, final_req)

        res_path = self.done_dir / f"{req_id}.result.json"
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            if res_path.exists():
                try:
                    return load_json(res_path)
                except json.JSONDecodeError:
                    pass
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"Evaluation request {req_id} timed out after {self.timeout_s}s")

    def probe_entry(
        self,
        entry_pointer_path: Path,
        expected_source_path: Path,
        expected_sha256: str,
        public_entry_symbol: str,
        probe_timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """Run fresh-process public-entry verification on the remote GPU worker."""
        req_id = f"probe_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        payload = {
            "request_type": "probe_entry",
            "request_id": req_id,
            "entry_pointer_path": str(Path(entry_pointer_path).resolve()),
            "expected_source_path": str(Path(expected_source_path).resolve()),
            "expected_sha256": expected_sha256,
            "public_entry_symbol": public_entry_symbol,
            "probe_timeout_s": float(probe_timeout_s),
            "submitted_at": utc_now(),
        }
        tmp_req = self.pending_dir / f".{req_id}.json.tmp"
        final_req = self.pending_dir / f"{req_id}.json"
        tmp_req.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_req, final_req)

        res_path = self.done_dir / f"{req_id}.result.json"
        deadline = time.time() + min(self.timeout_s, max(60.0, float(probe_timeout_s) + 30.0))
        while time.time() < deadline:
            if res_path.exists():
                try:
                    return load_json(res_path)
                except json.JSONDecodeError:
                    pass
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"Entry probe request {req_id} timed out")


class FSxPoolEvaluator:
    """Elastic multi-worker FSx queue pool with preemption relay & stale-orphan rescue.

    - Starts immediately once >= 1 worker queue becomes READY (never blocks on slow flex slots).
    - Dispatches every evaluation request to the least-loaded alive worker.
    - Background supervisor thread performs two safety sweeps:
      1. Preemption relay: if a worker goes stale/dead, moves its pending/running requests to
         an alive worker and copies completed results back to the original queue's `done/`.
      2. Stale-orphan rescue: if a worker IS alive but a request has been sitting in `running/`
         longer than `orphan_age_s` while NOT listed in the worker heartbeat's `active_requests`,
         moves it back to `pending/` (so a killed subprocess or mid-crash claim never stalls).
      3. Optional HyperPod job auto-replacer callback when a tracked worker job has ended.
    """

    def __init__(
        self,
        queue_dirs: list[Path],
        timeout_s: float = 360.0,
        poll_interval_s: float = 0.25,
        alive_stale_s: float = 75.0,
        dead_stale_s: float = 150.0,
        orphan_age_s: float = 45.0,
        relay_interval_s: float = 2.0,
        on_worker_dead: Callable[[int, Path], None] | None = None,
    ) -> None:
        if not queue_dirs:
            raise ValueError("FSxPoolEvaluator requires at least one queue_dir")
        self.clients = [
            FSxQueueEvaluator(qd, timeout_s=timeout_s, poll_interval_s=poll_interval_s)
            for qd in queue_dirs
        ]
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self.alive_stale_s = alive_stale_s
        self.dead_stale_s = dead_stale_s
        self.orphan_age_s = orphan_age_s
        self.relay_interval_s = relay_interval_s
        self.on_worker_dead = on_worker_dead

        self._lock = threading.Lock()
        self._in_flight = [0 for _ in self.clients]
        # req_id -> (orig_client, target_client, relayed_epoch)
        self._relayed: dict[str, tuple[FSxQueueEvaluator, FSxQueueEvaluator, float]] = {}
        self._dead_notified: set[int] = set()
        self._stop_evt = threading.Event()
        self._relay_thread: threading.Thread | None = None
        self.relayed_count = 0
        self.rescued_orphan_count = 0

    def start_supervisor(self) -> None:
        if self._relay_thread is not None and self._relay_thread.is_alive():
            return
        self._stop_evt.clear()
        self._relay_thread = threading.Thread(
            target=self._supervisor_loop,
            name="cklab-pool-supervisor",
            daemon=True,
        )
        self._relay_thread.start()

    def close(self, signal_workers_stop: bool = False) -> None:
        self._stop_evt.set()
        if self._relay_thread is not None:
            self._relay_thread.join(timeout=5.0)
            self._relay_thread = None
        if signal_workers_stop:
            for c in self.clients:
                try:
                    c.signal_stop()
                except OSError:
                    pass

    def __enter__(self) -> "FSxPoolEvaluator":
        self.start_supervisor()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(signal_workers_stop=False)

    def wait_for_any_ready(self, timeout_s: float = 300.0) -> tuple[FSxQueueEvaluator, dict[str, Any]]:
        self.start_supervisor()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            for c in self.clients:
                if c.is_worker_alive(max_stale_s=max(90.0, self.alive_stale_s)):
                    hb = c.read_heartbeat()
                    if hb:
                        return c, hb
            time.sleep(min(1.5, max(0.05, self.poll_interval_s)))
        raise TimeoutError(f"No GPU worker became ready within {timeout_s}s across {len(self.clients)} queue(s)")

    def sweep_once(self) -> None:
        """Run one pass of result return, dead-worker preemption relay, and active_requests orphan rescue."""
        now = time.time()
        alive = [c for c in self.clients if c.is_worker_alive(max_stale_s=self.alive_stale_s)]
        dead = [c for c in self.clients if not c.is_worker_alive(max_stale_s=self.dead_stale_s)]

        # 0. Trigger optional worker-dead replacement hook
        if self.on_worker_dead is not None:
            for idx, c in enumerate(self.clients):
                if c in dead:
                    if idx not in self._dead_notified and c.hb_path.exists():
                        self._dead_notified.add(idx)
                        try:
                            self.on_worker_dead(idx, c.queue_dir)
                        except Exception:
                            pass
                else:
                    self._dead_notified.discard(idx)

        # 1. Return completed relayed results back to their origin queue's done/
        for req_id in list(self._relayed.keys()):
            orig_c, tgt_c, _ = self._relayed[req_id]
            src_res = tgt_c.done_dir / f"{req_id}.result.json"
            if src_res.exists():
                dst_res = orig_c.done_dir / f"{req_id}.result.json"
                try:
                    os.replace(src_res, dst_res)
                except FileNotFoundError:
                    pass
                self._relayed.pop(req_id, None)
            elif (not tgt_c.is_worker_alive(max_stale_s=self.dead_stale_s)) and alive:
                # Target worker also died; re-relay to another alive worker
                for sub_dir in (tgt_c.pending_dir, tgt_c.running_dir):
                    rf = sub_dir / f"{req_id}.json"
                    if rf.exists():
                        new_tgt = min(
                            alive,
                            key=lambda q: len(list(q.pending_dir.glob("*.json"))) + len(list(q.running_dir.glob("*.json"))),
                        )
                        try:
                            os.replace(rf, new_tgt.pending_dir / rf.name)
                            self._relayed[req_id] = (orig_c, new_tgt, now)
                            self.relayed_count += 1
                        except FileNotFoundError:
                            pass
                        break

        # 2. Relay stuck pending/running requests from dead workers to least-loaded alive worker
        if alive and dead:
            for dc in dead:
                for sub_dir in (dc.pending_dir, dc.running_dir):
                    for rf in sorted(sub_dir.glob("*.json")):
                        req_id = rf.stem
                        if req_id in self._relayed or (dc.done_dir / f"{req_id}.result.json").exists():
                            continue
                        tgt = min(
                            alive,
                            key=lambda q: len(list(q.pending_dir.glob("*.json"))) + len(list(q.running_dir.glob("*.json"))),
                        )
                        try:
                            os.replace(rf, tgt.pending_dir / rf.name)
                            self._relayed[req_id] = (dc, tgt, now)
                            self.relayed_count += 1
                        except FileNotFoundError:
                            pass

        # 3. Stale-orphan rescue on ALIVE workers: check heartbeat `active_requests` before touching `running/`
        for ac in alive:
            hb = ac.read_heartbeat() or {}
            active_set = set(hb.get("active_requests") or [])
            if hb.get("current_request"):
                active_set.add(str(hb["current_request"]))
            for rf in sorted(ac.running_dir.glob("*.json")):
                req_id = rf.stem
                if req_id in active_set or (ac.done_dir / f"{req_id}.result.json").exists():
                    continue
                try:
                    age = now - rf.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age >= self.orphan_age_s:
                    try:
                        os.replace(rf, ac.pending_dir / rf.name)
                        self.rescued_orphan_count += 1
                    except FileNotFoundError:
                        pass

    def _supervisor_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.sweep_once()
            except Exception:
                pass
            self._stop_evt.wait(self.relay_interval_s)

    def _pick_client(self, deadline: float) -> tuple[int, FSxQueueEvaluator]:
        while time.time() < deadline:
            with self._lock:
                alive_idxs = [
                    i for i, c in enumerate(self.clients)
                    if c.is_worker_alive(max_stale_s=self.alive_stale_s)
                ]
                if alive_idxs:
                    idx = min(
                        alive_idxs,
                        key=lambda i: (
                            self._in_flight[i],
                            len(list(self.clients[i].pending_dir.glob("*.json")))
                            + len(list(self.clients[i].running_dir.glob("*.json"))),
                        ),
                    )
                    self._in_flight[idx] += 1
                    return idx, self.clients[idx]
            time.sleep(min(1.0, max(0.05, self.poll_interval_s)))
        raise TimeoutError(f"No alive GPU worker available in pool before timeout ({self.timeout_s}s)")

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        self.start_supervisor()
        deadline = time.time() + self.timeout_s
        idx, cli = self._pick_client(deadline)
        try:
            return cli.evaluate(**kwargs)
        finally:
            with self._lock:
                self._in_flight[idx] = max(0, self._in_flight[idx] - 1)

    def probe_entry(
        self,
        entry_pointer_path: Path,
        expected_source_path: Path,
        expected_sha256: str,
        public_entry_symbol: str,
        probe_timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        self.start_supervisor()
        deadline = time.time() + self.timeout_s
        idx, cli = self._pick_client(deadline)
        try:
            return cli.probe_entry(
                entry_pointer_path=entry_pointer_path,
                expected_source_path=expected_source_path,
                expected_sha256=expected_sha256,
                public_entry_symbol=public_entry_symbol,
                probe_timeout_s=probe_timeout_s,
            )
        finally:
            with self._lock:
                self._in_flight[idx] = max(0, self._in_flight[idx] - 1)
