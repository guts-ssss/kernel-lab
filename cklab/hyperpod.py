"""Remote GPU worker lifecycle (HyperPod-compatible REST API) & shared-queue client.

Launches a persistent GPU evaluation worker via a configurable cluster API
(HYPERPOD_API / HYPERPOD_API_TOKEN), dispatches evaluation jobs over a shared
filesystem queue, and stops the job cleanly when finished.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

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

        mount_guard = (
            f"test \"$(stat -f -c %T {shared_mount_check_path} 2>/dev/null || echo missing)\" = lustre; "
            if shared_mount_check_path
            else ""
        )
        lock_flag = " --lock-during-compile" if lock_during_compile else ""
        cmd_str = (
            "set -euo pipefail; "
            "umask 0002; "
            f"{mount_guard}"
            "export PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH; "
            f"export PYTHONPATH={repo_root}:${{PYTHONPATH:-}}; "
            "export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1; "
            f"export TRITON_CACHE_DIR=/tmp/cklab_triton_cache; mkdir -p \"$TRITON_CACHE_DIR\" {queue_dir}; "
            f"python -u -m cklab.gpu_worker serve --queue-dir {queue_dir} --device cuda "
            f"--idle-timeout {idle_timeout_s} --prelock-workers {max(1, int(prelock_workers))}{lock_flag} "
            f"2>&1 | tee -a {queue_dir}/worker.log"
        )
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
            "env": {
                "OMP_NUM_THREADS": "4",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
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


class SharedQueueEvaluator:
    """Client that submits candidate evaluation requests to a running GPU worker via shared storage."""

    def __init__(self, queue_dir: Path, timeout_s: float = 240.0, poll_interval_s: float = 0.5) -> None:
        self.queue_dir = Path(queue_dir).resolve()
        self.pending_dir = self.queue_dir / "pending"
        self.done_dir = self.queue_dir / "done"
        self.hb_path = self.queue_dir / "worker_heartbeat.json"
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.done_dir.mkdir(parents=True, exist_ok=True)

    def wait_for_worker_ready(self, timeout_s: float = 300.0) -> dict[str, Any]:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.hb_path.exists():
                try:
                    hb = load_json(self.hb_path)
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


# Backwards-compatible alias
FSxQueueEvaluator = SharedQueueEvaluator
