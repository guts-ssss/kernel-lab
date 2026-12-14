"""Real-time monitoring dashboard server & static HTML exporter for Kernel Lab / cklab.

Builds a unified Trial/Version DAG graph model from two sources:
  1. cklab runs (append-only ledger + read-only SQLite + GPU worker heartbeat + Playbook)
  2. Classic kernel-lab `campaign-state@1` JSON files (e.g. kernellab_dsa/campaign/campaign.json)

Features:
  - Zero external Python/JS dependencies (stdlib HTTP server + self-contained SVG/JS UI)
  - Read-only localhost HTTP server with 5s live polling (`/api/snapshot`, `/api/diff`)
  - Single-file self-contained HTML exporter ready for static hosting or offline review
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import os
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .archive import RunArchive
from .models import load_json, utc_now
from .playbook import TrajectoryPlaybook

UI_TEMPLATE_PATH = Path(__file__).resolve().parent / "monitor_ui.html"


def _safe_read_text(path: Path, max_chars: int = 30000) -> str:
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > max_chars:
            return txt[:max_chars] + f"\n# ... ({len(txt) - max_chars} chars truncated)"
        return txt
    except OSError:
        return ""


def _compute_unified_diff(parent_text: str, child_text: str, parent_label: str, child_label: str, max_lines: int = 260) -> str:
    if not parent_text and not child_text:
        return ""
    lines = list(
        difflib.unified_diff(
            parent_text.splitlines(),
            child_text.splitlines(),
            fromfile=f"{parent_label}/source.py",
            tofile=f"{child_label}/source.py",
            n=3,
            lineterm="",
        )
    )
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines omitted)"])
    return "\n".join(lines)


def _read_worker_status(queue_dir: Path | None) -> dict[str, Any]:
    if queue_dir is None or not queue_dir.exists():
        return {"configured": False, "state": "offline", "pending_count": 0, "running_count": 0}
    hb_path = queue_dir / "worker_heartbeat.json"
    pending_dir = queue_dir / "pending"
    running_dir = queue_dir / "running"
    done_dir = queue_dir / "done"
    pending_n = len(list(pending_dir.glob("*.json"))) if pending_dir.exists() else 0
    running_n = len(list(running_dir.glob("*.json"))) if running_dir.exists() else 0
    done_n = len(list(done_dir.glob("*.result.json"))) if done_dir.exists() else 0

    if not hb_path.exists():
        return {
            "configured": True,
            "queue_dir": queue_dir.name,
            "state": "waiting",
            "pending_count": pending_n,
            "running_count": running_n,
            "done_count": done_n,
        }
    try:
        hb = load_json(hb_path)
    except Exception:
        return {"configured": True, "queue_dir": queue_dir.name, "state": "unknown", "pending_count": pending_n, "running_count": running_n}

    age_s = max(0.0, time.time() - float(hb.get("epoch", 0)))
    raw_state = str(hb.get("state", "unknown"))
    is_live = raw_state in ("ready", "idle", "busy") and age_s < 120.0
    gpu_info = hb.get("gpu_info") or {}
    return {
        "configured": True,
        "queue_dir": queue_dir.name,
        "state": raw_state if is_live else ("stopped" if raw_state in ("stopped", "idle_exit") else "stale"),
        "is_live": is_live,
        "age_s": round(age_s, 1),
        "gpu_name": gpu_info.get("gpu_name") or "unknown",
        "compute_capability": gpu_info.get("compute_capability"),
        "torch_version": gpu_info.get("torch_version"),
        "cuda_version": gpu_info.get("cuda_version"),
        "processed_requests": hb.get("processed_requests", 0),
        "current_request": hb.get("current_request"),
        "pending_count": pending_n,
        "running_count": running_n,
        "done_count": done_n,
        "updated_at": hb.get("updated_at"),
    }


def build_cklab_run_graph(
    run_dir: Path,
    include_sources: bool = False,
    queue_dir: Path | None = None,
) -> dict[str, Any]:
    """Project one cklab RunArchive into the unified Trial/Version flowchart schema."""
    arc = RunArchive(run_dir)
    if not arc.db_path.exists() and arc.ledger_path.exists():
        arc.rebuild_db()
    meta = arc.get_run_meta()
    contract = arc.load_contract()
    trials = arc.query_readonly(
        "SELECT * FROM v_scored_trials ORDER BY is_baseline DESC, trial_id ASC"
    )
    releases = arc.query_readonly("SELECT * FROM releases ORDER BY version_id ASC")
    traces = arc.query_readonly(
        "SELECT seq, role, trial_id, action, summary, created_at FROM traces ORDER BY seq DESC LIMIT 40"
    )
    active_entry = load_json(arc.default_entry_path) if arc.default_entry_path.exists() else {}
    active_id = active_entry.get("active_version_id") or active_entry.get("active_id") or "baseline"

    # Fetch per-workload metrics keyed by exec_id
    w_by_exec: dict[str, list[dict[str, Any]]] = {}
    for w in arc.query_readonly(
        "SELECT exec_id, case_id, baseline_ms, candidate_ms, speedup_vs_baseline, "
        "baseline_peak_mb, candidate_peak_mb, max_abs_error, signed_mean_drift, correct, "
        "regime, hbm_floor_ms, achieved_tb_s, hbm_util_pct "
        "FROM workload_evals ORDER BY case_id ASC"
    ):
        w_by_exec.setdefault(w["exec_id"], []).append(w)

    # Identify best path & stepping stones (CompoundingKernel §7 criterion)
    by_trial = {t["trial_id"]: t for t in trials}
    best_rows = arc.query_readonly("SELECT trial_id FROM v_best_correct LIMIT 1")
    best_trial_id = best_rows[0]["trial_id"] if best_rows else None
    best_path_set: set[str] = set()
    cur = best_trial_id
    while cur and cur in by_trial and cur not in best_path_set:
        best_path_set.add(cur)
        cur = by_trial[cur].get("source_parent_id")

    running_best = 1.0
    stepping_stone_ids: set[str] = set()
    for t in trials:
        tid = t["trial_id"]
        if tid == "baseline":
            continue
        pid = t.get("source_parent_id") or "baseline"
        p_spd = float(by_trial.get(pid, {}).get("geomean_speedup_vs_baseline") or 1.0)
        c_spd = t.get("geomean_speedup_vs_baseline")
        valid = bool(t.get("correct") == 1 and t.get("anti_cheat_pass") == 1 and t.get("robust_verdict") != "NOT_ROBUST" and c_spd)
        if tid in best_path_set and tid != best_trial_id:
            if (not valid) or (float(c_spd) < 0.95 * p_spd) or (float(c_spd) < 0.90 * running_best):
                stepping_stone_ids.add(tid)
        if valid and c_spd:
            running_best = max(running_best, float(c_spd))

    # Load source texts lazily for diffs if requested
    src_cache: dict[str, str] = {}
    if include_sources:
        for t in trials:
            p = Path(t["source_path"])
            src_cache[t["trial_id"]] = _safe_read_text(p)

    # Build nodes & edges
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    step_idx = 0

    for t in trials:
        tid = t["trial_id"]
        is_base = bool(t["is_baseline"])
        mtags = json.loads(t.get("mechanism_tags_json") or "[]")
        cited = json.loads(t.get("cited_card_ids_json") or "[]")
        donors = []
        # Donor IDs live in trials table
        drow = arc.query_readonly("SELECT donor_ids_json FROM trials WHERE trial_id = ?", (tid,))
        if drow:
            donors = json.loads(drow[0]["donor_ids_json"] or "[]")

        if is_base:
            kind = "baseline"
            status = "baseline"
            lane = "baseline"
        else:
            kind = "trial"
            st = str(t.get("state") or "untested")
            if st == "released":
                status = "promoted"
            elif st in ("qualified", "screen-passed"):
                status = "qualified"
            elif st == "screen-failed" or t.get("correct") == 0:
                status = "failed"
            elif st == "untested":
                status = "running"
            else:
                status = st
            lane = mtags[0] if mtags else "explore"

        pid = t.get("source_parent_id")
        node_obj: dict[str, Any] = {
            "id": tid,
            "kind": kind,
            "status": status,
            "lane": lane,
            "step": step_idx,
            "title": "Fixed Starting Baseline" if is_base else str(t.get("direction") or tid)[:72],
            "direction": str(t.get("direction") or ""),
            "hypothesis": str(t.get("hypothesis") or ""),
            "source_parent": pid,
            "release_comparison_parent": t.get("release_comparison_parent_id"),
            "fixed_baseline": t.get("fixed_baseline_id") or "baseline",
            "is_best": tid == best_trial_id,
            "on_best_path": tid in best_path_set,
            "is_stepping_stone": tid in stepping_stone_ids,
            "is_active": tid == active_id,
            "mechanism_tags": mtags,
            "cited_card_ids": cited,
            "donor_ids": donors,
            "metrics": {
                "speedup_vs_baseline": round(float(t["geomean_speedup_vs_baseline"]), 4) if t.get("geomean_speedup_vs_baseline") is not None else None,
                "speedup_vs_release_parent": round(float(t["geomean_speedup_vs_release_parent"]), 4) if t.get("geomean_speedup_vs_release_parent") is not None else None,
                "median_ms": round(float(t["median_latency_ms"]), 4) if t.get("median_latency_ms") is not None else None,
                "peak_mb": round(float(t["peak_memory_mb"]), 1) if t.get("peak_memory_mb") is not None else None,
                "max_abs_error": t.get("max_abs_error"),
                "max_abs_mean_drift": t.get("max_abs_mean_drift"),
                "compile_s": round(float(t["compile_time_s"]), 2) if t.get("compile_time_s") is not None else None,
                "gpu_lock_s": round(float(t["gpu_lock_time_s"]), 2) if t.get("gpu_lock_time_s") is not None else None,
                "max_n_regs": t.get("max_n_regs"),
                "max_n_spills": t.get("max_n_spills"),
                "max_shared_bytes": t.get("max_shared_bytes"),
                "mean_hbm_util_pct": t.get("mean_hbm_util_pct"),
                "sm_clock_min_mhz": t.get("sm_clock_min_mhz"),
                "sm_clock_max_mhz": t.get("sm_clock_max_mhz"),
                "sm_clock_throttled": bool(t.get("sm_clock_throttled")),
                "correct": t.get("correct"),
                "robust": t.get("robust_verdict"),
                "anti_cheat": t.get("anti_cheat_pass"),
                "numerical_gate": t.get("numerical_gate_verdict"),
            },
            "failure_category": t.get("failure_category"),
            "failure_summary": t.get("failure_summary"),
            "source_sha256": str(t.get("source_sha256") or "")[:16],
            "exec_id": t.get("exec_id"),
            "workloads": w_by_exec.get(t.get("exec_id") or "", []),
        }
        if include_sources:
            node_obj["source_code"] = src_cache.get(tid, "")
            if pid and pid in src_cache:
                node_obj["diff_from_parent"] = _compute_unified_diff(src_cache[pid], src_cache[tid], pid, tid)
        nodes.append(node_obj)
        step_idx += 1

        if pid:
            is_repair = by_trial.get(pid, {}).get("correct") == 0
            edges.append(
                {
                    "from": pid,
                    "to": tid,
                    "kind": "derives",
                    "label": "repair" if is_repair else "",
                }
            )
        for donor in donors:
            if donor and donor != pid and donor in by_trial:
                edges.append({"from": donor, "to": tid, "kind": "informs", "label": "donor"})

    # Add Version (Release) nodes & sealed_as / release_chain / rolled_back edges
    for r in releases:
        vid = r["version_id"]
        tid = r["trial_id"]
        rel_parent = r.get("release_comparison_parent_id") or "baseline"
        inv = bool(r.get("invalidated"))
        st = str(r.get("state") or "sealed")
        if inv:
            v_status = "rolled_back"
        elif vid == active_id:
            v_status = "active"
        elif st == "released":
            v_status = "released"
        else:
            v_status = "pending"

        t_ref = by_trial.get(tid, {})
        v_node: dict[str, Any] = {
            "id": vid,
            "kind": "version",
            "status": v_status,
            "lane": "release_chain",
            "step": step_idx,
            "title": f"Sealed Release · {str(r.get('mechanism_summary') or vid)[:68]}",
            "direction": str(r.get("mechanism_summary") or ""),
            "hypothesis": f"Sealed from {tid}, verified via release_checker & fresh-process public entry.",
            "source_parent": tid,
            "release_comparison_parent": rel_parent,
            "fixed_baseline": "baseline",
            "is_best": tid == best_trial_id,
            "on_best_path": True,
            "is_stepping_stone": False,
            "is_active": vid == active_id,
            "mechanism_tags": ["sealed_release", st],
            "cited_card_ids": json.loads(t_ref.get("cited_card_ids_json") or "[]"),
            "donor_ids": [],
            "metrics": {
                "speedup_vs_baseline": round(float(r["speedup_vs_baseline"]), 4) if r.get("speedup_vs_baseline") is not None else None,
                "speedup_vs_release_parent": round(float(r["speedup_vs_release_parent"]), 4) if r.get("speedup_vs_release_parent") is not None else None,
                "median_ms": round(float(t_ref["median_latency_ms"]), 4) if t_ref.get("median_latency_ms") is not None else None,
                "peak_mb": round(float(t_ref["peak_memory_mb"]), 1) if t_ref.get("peak_memory_mb") is not None else None,
                "max_abs_error": t_ref.get("max_abs_error"),
                "max_abs_mean_drift": t_ref.get("max_abs_mean_drift"),
                "correct": 1 if not inv else 0,
                "robust": t_ref.get("robust_verdict") or "ROBUST",
                "anti_cheat": 1,
                "numerical_gate": t_ref.get("numerical_gate_verdict") or "PASS",
            },
            "failure_category": "invalidated" if inv else None,
            "failure_summary": r.get("invalidation_reason"),
            "source_sha256": str(r.get("sealed_source_sha256") or "")[:16],
            "exec_id": r.get("exec_id"),
            "workloads": w_by_exec.get(r.get("exec_id") or "", []),
        }
        if include_sources:
            sealed_path = r.get("sealed_source_path")
            v_src = _safe_read_text(Path(sealed_path)) if sealed_path else src_cache.get(tid, "")
            if v_src:
                src_cache[vid] = v_src
                v_node["source_code"] = v_src
                parent_src = src_cache.get(rel_parent)
                if parent_src:
                    v_node["diff_from_parent"] = _compute_unified_diff(parent_src, v_src, rel_parent, vid)
        nodes.append(v_node)
        step_idx += 1
        edges.append(
            {
                "from": tid,
                "to": vid,
                "kind": "rolled_back" if inv else "sealed_as",
                "label": r.get("invalidation_reason") or "seal+activate",
            }
        )
        if not inv:
            gain_rel = r.get("speedup_vs_release_parent")
            edges.append(
                {
                    "from": rel_parent,
                    "to": vid,
                    "kind": "release_chain",
                    "label": f"{float(gain_rel):.2f}×" if gain_rel else "",
                }
            )

    non_base = [t for t in trials if not t["is_baseline"]]
    correct_cnt = sum(1 for t in non_base if t.get("correct") == 1 and t.get("anti_cheat_pass") == 1)
    robust_cnt = sum(1 for t in non_base if t.get("correct") == 1 and t.get("robust_verdict") == "ROBUST")
    eligible_releases = [r for r in releases if r["state"] == "released" and not r["invalidated"]]
    best_spd = float(by_trial[best_trial_id]["geomean_speedup_vs_baseline"]) if (best_trial_id and by_trial[best_trial_id].get("geomean_speedup_vs_baseline")) else 1.0
    worker_status = _read_worker_status(queue_dir)
    in_flight = any(n["status"] == "running" for n in nodes) or worker_status.get("state") == "busy"

    return {
        "schema": "cklab-monitor-graph@1",
        "source_kind": "cklab_run",
        "id": meta["run_id"],
        "title": f"{meta['run_id']} · {meta['name']}",
        "task_id": meta["task_id"],
        "operator_family": meta["operator_family"],
        "hardware": meta["hardware_target"],
        "dtype": meta["dtype"],
        "playbook_mode": meta["playbook_mode"],
        "active_entry": active_id,
        "best_trial_id": best_trial_id,
        "best_speedup": round(best_spd, 4),
        "endpoint_target_speedup": contract.budget.endpoint_target_speedup,
        "live_state": "running" if in_flight else "completed",
        "stats": {
            "trials_total": len(non_base),
            "correct_trials": correct_cnt,
            "robust_trials": robust_cnt,
            "releases_eligible": len(eligible_releases),
            "releases_total": len(releases),
            "stepping_stones": len(stepping_stone_ids),
        },
        "worker": worker_status,
        "lanes": sorted({n["lane"] for n in nodes}),
        "nodes": nodes,
        "edges": edges,
        "traces": traces,
        "decisions": [],
        "updated_at": utc_now(),
    }


def build_campaign_json_graph(campaign_json_path: Path) -> dict[str, Any]:
    """Adapt classic `kernel-lab/campaign-state@1` JSON into the same monitor graph schema."""
    raw = load_json(campaign_json_path)
    camp = raw.get("campaign") or {}
    ident = raw.get("identities") or {}
    active_target = str((ident.get("activated_default") or {}).get("target") or "")
    active_id = "baseline"
    for part in active_target.split("/"):
        if part.startswith("version_"):
            active_id = part

    raw_nodes = raw.get("nodes") or []
    raw_edges = raw.get("edges") or []

    # Find best speedup node
    best_id = None
    best_spd = 1.0
    for n in raw_nodes:
        m = n.get("metrics") or {}
        spd = m.get("speedup_vs_baseline")
        st = str(n.get("status") or "")
        if spd and st in ("active", "released", "qualified", "sealed", "promoted") and float(spd) >= best_spd:
            best_spd = float(spd)
            best_id = n["id"]

    nodes: list[dict[str, Any]] = []
    for idx, n in enumerate(raw_nodes):
        m = n.get("metrics") or {}
        nid = str(n["id"])
        kind = str(n.get("kind") or ("version" if nid.startswith("version_") else "baseline" if nid == "baseline" else "trial"))
        raw_st = str(n.get("status") or "unscreened")
        # Normalize statuses for unified visual grammar
        status_map = {
            "baseline": "baseline",
            "active": "active",
            "released": "released",
            "sealed": "released",
            "superseded": "released",
            "qualified": "qualified",
            "passed": "qualified",
            "promoted": "promoted",
            "failed": "failed",
            "rejected": "failed",
            "rolled_back": "rolled_back",
            "unscreened": "unscreened",
            "running": "running",
            "diagnostic": "diagnostic",
        }
        norm_st = status_map.get(raw_st, "diagnostic" if "fail" not in raw_st else "failed")
        if kind == "version" and nid == active_id:
            norm_st = "active"

        peak_mb = None
        if m.get("joint_peak_gib") is not None:
            peak_mb = round(float(m["joint_peak_gib"]) * 1024.0, 1)
        elif m.get("peak_mb") is not None:
            peak_mb = float(m["peak_mb"])

        nodes.append(
            {
                "id": nid,
                "kind": kind,
                "status": norm_st,
                "raw_status": raw_st,
                "lane": str(n.get("lane") or "main"),
                "step": int(n.get("t", idx)),
                "title": str(n.get("title") or nid),
                "direction": str(n.get("mechanism") or n.get("title") or ""),
                "hypothesis": str(n.get("question") or n.get("verdict") or ""),
                "verdict_note": str(n.get("verdict") or ""),
                "keep_note": str(n.get("keep") or ""),
                "source_parent": n.get("parent"),
                "release_comparison_parent": n.get("release_parent"),
                "fixed_baseline": "baseline",
                "is_best": nid == best_id,
                "on_best_path": kind == "version" or nid == best_id or nid == "baseline",
                "is_stepping_stone": any(e.get("from") == nid and e.get("kind") == "informs" for e in raw_edges),
                "is_active": nid == active_id,
                "mechanism_tags": [str(n.get("lane") or kind)],
                "cited_card_ids": [],
                "donor_ids": [],
                "metrics": {
                    "speedup_vs_baseline": m.get("speedup_vs_baseline"),
                    "speedup_vs_release_parent": m.get("speedup_vs_release_parent"),
                    "median_ms": m.get("weighted_joint_ms") or m.get("median_ms"),
                    "peak_mb": peak_mb,
                    "joint_peak_gib": m.get("joint_peak_gib"),
                    "correct": 0 if norm_st in ("failed", "rolled_back") else (1 if m.get("speedup_vs_baseline") else None),
                    "robust": "ROBUST" if norm_st in ("active", "released", "qualified") else ("UNCHECKED" if norm_st == "unscreened" else raw_st.upper()),
                    "new_validation_failures": m.get("new_validation_failures"),
                },
                "failure_category": raw_st if norm_st in ("failed", "rolled_back") else None,
                "failure_summary": str(n.get("verdict") or "") if norm_st in ("failed", "rolled_back") else None,
                "evidence_files": n.get("evidence") or [],
                "workloads": [],
            }
        )

    edges = [
        {
            "from": str(e["from"]),
            "to": str(e["to"]),
            "kind": str(e.get("kind") or "derives"),
            "label": str(e.get("label") or ""),
        }
        for e in raw_edges
    ]

    trials_only = [n for n in nodes if n["kind"] == "trial"]
    versions_only = [n for n in nodes if n["kind"] == "version"]
    live_jobs = camp.get("live_jobs") or []

    return {
        "schema": "cklab-monitor-graph@1",
        "source_kind": "kernel_lab_campaign_json",
        "id": str(camp.get("id") or campaign_json_path.parent.name),
        "title": f"{camp.get('id', 'campaign')} · {camp.get('title', 'Kernel Lab Campaign')}",
        "task_id": str(camp.get("id") or "kernel_lab"),
        "operator_family": str(camp.get("kernel") or "custom_kernel"),
        "hardware": "NVIDIA B300 (campaign-state@1)",
        "dtype": "BF16",
        "playbook_mode": "n/a (classic kernel-lab)",
        "active_entry": active_id,
        "best_trial_id": best_id,
        "best_speedup": round(best_spd, 4),
        "endpoint_target_speedup": None,
        "live_state": "running" if live_jobs else "idle",
        "state_note": str(camp.get("state") or ""),
        "stats": {
            "trials_total": len(trials_only),
            "correct_trials": sum(1 for t in trials_only if t["status"] in ("qualified", "promoted")),
            "robust_trials": sum(1 for t in trials_only if t["status"] in ("qualified", "promoted")),
            "releases_eligible": int(camp.get("qualified_releases") or len(versions_only)),
            "releases_total": len(versions_only),
            "stepping_stones": sum(1 for n in nodes if n["is_stepping_stone"]),
        },
        "worker": {
            "configured": False,
            "state": "busy" if live_jobs else "idle",
            "live_jobs": live_jobs,
            "liveness_note": str(camp.get("liveness_note") or ""),
        },
        "lanes": [str(l["id"]) for l in (raw.get("lanes") or [])],
        "lane_meta": raw.get("lanes") or [],
        "nodes": nodes,
        "edges": edges,
        "traces": [],
        "decisions": raw.get("decisions") or [],
        "updated_at": str(camp.get("liveness_checked") or raw.get("generated") or utc_now()),
    }


def collect_monitor_snapshot(
    runs_dirs: list[Path] | None = None,
    run_dirs: list[Path] | None = None,
    campaign_jsons: list[Path] | None = None,
    playbook_dir: Path | None = None,
    queue_dir: Path | None = None,
    include_sources: bool = False,
) -> dict[str, Any]:
    """Build a complete multi-campaign monitor snapshot for HTTP API or static export."""
    discovered_runs: list[Path] = []
    for r in run_dirs or []:
        p = Path(r).resolve()
        if (p / "ledger.jsonl").exists():
            discovered_runs.append(p)
    for root in runs_dirs or []:
        rp = Path(root).resolve()
        if not rp.exists():
            continue
        for child in sorted(rp.iterdir()):
            if child.is_dir() and (child / "ledger.jsonl").exists() and not child.name.startswith("_"):
                # Prefer completed or active runs; skip aborted empty r1 if v2 exists only when caller filters
                discovered_runs.append(child)

    # Deduplicate preserving order
    seen_p: set[Path] = set()
    unique_runs: list[Path] = []
    for p in discovered_runs:
        if p not in seen_p:
            seen_p.add(p)
            unique_runs.append(p)

    # Auto-detect newest queue dir if not passed
    detected_queue = queue_dir
    if detected_queue is None and runs_dirs:
        for root in runs_dirs:
            qdirs = sorted(Path(root).glob("_gpu_queue_*"), reverse=True)
            if qdirs:
                detected_queue = qdirs[0]
                break

    campaigns: list[dict[str, Any]] = []
    for cj in campaign_jsons or []:
        p = Path(cj).resolve()
        if p.exists():
            campaigns.append(build_campaign_json_graph(p))

    for rd in unique_runs:
        try:
            campaigns.append(build_cklab_run_graph(rd, include_sources=include_sources, queue_dir=detected_queue))
        except Exception as exc:
            campaigns.append(
                {
                    "schema": "cklab-monitor-graph@1",
                    "source_kind": "error",
                    "id": rd.name,
                    "title": f"{rd.name} (load error)",
                    "error": str(exc),
                    "nodes": [],
                    "edges": [],
                    "stats": {},
                }
            )

    playbook_cards: list[dict[str, Any]] = []
    if playbook_dir and Path(playbook_dir).exists():
        pb = TrajectoryPlaybook(Path(playbook_dir))
        for c in pb.list_cards():
            playbook_cards.append(
                {
                    "card_id": c["card_id"],
                    "card_type": c["card_type"],
                    "title": c["title"],
                    "source_task_id": c["source_task_id"],
                    "source_trial_id": c["source_trial_id"],
                    "speedup_vs_baseline": c["speedup_vs_baseline"],
                    "helped_count": c["helped_count"],
                    "neutral_count": c["neutral_count"],
                    "hurt_count": c["hurt_count"],
                    "confidence_score": round(float(c["confidence_score"]), 3),
                "distinct_helped_tasks": int(c.get("distinct_helped_tasks") or 0),
                "ready_for_helper_promotion": bool(c.get("ready_for_helper_promotion")),
                    "actionable_pattern": c["actionable_pattern"],
                    "pitfalls": c["pitfalls"],
                }
            )

    return {
        "generated_at": utc_now(),
        "mode": "static" if include_sources else "live",
        "worker": _read_worker_status(detected_queue),
        "campaigns": campaigns,
        "playbook_cards": playbook_cards,
    }


def render_monitor_html(
    initial_snapshot: dict[str, Any],
    live_mode: bool = False,
    auto_reload_s: int = 0,
) -> str:
    template = UI_TEMPLATE_PATH.read_text(encoding="utf-8")
    payload_json = json.dumps(initial_snapshot, ensure_ascii=False).replace("</", "<\\/")
    html = template.replace("__CKLAB_INITIAL_SNAPSHOT__", payload_json)
    html = html.replace("__CKLAB_LIVE_MODE__", "true" if live_mode else "false")
    html = html.replace("__CKLAB_AUTO_RELOAD_S__", str(max(0, int(auto_reload_s))))
    return html


def export_static_monitor(
    out_path: Path,
    runs_dirs: list[Path] | None = None,
    run_dirs: list[Path] | None = None,
    campaign_jsons: list[Path] | None = None,
    playbook_dir: Path | None = None,
    queue_dir: Path | None = None,
    auto_reload_s: int = 0,
) -> dict[str, Any]:
    snap = collect_monitor_snapshot(
        runs_dirs=runs_dirs,
        run_dirs=run_dirs,
        campaign_jsons=campaign_jsons,
        playbook_dir=playbook_dir,
        queue_dir=queue_dir,
        include_sources=True,
    )
    html = render_monitor_html(snap, live_mode=False, auto_reload_s=auto_reload_s)
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return {
        "out_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "campaigns": len(snap["campaigns"]),
        "playbook_cards": len(snap["playbook_cards"]),
        "auto_reload_s": max(0, int(auto_reload_s)),
    }


def _load_apodex_share_client() -> tuple[Any, str] | None:
    """Discover optional local share client + persisted token without printing secrets."""
    candidates = [
        Path.home() / ".config" / "apodex-share",
    ]
    env_dir = os.environ.get("APODEX_SHARE_CONFIG_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cfg_dir in candidates:
        script = cfg_dir / "apodex_share.py"
        if not script.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("cklab_apodex_share", script)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.STATE_DIR = cfg_dir
            mod.TOKEN_FILE = cfg_dir / "token"
            mod.STATE_FILE = cfg_dir / "state.json"
            tok = mod.token_load()
            if tok:
                return mod, tok
        except Exception:
            continue
    return None


def _pick_free_port(host: str, preferred: int = 8776) -> int:
    for p in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, p))
                return int(s.getsockname()[1])
        except OSError:
            continue
    return preferred


class LiveMonitorSession:
    """Auto-opened, continuously updating monitor for a running cklab campaign.

    Starts a background localhost live server (5s `/api/snapshot` polling), attempts to
    open the desktop browser when a GUI session is present, and optionally publishes +
    updates an internal Apodex Share URL (with 15s seamless DOM auto-refresh) so remote
    and multi-agent users can click one stable link and watch every trial live.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        playbook_dir: Path | None = None,
        queue_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8776,
        enable_http: bool = True,
        enable_share: bool = True,
        open_browser: bool = True,
        share_reload_s: int = 15,
        title: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.playbook_dir = Path(playbook_dir).resolve() if playbook_dir else None
        self.queue_dir = Path(queue_dir).resolve() if queue_dir else None
        self.host = host
        self.port = port
        self.enable_http = enable_http
        self.enable_share = enable_share
        self.open_browser = open_browser
        self.share_reload_s = max(5, int(share_reload_s))
        self.title = title or f"cklab Live Monitor · {self.run_dir.name}"
        self.monitor_html_path = self.run_dir / "monitor.html"
        self.state_path = self.run_dir / "monitor_session.json"

        self.local_url: str | None = None
        self.share_id: str | None = None
        self.share_url: str | None = None
        self.browser_opened: bool = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._share_client: tuple[Any, str] | None = None
        self._final_synced: bool = False

        if self.state_path.exists():
            try:
                prev = json.loads(self.state_path.read_text(encoding="utf-8"))
                if prev.get("share_id"):
                    self.share_id = str(prev["share_id"])
                if prev.get("share_url"):
                    self.share_url = str(prev["share_url"])
            except Exception:
                pass

    def start(self) -> dict[str, Any]:
        if self.enable_http:
            self._start_http_server()
        if self.enable_share:
            self._share_client = _load_apodex_share_client()
        self.sync(final=False)
        if self.open_browser:
            target = self.local_url or self.share_url
            if target and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.uname().sysname == "Darwin"):
                try:
                    self.browser_opened = bool(webbrowser.open(target))
                except Exception:
                    self.browser_opened = False
        info = self.info()
        self._persist_state(info)
        return info

    def _start_http_server(self) -> None:
        actual_port = _pick_free_port(self.host, self.port)
        self.port = actual_port
        server = _build_monitor_http_server(
            host=self.host,
            port=actual_port,
            runs_dirs=[],
            run_dirs=[self.run_dir],
            campaign_jsons=[],
            playbook_dir=self.playbook_dir,
            queue_dir=self.queue_dir,
        )
        self._server = server
        self.local_url = f"http://{self.host}:{actual_port}"
        self._thread = threading.Thread(target=server.serve_forever, name="cklab-live-monitor", daemon=True)
        self._thread.start()

    def sync(self, *, final: bool = False) -> dict[str, Any]:
        if final:
            self._final_synced = True
        reload_s = 0 if final else self.share_reload_s
        export_static_monitor(
            out_path=self.monitor_html_path,
            run_dirs=[self.run_dir],
            playbook_dir=self.playbook_dir,
            queue_dir=self.queue_dir,
            auto_reload_s=reload_s,
        )
        if self._share_client is not None:
            mod, tok = self._share_client
            try:
                if self.share_id:
                    res = mod.act_update(
                        tok,
                        self.share_id,
                        title=self.title + ("" if final else " [LIVE]"),
                        path=str(self.monitor_html_path),
                    )
                else:
                    res = mod.act_publish(
                        tok,
                        title=self.title + ("" if final else " [LIVE]"),
                        path=str(self.monitor_html_path),
                        visibility="internal",
                        summary=f"cklab real-time Trial/Version optimization dashboard for {self.run_dir.name}",
                        tags=["cklab", "live-monitor"],
                    )
                if isinstance(res, dict):
                    self.share_id = str(res.get("id") or self.share_id or "") or None
                    self.share_url = str(res.get("url") or self.share_url or "") or None
            except Exception:
                pass
        info = self.info()
        self._persist_state(info)
        return info

    def info(self) -> dict[str, Any]:
        return {
            "local_url": self.local_url,
            "share_url": self.share_url,
            "share_id": self.share_id,
            "monitor_html": str(self.monitor_html_path),
            "browser_opened": self.browser_opened,
            "updated_at": utc_now(),
        }

    def _persist_state(self, info: dict[str, Any]) -> None:
        try:
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def stop(self) -> None:
        if not self._final_synced:
            try:
                self.sync(final=True)
            except Exception:
                pass
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def _build_monitor_http_server(
    host: str = "127.0.0.1",
    port: int = 8776,
    runs_dirs: list[Path] | None = None,
    run_dirs: list[Path] | None = None,
    campaign_jsons: list[Path] | None = None,
    playbook_dir: Path | None = None,
    queue_dir: Path | None = None,
) -> ThreadingHTTPServer:
    lock = threading.Lock()
    cache: dict[str, Any] = {"ts": 0.0, "data": None}

    def _get_snapshot(force: bool = False) -> dict[str, Any]:
        with lock:
            if force or cache["data"] is None or (time.monotonic() - cache["ts"] > 2.0):
                cache["data"] = collect_monitor_snapshot(
                    runs_dirs=runs_dirs,
                    run_dirs=run_dirs,
                    campaign_jsons=campaign_jsons,
                    playbook_dir=playbook_dir,
                    queue_dir=queue_dir,
                    include_sources=False,
                )
                cache["ts"] = time.monotonic()
            return cache["data"]

    # Build lookup map for on-demand source/diff fetching
    def _find_run_dir(run_id: str) -> Path | None:
        for r in run_dirs or []:
            p = Path(r).resolve()
            if (p / "ledger.jsonl").exists() and (p.name == run_id or RunArchive(p).get_run_meta().get("run_id") == run_id):
                return p
        for root in runs_dirs or []:
            rp = Path(root).resolve()
            cand = rp / run_id
            if cand.is_dir() and (cand / "ledger.jsonl").exists():
                return cand
        return None

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str = "application/json; charset=utf-8", status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            req_host = self.headers.get("Host", "").split(":")[0]
            if req_host not in ("127.0.0.1", "localhost", ""):
                self._send(b'{"error":"localhost required"}', status=403)
                return
            url = urlsplit(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    snap = _get_snapshot()
                    body = render_monitor_html(snap, live_mode=True).encode("utf-8")
                    self._send(body, "text/html; charset=utf-8")
                elif url.path == "/api/snapshot":
                    snap = _get_snapshot(force=True)
                    self._send(json.dumps(snap, ensure_ascii=False).encode("utf-8"))
                elif url.path == "/api/node-code":
                    qs = parse_qs(url.query)
                    run_id = (qs.get("run") or [""])[0]
                    node_id = (qs.get("node") or [""])[0]
                    rdir = _find_run_dir(run_id)
                    if rdir is None:
                        self._send(b'{"error":"run not found"}', status=404)
                        return
                    arc = RunArchive(rdir)
                    # Resolve version_xxx -> sealed source and underlying trial
                    trows = arc.query_readonly("SELECT trial_id, source_parent_id, source_path FROM trials WHERE trial_id = ?", (node_id,))
                    if trows:
                        src_path = Path(trows[0]["source_path"])
                        pid = trows[0]["source_parent_id"]
                    else:
                        rrows = arc.query_readonly("SELECT trial_id, sealed_source_path, release_comparison_parent_id FROM releases WHERE version_id = ?", (node_id,))
                        if not rrows:
                            self._send(b'{"error":"node not found"}', status=404)
                            return
                        src_path = Path(rrows[0]["sealed_source_path"])
                        pid = rrows[0]["release_comparison_parent_id"]
                    code = _safe_read_text(src_path)
                    diff = ""
                    if pid:
                        prow = arc.query_readonly("SELECT source_path FROM trials WHERE trial_id = ?", (pid,))
                        if not prow:
                            prow = arc.query_readonly("SELECT sealed_source_path AS source_path FROM releases WHERE version_id = ?", (pid,))
                        if prow:
                            pcode = _safe_read_text(Path(prow[0]["source_path"]))
                            diff = _compute_unified_diff(pcode, code, pid, node_id)
                    self._send(json.dumps({"node_id": node_id, "parent_id": pid, "source_code": code, "diff_from_parent": diff}, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(b'{"error":"not found"}', status=404)
            except Exception as exc:
                self._send(json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), status=500)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)


def serve_monitor(
    host: str = "127.0.0.1",
    port: int = 8776,
    runs_dirs: list[Path] | None = None,
    run_dirs: list[Path] | None = None,
    campaign_jsons: list[Path] | None = None,
    playbook_dir: Path | None = None,
    queue_dir: Path | None = None,
) -> None:
    """Start a localhost-only read-only live monitoring dashboard server."""
    server = _build_monitor_http_server(
        host=host,
        port=port,
        runs_dirs=runs_dirs,
        run_dirs=run_dirs,
        campaign_jsons=campaign_jsons,
        playbook_dir=playbook_dir,
        queue_dir=queue_dir,
    )
    print(f"[cklab-monitor] Live read-only dashboard at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
