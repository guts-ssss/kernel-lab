"""Append-only ledger + atomic read-only SQLite lineage archive.

Combines CompoundingKernel's external archive (Appendix D) with kernel-lab's
immutable snapshots, canonical trial_001/version_001/exec_001 naming, and
explicit three-role comparisons (source_parent, release_comparison_parent,
fixed_starting_baseline).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .models import (
    TaskContract,
    canonical_code_hash,
    dump_json,
    effective_python_ast_hash,
    format_id,
    load_json,
    sha256_text,
    utc_now,
    validate_exec_id,
    validate_trial_id,
    validate_version_id,
)

SCHEMA_SQL = """
PRAGMA journal_mode=OFF;
PRAGMA synchronous=OFF;

CREATE TABLE run_meta (
    run_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    name TEXT NOT NULL,
    operator_family TEXT NOT NULL,
    hardware_target TEXT NOT NULL,
    dtype TEXT NOT NULL,
    playbook_mode TEXT NOT NULL,
    fixed_baseline_id TEXT NOT NULL,
    contract_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE trials (
    trial_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    is_baseline INTEGER NOT NULL DEFAULT 0,
    source_parent_id TEXT,
    release_comparison_parent_id TEXT,
    fixed_baseline_id TEXT NOT NULL,
    donor_ids_json TEXT NOT NULL,
    cited_card_ids_json TEXT NOT NULL,
    direction TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    mechanism_tags_json TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    ast_sha256 TEXT NOT NULL,
    code_dedup_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE executions (
    exec_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    correct INTEGER NOT NULL,
    robust_verdict TEXT NOT NULL,
    anti_cheat_pass INTEGER NOT NULL,
    numerical_gate_verdict TEXT NOT NULL,
    geomean_speedup_vs_baseline REAL,
    geomean_speedup_vs_release_parent REAL,
    geomean_speedup_vs_source_parent REAL,
    median_latency_ms REAL,
    baseline_median_latency_ms REAL,
    peak_memory_mb REAL,
    baseline_peak_memory_mb REAL,
    max_abs_error REAL,
    max_rel_error REAL,
    max_abs_mean_drift REAL,
    failure_category TEXT,
    failure_summary TEXT,
    gpu_name TEXT,
    wall_time_s REAL,
    compile_time_s REAL,
    gpu_lock_time_s REAL,
    max_n_regs INTEGER,
    max_n_spills INTEGER,
    max_shared_bytes INTEGER,
    mean_hbm_util_pct REAL,
    sm_clock_min_mhz INTEGER,
    sm_clock_max_mhz INTEGER,
    sm_clock_throttled INTEGER NOT NULL DEFAULT 0,
    result_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (trial_id) REFERENCES trials(trial_id)
);

CREATE TABLE workload_evals (
    exec_id TEXT NOT NULL,
    trial_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    candidate_ms REAL,
    baseline_ms REAL,
    speedup_vs_baseline REAL,
    candidate_peak_mb REAL,
    baseline_peak_mb REAL,
    max_abs_error REAL,
    max_rel_error REAL,
    signed_mean_drift REAL,
    correct INTEGER NOT NULL,
    regime TEXT,
    hbm_floor_ms REAL,
    achieved_tb_s REAL,
    hbm_util_pct REAL,
    raw_samples_json TEXT NOT NULL,
    PRIMARY KEY (exec_id, case_id),
    FOREIGN KEY (exec_id) REFERENCES executions(exec_id)
);

CREATE TABLE robustness_checks (
    exec_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    cases_passed INTEGER NOT NULL,
    cases_total INTEGER NOT NULL,
    max_abs_error REAL,
    max_rel_error REAL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (trial_id) REFERENCES trials(trial_id)
);

CREATE TABLE releases (
    version_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    exec_id TEXT NOT NULL,
    source_parent_id TEXT,
    release_comparison_parent_id TEXT,
    fixed_baseline_id TEXT NOT NULL,
    state TEXT NOT NULL,
    sealed_source_path TEXT NOT NULL,
    sealed_source_sha256 TEXT NOT NULL,
    speedup_vs_baseline REAL,
    speedup_vs_release_parent REAL,
    mechanism_summary TEXT NOT NULL,
    activation_receipt_path TEXT,
    invalidated INTEGER NOT NULL DEFAULT 0,
    invalidation_reason TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (trial_id) REFERENCES trials(trial_id)
);

CREATE TABLE traces (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    trial_id TEXT,
    action TEXT NOT NULL,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIEW v_scored_trials AS
SELECT
    t.trial_id,
    t.is_baseline,
    t.source_parent_id,
    t.release_comparison_parent_id,
    t.fixed_baseline_id,
    t.direction,
    t.hypothesis,
    t.mechanism_tags_json,
    t.cited_card_ids_json,
    t.source_path,
    t.source_sha256,
    t.state,
    e.exec_id,
    e.status AS exec_status,
    e.correct,
    e.robust_verdict,
    e.anti_cheat_pass,
    e.numerical_gate_verdict,
    e.geomean_speedup_vs_baseline,
    e.geomean_speedup_vs_release_parent,
    e.median_latency_ms,
    e.peak_memory_mb,
    e.max_abs_error,
    e.max_rel_error,
    e.max_abs_mean_drift,
    e.failure_category,
    e.failure_summary,
    e.compile_time_s,
    e.gpu_lock_time_s,
    e.max_n_regs,
    e.max_n_spills,
    e.max_shared_bytes,
    e.mean_hbm_util_pct,
    e.sm_clock_min_mhz,
    e.sm_clock_max_mhz,
    e.sm_clock_throttled,
    (SELECT COUNT(*) FROM trials c WHERE c.source_parent_id = t.trial_id) AS child_count,
    (SELECT MAX(e2.geomean_speedup_vs_baseline)
     FROM trials c2
     JOIN executions e2 ON e2.trial_id = c2.trial_id AND e2.correct = 1 AND e2.anti_cheat_pass = 1
     WHERE c2.source_parent_id = t.trial_id) AS best_child_speedup
FROM trials t
LEFT JOIN executions e ON e.exec_id = (
    SELECT e_sub.exec_id
    FROM executions e_sub
    WHERE e_sub.trial_id = t.trial_id
    ORDER BY e_sub.created_at DESC, e_sub.exec_id DESC
    LIMIT 1
);

CREATE VIEW v_best_correct AS
SELECT *
FROM v_scored_trials
WHERE correct = 1
  AND anti_cheat_pass = 1
  AND robust_verdict != 'NOT_ROBUST'
  AND geomean_speedup_vs_baseline IS NOT NULL
ORDER BY geomean_speedup_vs_baseline DESC;
"""

ALLOWED_SQL_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    if action in ALLOWED_SQL_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class RunArchive:
    """Manages one optimization run's immutable snapshots, ledger, and read-only SQL DB."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.ledger_path = self.run_dir / "ledger.jsonl"
        self.db_path = self.run_dir / "archive.sqlite"
        self.contract_path = self.run_dir / "contract.json"
        self.lock_path = self.run_dir / ".ledger.lock"
        self.continuation_path = self.run_dir / "CONTINUATION.md"
        self.default_entry_path = self.run_dir / "ACTIVE_ENTRY.json"
        self.candidates_dir = self.run_dir / "candidates"
        self.executions_dir = self.run_dir / "executions"
        self.releases_dir = self.run_dir / "releases"
        self.baseline_dir = self.run_dir / "baseline"

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _append_event(self, event: dict[str, Any]) -> None:
        event = dict(event)
        event.setdefault("created_at", utc_now())
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def iter_events(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if raw:
                    events.append(json.loads(raw))
        return events

    @classmethod
    def init_run(
        cls,
        run_dir: Path,
        run_id: str,
        contract: TaskContract,
        baseline_code: str,
        playbook_mode: str = "off",
    ) -> "RunArchive":
        archive = cls(run_dir)
        with archive._write_lock():
            if archive.ledger_path.exists():
                raise FileExistsError(f"Run already initialized at {archive.run_dir}")
            for d in (
                archive.candidates_dir,
                archive.executions_dir,
                archive.releases_dir,
                archive.baseline_dir,
            ):
                d.mkdir(parents=True, exist_ok=True)

            baseline_src = archive.baseline_dir / "source.py"
            baseline_src.write_text(baseline_code, encoding="utf-8")
            dump_json(archive.contract_path, contract.to_dict())

            fixed_baseline_id = "baseline"
            archive._append_event(
                {
                    "event_type": "run_init",
                    "run_id": run_id,
                    "task_id": contract.task_id,
                    "name": contract.name,
                    "operator_family": contract.operator_family,
                    "hardware_target": contract.hardware_target,
                    "dtype": contract.dtype,
                    "playbook_mode": playbook_mode,
                    "fixed_baseline_id": fixed_baseline_id,
                    "contract": contract.to_dict(),
                }
            )
            archive._append_event(
                {
                    "event_type": "trial_registered",
                    "run_id": run_id,
                    "trial_id": fixed_baseline_id,
                    "is_baseline": True,
                    "source_parent_id": None,
                    "release_comparison_parent_id": None,
                    "fixed_baseline_id": fixed_baseline_id,
                    "donor_ids": [],
                    "cited_card_ids": [],
                    "direction": "fixed_starting_baseline",
                    "hypothesis": "Frozen unmodified starting implementation.",
                    "mechanism_tags": ["baseline"],
                    "source_path": str(baseline_src),
                    "source_sha256": sha256_text(baseline_code),
                    "ast_sha256": effective_python_ast_hash(baseline_code),
                    "code_dedup_hash": canonical_code_hash(baseline_code),
                    "state": "untested",
                }
            )
            dump_json(
                archive.default_entry_path,
                {
                    "active_id": fixed_baseline_id,
                    "active_version_id": None,
                    "source_path": str(baseline_src),
                    "source_sha256": sha256_text(baseline_code),
                    "updated_at": utc_now(),
                },
            )
            archive.rebuild_db_unlocked()
            archive.write_continuation_unlocked()
        return archive

    def load_contract(self) -> TaskContract:
        return TaskContract.from_dict(load_json(self.contract_path))

    def _next_index_unlocked(self, event_type: str, field_name: str, prefix: str) -> int:
        mx = 0
        for ev in self.iter_events():
            if ev.get("event_type") == event_type:
                val = str(ev.get(field_name, ""))
                if val.startswith(prefix + "_"):
                    try:
                        mx = max(mx, int(val.split("_", 1)[1]))
                    except ValueError:
                        pass
        return mx + 1

    def get_run_meta(self) -> dict[str, Any]:
        rows = self.query_readonly("SELECT * FROM run_meta LIMIT 1")
        if not rows:
            raise RuntimeError(f"Missing run_meta in {self.run_dir}")
        return rows[0]

    def get_current_release_parent(self) -> str:
        rows = self.query_readonly(
            "SELECT version_id FROM releases WHERE state = 'released' AND invalidated = 0 "
            "ORDER BY created_at DESC, version_id DESC LIMIT 1"
        )
        if rows:
            return str(rows[0]["version_id"])
        return "baseline"

    def find_duplicate_code_trial(self, code: str) -> dict[str, Any] | None:
        dedup = canonical_code_hash(code)
        rows = self.query_readonly(
            "SELECT trial_id, source_path, state, exec_id, correct, geomean_speedup_vs_baseline "
            "FROM v_scored_trials WHERE trial_id IN ("
            "SELECT trial_id FROM trials WHERE code_dedup_hash = ?"
            ") LIMIT 1",
            (dedup,),
        )
        return rows[0] if rows else None

    def register_trial(
        self,
        code: str,
        source_parent_id: str | None,
        direction: str,
        hypothesis: str,
        mechanism_tags: list[str] | None = None,
        donor_ids: list[str] | None = None,
        cited_card_ids: list[str] | None = None,
        trial_id: str | None = None,
    ) -> dict[str, Any]:
        """Write candidate source first, then append ledger row (crash-safe)."""
        with self._write_lock():
            meta = self._read_meta_from_ledger()
            run_id = meta["run_id"]
            release_parent = self._current_release_parent_from_ledger()
            if trial_id is None:
                idx = self._next_index_unlocked("trial_registered", "trial_id", "trial")
                trial_id = format_id("trial", idx)
            validate_trial_id(trial_id)

            tdir = self.candidates_dir / trial_id
            if tdir.exists():
                raise FileExistsError(f"Trial directory already exists: {tdir}")
            tdir.mkdir(parents=True, exist_ok=False)
            src_path = tdir / "source.py"
            src_path.write_text(code, encoding="utf-8")

            rec = {
                "event_type": "trial_registered",
                "run_id": run_id,
                "trial_id": trial_id,
                "is_baseline": False,
                "source_parent_id": source_parent_id,
                "release_comparison_parent_id": release_parent,
                "fixed_baseline_id": "baseline",
                "donor_ids": list(donor_ids or []),
                "cited_card_ids": list(cited_card_ids or []),
                "direction": direction,
                "hypothesis": hypothesis,
                "mechanism_tags": list(mechanism_tags or []),
                "source_path": str(src_path),
                "source_sha256": sha256_text(code),
                "ast_sha256": effective_python_ast_hash(code),
                "code_dedup_hash": canonical_code_hash(code),
                "state": "untested",
            }
            dump_json(tdir / "trial.json", rec)
            self._append_event(rec)
            self.rebuild_db_unlocked()
            self.write_continuation_unlocked()
            return rec

    def update_trial_source(self, trial_id: str, new_code: str, reason: str = "compile_self_repair") -> dict[str, Any]:
        """Atomically update a pre-execution trial's source after compile self-repair and sync its ledger hashes."""
        validate_trial_id(trial_id)
        with self._write_lock():
            tdir = self.candidates_dir / trial_id
            src_path = tdir / "source.py"
            if not src_path.exists():
                raise FileNotFoundError(f"Trial source not found: {src_path}")
            src_path.write_text(new_code, encoding="utf-8")
            new_sha = sha256_text(new_code)
            new_ast = effective_python_ast_hash(new_code)
            new_dedup = canonical_code_hash(new_code)
            trial_json_path = tdir / "trial.json"
            if trial_json_path.exists():
                tmeta = load_json(trial_json_path)
                tmeta["source_sha256"] = new_sha
                tmeta["ast_sha256"] = new_ast
                tmeta["code_dedup_hash"] = new_dedup
                tmeta["repaired_reason"] = reason
                dump_json(trial_json_path, tmeta)
            ev = {
                "event_type": "trial_source_updated",
                "trial_id": trial_id,
                "reason": reason,
                "source_path": str(src_path),
                "source_sha256": new_sha,
                "ast_sha256": new_ast,
                "code_dedup_hash": new_dedup,
            }
            self._append_event(ev)
            self.rebuild_db_unlocked()
            self.write_continuation_unlocked()
            return ev

    def record_execution(
        self,
        trial_id: str,
        eval_payload: dict[str, Any],
        stage: str = "screen",
        exec_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist raw evaluation output first, then append execution ledger event."""
        with self._write_lock():
            meta = self._read_meta_from_ledger()
            run_id = meta["run_id"]
            if exec_id is None:
                idx = self._next_index_unlocked("execution_recorded", "exec_id", "exec")
                exec_id = format_id("exec", idx)
            validate_exec_id(exec_id)

            edir = self.executions_dir / exec_id
            edir.mkdir(parents=True, exist_ok=True)
            result_path = edir / "result.json"
            dump_json(result_path, eval_payload)

            correct = bool(eval_payload.get("correct", False))
            anti_cheat = bool(eval_payload.get("anti_cheat_pass", False))
            robust_verdict = str(eval_payload.get("robust_verdict", "UNCHECKED"))
            num_verdict = str(eval_payload.get("numerical_gate_verdict", "UNCHECKED"))
            new_state = "screen-passed" if (correct and anti_cheat and robust_verdict != "NOT_ROBUST") else "screen-failed"
            if stage == "qualification" and new_state == "screen-passed" and num_verdict in ("PASS", "WARN_SCOPED"):
                new_state = "qualified"

            comp_res = eval_payload.get("compile_resources") or {}
            clk_sum = eval_payload.get("clock_summary") or {}
            ev = {
                "event_type": "execution_recorded",
                "exec_id": exec_id,
                "trial_id": trial_id,
                "run_id": run_id,
                "stage": stage,
                "status": str(eval_payload.get("status", "ok" if correct else "failed")),
                "correct": correct,
                "robust_verdict": robust_verdict,
                "anti_cheat_pass": anti_cheat,
                "numerical_gate_verdict": num_verdict,
                "geomean_speedup_vs_baseline": eval_payload.get("geomean_speedup_vs_baseline"),
                "geomean_speedup_vs_release_parent": eval_payload.get("geomean_speedup_vs_release_parent"),
                "geomean_speedup_vs_source_parent": eval_payload.get("geomean_speedup_vs_source_parent"),
                "median_latency_ms": eval_payload.get("median_latency_ms"),
                "baseline_median_latency_ms": eval_payload.get("baseline_median_latency_ms"),
                "peak_memory_mb": eval_payload.get("peak_memory_mb"),
                "baseline_peak_memory_mb": eval_payload.get("baseline_peak_memory_mb"),
                "max_abs_error": eval_payload.get("max_abs_error"),
                "max_rel_error": eval_payload.get("max_rel_error"),
                "max_abs_mean_drift": eval_payload.get("max_abs_mean_drift"),
                "failure_category": eval_payload.get("failure_category"),
                "failure_summary": eval_payload.get("failure_summary"),
                "gpu_name": eval_payload.get("gpu_name"),
                "wall_time_s": eval_payload.get("wall_time_s"),
                "compile_time_s": eval_payload.get("compile_time_s"),
                "gpu_lock_time_s": eval_payload.get("gpu_lock_time_s"),
                "max_n_regs": comp_res.get("max_n_regs"),
                "max_n_spills": comp_res.get("max_n_spills"),
                "max_shared_bytes": comp_res.get("max_shared_bytes"),
                "mean_hbm_util_pct": eval_payload.get("mean_hbm_util_pct"),
                "sm_clock_min_mhz": clk_sum.get("min_mhz"),
                "sm_clock_max_mhz": clk_sum.get("max_mhz"),
                "sm_clock_throttled": bool(clk_sum.get("throttled_warn", False)),
                "result_path": str(result_path),
                "workloads": eval_payload.get("workloads", []),
                "robustness": eval_payload.get("robustness"),
                "new_trial_state": new_state,
            }
            self._append_event(ev)
            self.rebuild_db_unlocked()
            self.write_continuation_unlocked()
            return ev

    def record_trace(
        self,
        role: str,
        action: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        trial_id: str | None = None,
    ) -> None:
        with self._write_lock():
            self._append_event(
                {
                    "event_type": "trace",
                    "role": role,
                    "trial_id": trial_id,
                    "action": action,
                    "summary": summary,
                    "payload": payload or {},
                }
            )
            self.rebuild_db_unlocked()

    def allocate_version_id(self) -> str:
        with self._write_lock():
            idx = self._next_index_unlocked("release_event", "version_id", "version")
            return format_id("version", idx)

    def append_release_event(self, payload: dict[str, Any]) -> None:
        validate_version_id(payload["version_id"])
        with self._write_lock():
            ev = dict(payload)
            ev["event_type"] = "release_event"
            self._append_event(ev)
            self.rebuild_db_unlocked()
            self.write_continuation_unlocked()

    def _read_meta_from_ledger(self) -> dict[str, Any]:
        for ev in self.iter_events():
            if ev.get("event_type") == "run_init":
                return ev
        raise RuntimeError(f"No run_init event in {self.ledger_path}")

    def _current_release_parent_from_ledger(self) -> str:
        latest_state: dict[str, dict[str, Any]] = {}
        for ev in self.iter_events():
            if ev.get("event_type") == "release_event":
                vid = ev["version_id"]
                cur = latest_state.get(vid, {})
                cur.update(ev)
                latest_state[vid] = cur
        released = [
            v for v in latest_state.values()
            if v.get("state") == "released" and not v.get("invalidated", False)
        ]
        if not released:
            return "baseline"
        released.sort(key=lambda r: (r.get("created_at", ""), r["version_id"]))
        return str(released[-1]["version_id"])

    def rebuild_db(self) -> None:
        with self._write_lock():
            self.rebuild_db_unlocked()

    def rebuild_db_unlocked(self) -> None:
        """Atomically rebuild SQLite snapshot from append-only ledger."""
        tmp_db = self.run_dir / f".archive.{os.getpid()}.sqlite.tmp"
        if tmp_db.exists():
            tmp_db.unlink()
        conn = sqlite3.connect(str(tmp_db))
        try:
            conn.executescript(SCHEMA_SQL)
            events = self.iter_events()
            for ev in events:
                et = ev.get("event_type")
                if et == "run_init":
                    conn.execute(
                        "INSERT INTO run_meta VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            ev["run_id"],
                            ev["task_id"],
                            ev["name"],
                            ev["operator_family"],
                            ev["hardware_target"],
                            ev["dtype"],
                            ev.get("playbook_mode", "off"),
                            ev.get("fixed_baseline_id", "baseline"),
                            json.dumps(ev.get("contract", {}), ensure_ascii=False),
                            ev["created_at"],
                        ),
                    )
                elif et == "trial_registered":
                    conn.execute(
                        "INSERT OR REPLACE INTO trials VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            ev["trial_id"],
                            ev["run_id"],
                            1 if ev.get("is_baseline") else 0,
                            ev.get("source_parent_id"),
                            ev.get("release_comparison_parent_id"),
                            ev.get("fixed_baseline_id", "baseline"),
                            json.dumps(ev.get("donor_ids", []), ensure_ascii=False),
                            json.dumps(ev.get("cited_card_ids", []), ensure_ascii=False),
                            ev.get("direction", ""),
                            ev.get("hypothesis", ""),
                            json.dumps(ev.get("mechanism_tags", []), ensure_ascii=False),
                            ev["source_path"],
                            ev["source_sha256"],
                            ev["ast_sha256"],
                            ev["code_dedup_hash"],
                            ev.get("state", "untested"),
                            ev["created_at"],
                        ),
                    )
                elif et == "trial_source_updated":
                    conn.execute(
                        "UPDATE trials SET source_sha256 = ?, ast_sha256 = ?, code_dedup_hash = ? WHERE trial_id = ?",
                        (
                            ev["source_sha256"],
                            ev["ast_sha256"],
                            ev["code_dedup_hash"],
                            ev["trial_id"],
                        ),
                    )
                elif et == "execution_recorded":
                    conn.execute(
                        "INSERT OR REPLACE INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            ev["exec_id"],
                            ev["trial_id"],
                            ev["run_id"],
                            ev.get("stage", "screen"),
                            ev.get("status", "unknown"),
                            1 if ev.get("correct") else 0,
                            ev.get("robust_verdict", "UNCHECKED"),
                            1 if ev.get("anti_cheat_pass") else 0,
                            ev.get("numerical_gate_verdict", "UNCHECKED"),
                            ev.get("geomean_speedup_vs_baseline"),
                            ev.get("geomean_speedup_vs_release_parent"),
                            ev.get("geomean_speedup_vs_source_parent"),
                            ev.get("median_latency_ms"),
                            ev.get("baseline_median_latency_ms"),
                            ev.get("peak_memory_mb"),
                            ev.get("baseline_peak_memory_mb"),
                            ev.get("max_abs_error"),
                            ev.get("max_rel_error"),
                            ev.get("max_abs_mean_drift"),
                            ev.get("failure_category"),
                            ev.get("failure_summary"),
                            ev.get("gpu_name"),
                            ev.get("wall_time_s"),
                            ev.get("compile_time_s"),
                            ev.get("gpu_lock_time_s"),
                            ev.get("max_n_regs"),
                            ev.get("max_n_spills"),
                            ev.get("max_shared_bytes"),
                            ev.get("mean_hbm_util_pct"),
                            ev.get("sm_clock_min_mhz"),
                            ev.get("sm_clock_max_mhz"),
                            1 if ev.get("sm_clock_throttled") else 0,
                            ev["result_path"],
                            ev["created_at"],
                        ),
                    )
                    for w in ev.get("workloads", []):
                        rf = w.get("roofline") or {}
                        conn.execute(
                            "INSERT OR REPLACE INTO workload_evals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                ev["exec_id"],
                                ev["trial_id"],
                                str(w["case_id"]),
                                w.get("candidate_ms"),
                                w.get("baseline_ms"),
                                w.get("speedup_vs_baseline"),
                                w.get("candidate_peak_mb"),
                                w.get("baseline_peak_mb"),
                                w.get("max_abs_error"),
                                w.get("max_rel_error"),
                                w.get("signed_mean_drift"),
                                1 if w.get("correct") else 0,
                                rf.get("regime"),
                                rf.get("hbm_floor_ms"),
                                rf.get("achieved_tb_s"),
                                rf.get("hbm_util_pct"),
                                json.dumps(w.get("raw_samples", [])),
                            ),
                        )
                    rob = ev.get("robustness")
                    if isinstance(rob, dict):
                        conn.execute(
                            "INSERT OR REPLACE INTO robustness_checks VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                ev["exec_id"],
                                ev["trial_id"],
                                str(rob.get("verdict", "UNCHECKED")),
                                int(rob.get("cases_passed", 0)),
                                int(rob.get("cases_total", 0)),
                                rob.get("max_abs_error"),
                                rob.get("max_rel_error"),
                                json.dumps(rob, ensure_ascii=False),
                                ev["created_at"],
                            ),
                        )
                    new_state = ev.get("new_trial_state")
                    if new_state:
                        conn.execute(
                            "UPDATE trials SET state = ? WHERE trial_id = ? AND state NOT IN ('sealed', 'activation-pending', 'released')",
                            (new_state, ev["trial_id"]),
                        )
                elif et == "release_event":
                    existing = conn.execute(
                        "SELECT version_id FROM releases WHERE version_id = ?",
                        (ev["version_id"],),
                    ).fetchone()
                    if existing is None:
                        conn.execute(
                            "INSERT INTO releases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                ev["version_id"],
                                ev["trial_id"],
                                ev["exec_id"],
                                ev.get("source_parent_id"),
                                ev.get("release_comparison_parent_id"),
                                ev.get("fixed_baseline_id", "baseline"),
                                ev["state"],
                                ev["sealed_source_path"],
                                ev["sealed_source_sha256"],
                                ev.get("speedup_vs_baseline"),
                                ev.get("speedup_vs_release_parent"),
                                ev.get("mechanism_summary", ""),
                                ev.get("activation_receipt_path"),
                                1 if ev.get("invalidated") else 0,
                                ev.get("invalidation_reason"),
                                ev["created_at"],
                            ),
                        )
                    else:
                        conn.execute(
                            "UPDATE releases SET state = ?, activation_receipt_path = COALESCE(?, activation_receipt_path), "
                            "invalidated = CASE WHEN ? = 1 THEN 1 ELSE invalidated END, "
                            "invalidation_reason = COALESCE(?, invalidation_reason) WHERE version_id = ?",
                            (
                                ev["state"],
                                ev.get("activation_receipt_path"),
                                1 if ev.get("invalidated") else 0,
                                ev.get("invalidation_reason"),
                                ev["version_id"],
                            ),
                        )
                    if ev["state"] in ("sealed", "activation-pending", "released", "invalidated"):
                        conn.execute(
                            "UPDATE trials SET state = ? WHERE trial_id = ?",
                            (ev["state"], ev["trial_id"]),
                        )
                elif et == "trace":
                    conn.execute(
                        "INSERT INTO traces (role, trial_id, action, summary, payload_json, created_at) VALUES (?,?,?,?,?,?)",
                        (
                            ev["role"],
                            ev.get("trial_id"),
                            ev["action"],
                            ev["summary"],
                            json.dumps(ev.get("payload", {}), ensure_ascii=False),
                            ev["created_at"],
                        ),
                    )
            conn.commit()
        finally:
            conn.close()
        tmp_db.replace(self.db_path)

    def query_readonly(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SQL query enforced by both URI mode=ro and SQLite authorizer."""
        if not self.db_path.exists():
            self.rebuild_db()
        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(_readonly_authorizer)
        try:
            cur = conn.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def write_continuation_unlocked(self) -> None:
        if not self.db_path.exists():
            return
        meta_rows = self.query_readonly("SELECT * FROM run_meta LIMIT 1")
        if not meta_rows:
            return
        meta = meta_rows[0]
        trials = self.query_readonly(
            "SELECT trial_id, source_parent_id, state, correct, robust_verdict, "
            "geomean_speedup_vs_baseline, median_latency_ms, peak_memory_mb, direction, failure_category "
            "FROM v_scored_trials ORDER BY trial_id ASC"
        )
        releases = self.query_readonly(
            "SELECT version_id, trial_id, state, speedup_vs_baseline, speedup_vs_release_parent, invalidated "
            "FROM releases ORDER BY version_id ASC"
        )
        best = self.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
        best_row = best[0] if best else None
        active_entry = load_json(self.default_entry_path) if self.default_entry_path.exists() else {}
        eligible_releases = [r for r in releases if r["state"] == "released" and not r["invalidated"]]
        non_base_trials = [t for t in trials if t["trial_id"] != "baseline"]
        correct_trials = [t for t in non_base_trials if t["correct"] == 1]

        lines = [
            f"# Continuation Record — {meta['run_id']}",
            "",
            f"- Task: `{meta['task_id']}` ({meta['name']}, family=`{meta['operator_family']}`, hw=`{meta['hardware_target']}`, dtype=`{meta['dtype']}`)",
            f"- Playbook mode: `{meta['playbook_mode']}`",
            f"- Fixed starting baseline: `{meta['fixed_baseline_id']}`",
            f"- Current release comparison parent: `{eligible_releases[-1]['version_id'] if eligible_releases else 'baseline'}`",
            f"- Active default entry: `{active_entry.get('active_id', 'baseline')}` (`{active_entry.get('source_path', '')}`)",
            f"- Progress: {len(eligible_releases)} eligible releases | {len(non_base_trials)} trials ({len(correct_trials)} correct)",
        ]
        if best_row:
            spd = best_row.get("geomean_speedup_vs_baseline")
            lat = best_row.get("median_latency_ms")
            lines.append(
                f"- Best valid candidate: `{best_row['trial_id']}` "
                f"(speedup={spd:.3f}x vs baseline, median={lat:.3f} ms, robust={best_row['robust_verdict']})"
                if spd is not None and lat is not None
                else f"- Best valid candidate: `{best_row['trial_id']}`"
            )
        lines += [
            "",
            "## Recent Trials",
            "",
            "| Trial | Source Parent | State | Correct | Robust | Speedup vs Baseline | Latency (ms) | Direction |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
        for t in trials[-15:]:
            spd_s = f"{t['geomean_speedup_vs_baseline']:.3f}x" if t["geomean_speedup_vs_baseline"] is not None else "-"
            lat_s = f"{t['median_latency_ms']:.3f}" if t["median_latency_ms"] is not None else "-"
            lines.append(
                f"| `{t['trial_id']}` | `{t['source_parent_id'] or '-'}` | `{t['state']}` | "
                f"{t['correct']} | `{t['robust_verdict'] or '-'}` | {spd_s} | {lat_s} | "
                f"{str(t['direction'] or '')[:70]} |"
            )
        if releases:
            lines += ["", "## Releases", ""]
            for r in releases:
                lines.append(
                    f"- `{r['version_id']}` ({r['trial_id']}): state=`{r['state']}`, "
                    f"speedup_vs_baseline={r['speedup_vs_baseline']}, invalidated={bool(r['invalidated'])}"
                )
        self.continuation_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
