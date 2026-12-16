"""Executable release checker and 4-stage seal/activation protocol (kernel-lab).

Mechanically verifies every release qualification condition directly from raw
evidence files rather than trusting summary flags:
  1. Canonical naming & untouched fixed baseline
  2. Effective implementation change (AST diff vs release parent & prior releases)
  3. Evidence binding (source SHA-256, case inventory, finite raw samples)
  4. Recomputed budgets vs both release_comparison_parent and fixed_starting_baseline
  5. Four-stage seal -> activation-pending -> fresh-process entry check -> released
"""
from __future__ import annotations

import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .archive import RunArchive
from .models import (
    TRIAL_ID_RE,
    VERSION_ID_RE,
    dump_json,
    effective_python_ast_hash,
    load_json,
    sha256_file,
    utc_now,
)

EntryProbeCallable = Callable[[Path, Path, str, str], dict[str, Any]]


def _recompute_geomean_from_raw(workloads: list[dict[str, Any]]) -> tuple[float, list[str]]:
    errors: list[str] = []
    ratios: list[float] = []
    for w in workloads:
        cid = w.get("case_id")
        raw = w.get("raw_samples") or {}
        cand_s = raw.get("candidate_ms") or []
        base_s = raw.get("baseline_ms") or []
        if not cand_s or not base_s:
            errors.append(f"missing_raw_samples:{cid}")
            continue
        if any(not math.isfinite(x) or x <= 0 for x in cand_s + base_s):
            errors.append(f"nonfinite_or_nonpositive_sample:{cid}")
            continue
        c_med = statistics.median(cand_s)
        b_med = statistics.median(base_s)
        ratios.append(b_med / c_med)
    if not ratios or errors:
        return 0.0, errors
    return math.exp(sum(math.log(x) for x in ratios) / len(ratios)), []


def check_candidate_for_release(
    archive: RunArchive,
    trial_id: str,
    exec_id: str | None = None,
) -> dict[str, Any]:
    """Pre-activation mechanical verification of a candidate trial."""
    reasons: list[str] = []
    contract = archive.load_contract()
    budget = contract.budget

    if trial_id == "baseline" or not TRIAL_ID_RE.match(trial_id):
        reasons.append(f"invalid_or_baseline_trial_id:{trial_id}")
        return {"ok": False, "reasons": reasons}

    trial_rows = archive.query_readonly("SELECT * FROM trials WHERE trial_id = ?", (trial_id,))
    if not trial_rows:
        return {"ok": False, "reasons": [f"trial_not_found:{trial_id}"]}
    trial = trial_rows[0]

    # Baseline integrity check
    base_rows = archive.query_readonly("SELECT * FROM trials WHERE trial_id = 'baseline'")
    if not base_rows:
        reasons.append("missing_fixed_baseline")
        return {"ok": False, "reasons": reasons}
    base_row = base_rows[0]
    base_path = Path(base_row["source_path"])
    if not base_path.exists() or sha256_file(base_path) != base_row["source_sha256"]:
        reasons.append("fixed_baseline_tampered_or_missing")

    # Candidate source integrity check
    cand_path = Path(trial["source_path"])
    if not cand_path.exists():
        reasons.append(f"candidate_source_missing:{cand_path}")
        return {"ok": False, "reasons": reasons}
    actual_sha = sha256_file(cand_path)
    if actual_sha != trial["source_sha256"]:
        reasons.append("candidate_source_sha_mismatch")

    # Effective implementation change vs release comparison parent & prior releases
    rel_parent_id = archive.get_current_release_parent()
    if rel_parent_id == "baseline":
        rel_parent_ast = base_row["ast_sha256"]
    else:
        rrows = archive.query_readonly(
            "SELECT t.ast_sha256 FROM releases r JOIN trials t ON t.trial_id = r.trial_id WHERE r.version_id = ?",
            (rel_parent_id,),
        )
        rel_parent_ast = rrows[0]["ast_sha256"] if rrows else base_row["ast_sha256"]

    actual_ast = effective_python_ast_hash(cand_path.read_text(encoding="utf-8"))
    if actual_ast == rel_parent_ast:
        reasons.append("no_effective_implementation_change_vs_release_parent")

    prior_releases = archive.query_readonly(
        "SELECT r.version_id, t.ast_sha256 FROM releases r JOIN trials t ON t.trial_id = r.trial_id "
        "WHERE r.state = 'released' AND r.invalidated = 0"
    )
    for pr in prior_releases:
        if actual_ast == pr["ast_sha256"]:
            reasons.append(f"duplicate_effective_implementation_of:{pr['version_id']}")

    # Fetch target execution
    if exec_id:
        erows = archive.query_readonly(
            "SELECT * FROM executions WHERE exec_id = ? AND trial_id = ?",
            (exec_id, trial_id),
        )
    else:
        erows = archive.query_readonly(
            "SELECT * FROM executions WHERE trial_id = ? ORDER BY created_at DESC, exec_id DESC LIMIT 1",
            (trial_id,),
        )
    if not erows:
        reasons.append("missing_execution_evidence")
        return {"ok": False, "reasons": reasons}
    ex = erows[0]
    res_path = Path(ex["result_path"])
    if not res_path.exists():
        reasons.append(f"missing_raw_result_file:{res_path}")
        return {"ok": False, "reasons": reasons}
    raw_result = load_json(res_path)

    # Verify evidence binding to exact source SHA-256
    if raw_result.get("candidate_sha256") != actual_sha:
        reasons.append("evidence_candidate_sha_mismatch")
    if raw_result.get("baseline_sha256") != base_row["source_sha256"]:
        reasons.append("evidence_baseline_sha_mismatch")

    # Hard gates
    if not raw_result.get("anti_cheat_pass"):
        reasons.append("anti_cheat_failed")
    if not raw_result.get("correct"):
        reasons.append("correctness_failed")
    if budget.require_robustness and raw_result.get("robust_verdict") != "ROBUST":
        reasons.append(f"robustness_not_passed:{raw_result.get('robust_verdict')}")
    if raw_result.get("numerical_gate_verdict") not in ("PASS", "WARN_SCOPED"):
        reasons.append(f"numerical_gate_not_passed:{raw_result.get('numerical_gate_verdict')}")

    # Verify complete case inventory (no missing/duplicate/skipped cases)
    expected_cases = raw_result.get("expected_cases") or []
    workloads = raw_result.get("workloads") or []
    observed_cases = [str(w.get("case_id")) for w in workloads]
    if not expected_cases:
        reasons.append("missing_expected_case_inventory")
    elif sorted(observed_cases) != sorted(expected_cases) or len(observed_cases) != len(set(observed_cases)):
        reasons.append("case_inventory_mismatch_or_duplicate")
    if any(not w.get("correct") for w in workloads):
        reasons.append("one_or_more_cases_incorrect")

    # Recompute speedup from raw samples (do not trust cached summary field)
    recomputed_spd_vs_base, sample_errs = _recompute_geomean_from_raw(workloads)
    reasons.extend(sample_errs)

    # Check fixed-baseline budgets (overall & per-case latency + memory)
    if recomputed_spd_vs_base > 0:
        base_latency_ratio = 1.0 / recomputed_spd_vs_base
        if base_latency_ratio > budget.max_baseline_latency_regression_ratio:
            reasons.append(
                f"fixed_baseline_latency_budget_exceeded:{base_latency_ratio:.4f}>{budget.max_baseline_latency_regression_ratio}"
            )
        for w in workloads:
            cid = w["case_id"]
            raw = w.get("raw_samples") or {}
            if raw.get("candidate_ms") and raw.get("baseline_ms"):
                c_med = statistics.median(raw["candidate_ms"])
                b_med = statistics.median(raw["baseline_ms"])
                if b_med > 0 and (c_med / b_med) > budget.max_baseline_per_case_regression_ratio:
                    reasons.append(
                        f"fixed_baseline_per_case_regression:{cid}:{c_med / b_med:.4f}>{budget.max_baseline_per_case_regression_ratio}"
                    )
            cm = w.get("candidate_peak_mb")
            bm = w.get("baseline_peak_mb")
            if cm is not None and bm is not None and bm > 1.0:
                if (cm / bm) > budget.max_baseline_memory_regression_ratio:
                    reasons.append(
                        f"fixed_baseline_memory_budget_exceeded:{cid}:{cm / bm:.4f}>{budget.max_baseline_memory_regression_ratio}"
                    )

    # Check release comparison parent meaningful benefit & regression budget
    rel_parent_spd = 1.0
    if rel_parent_id != "baseline":
        pr_rows = archive.query_readonly(
            "SELECT speedup_vs_baseline FROM releases WHERE version_id = ?", (rel_parent_id,)
        )
        if pr_rows and pr_rows[0]["speedup_vs_baseline"]:
            rel_parent_spd = float(pr_rows[0]["speedup_vs_baseline"])
    ratio_vs_current_rel = (recomputed_spd_vs_base / rel_parent_spd) if rel_parent_spd > 0 else None
    direct_spd_vs_rel = raw_result.get("geomean_speedup_vs_release_parent")
    # If another sibling trial in the same parallel round promoted a faster release
    # after this trial was evaluated against an older parent, take the conservative
    # minimum against the current active release instead of trusting a stale ratio.
    if direct_spd_vs_rel is not None and ratio_vs_current_rel is not None:
        spd_vs_rel = min(float(direct_spd_vs_rel), float(ratio_vs_current_rel))
    else:
        spd_vs_rel = ratio_vs_current_rel if ratio_vs_current_rel is not None else direct_spd_vs_rel
    if spd_vs_rel is None or spd_vs_rel < budget.meaningful_gain_min_speedup:
        reasons.append(
            f"meaningful_gain_not_met:{spd_vs_rel}<{budget.meaningful_gain_min_speedup}"
        )

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "trial_id": trial_id,
        "exec_id": ex["exec_id"],
        "release_comparison_parent_id": rel_parent_id,
        "recomputed_speedup_vs_baseline": recomputed_spd_vs_base,
        "speedup_vs_release_parent": spd_vs_rel,
        "candidate_sha256": actual_sha,
        "candidate_ast_sha256": actual_ast,
    }


def _verify_fresh_public_entry(
    entry_pointer_path: Path,
    expected_source_path: Path,
    expected_sha256: str,
    public_entry_symbol: str,
    entry_probe: EntryProbeCallable | None = None,
) -> dict[str, Any]:
    """Load the active entry in a fresh process, preferring the target GPU worker when available."""
    if entry_probe is not None:
        try:
            remote_res = entry_probe(
                Path(entry_pointer_path),
                Path(expected_source_path),
                expected_sha256,
                public_entry_symbol,
            )
        except Exception as exc:
            return {"ok": False, "error": f"remote_entry_probe_error:{type(exc).__name__}:{exc}"}
        if not isinstance(remote_res, dict):
            return {
                "ok": False,
                "error": f"remote_entry_probe_invalid_result:{type(remote_res).__name__}",
            }
        return remote_res
    return verify_fresh_public_entry_local(
        entry_pointer_path=entry_pointer_path,
        expected_source_path=expected_source_path,
        expected_sha256=expected_sha256,
        public_entry_symbol=public_entry_symbol,
    )


def verify_fresh_public_entry_local(
    entry_pointer_path: Path,
    expected_source_path: Path,
    expected_sha256: str,
    public_entry_symbol: str,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Load the active entry from a fresh Python subprocess on the current host."""
    probe = f"""
import hashlib, importlib.util, json, pathlib, sys
ptr = json.loads(pathlib.Path({str(entry_pointer_path)!r}).read_text(encoding='utf-8'))
src = pathlib.Path(ptr['source_path']).resolve()
sha = hashlib.sha256(src.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('cklab_public_entry_probe', str(src))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, {public_entry_symbol!r})
assert callable(fn)
print(json.dumps({{'resolved_path': str(src), 'resolved_sha256': sha, 'symbol': {public_entry_symbol!r}, 'callable': True}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"fresh_entry_probe_timeout_after_{timeout_s}s"}
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout).strip()[-1000:],
        }
    import json

    info = json.loads(proc.stdout.strip().splitlines()[-1])
    ok = (
        Path(info["resolved_path"]).resolve() == Path(expected_source_path).resolve()
        and info["resolved_sha256"] == expected_sha256
        and info["callable"] is True
    )
    return {"ok": ok, "probe_mode": "local_direct", **info}


def promote_trial_to_release(
    archive: RunArchive,
    trial_id: str,
    mechanism_summary: str,
    exec_id: str | None = None,
    entry_probe: EntryProbeCallable | None = None,
) -> dict[str, Any]:
    """Execute the 4-stage transition: qualified -> sealed -> activation-pending -> released."""
    pre = check_candidate_for_release(archive, trial_id=trial_id, exec_id=exec_id)
    if not pre["ok"]:
        return {"promoted": False, "stage": "pre_check_failed", **pre}

    contract = archive.load_contract()
    trial_row = archive.query_readonly("SELECT * FROM trials WHERE trial_id = ?", (trial_id,))[0]
    version_id = archive.allocate_version_id()
    vdir = archive.releases_dir / version_id
    vdir.mkdir(parents=True, exist_ok=False)

    # Stage 1: Qualified -> Sealed
    sealed_src = vdir / "source.py"
    shutil.copy2(Path(trial_row["source_path"]), sealed_src)
    sealed_sha = sha256_file(sealed_src)
    if sealed_sha != pre["candidate_sha256"]:
        return {"promoted": False, "stage": "seal_hash_mismatch", "version_id": version_id}

    exec_row = archive.query_readonly("SELECT * FROM executions WHERE exec_id = ?", (pre["exec_id"],))[0]
    sealed_ev = vdir / "evidence.json"
    shutil.copy2(Path(exec_row["result_path"]), sealed_ev)

    manifest = {
        "version_id": version_id,
        "trial_id": trial_id,
        "exec_id": pre["exec_id"],
        "source_parent_id": trial_row["source_parent_id"],
        "release_comparison_parent_id": pre["release_comparison_parent_id"],
        "fixed_baseline_id": "baseline",
        "sealed_source_path": str(sealed_src),
        "sealed_source_sha256": sealed_sha,
        "sealed_evidence_path": str(sealed_ev),
        "speedup_vs_baseline": pre["recomputed_speedup_vs_baseline"],
        "speedup_vs_release_parent": pre["speedup_vs_release_parent"],
        "mechanism_summary": mechanism_summary,
        "sealed_at": utc_now(),
    }
    dump_json(vdir / "manifest.json", manifest)
    archive.append_release_event({**manifest, "state": "sealed"})

    # Stage 2: Sealed -> Activation-Pending (verify parent & previous entry still current)
    prior_entry = load_json(archive.default_entry_path) if archive.default_entry_path.exists() else {}
    current_parent = archive.get_current_release_parent()
    if current_parent != pre["release_comparison_parent_id"]:
        return {
            "promoted": False,
            "stage": "concurrent_release_parent_changed",
            "version_id": version_id,
            "expected_parent": pre["release_comparison_parent_id"],
            "actual_parent": current_parent,
        }

    pending_entry = {
        "active_id": version_id,
        "active_version_id": version_id,
        "trial_id": trial_id,
        "source_path": str(sealed_src),
        "source_sha256": sealed_sha,
        "previous_entry": prior_entry,
        "updated_at": utc_now(),
    }
    dump_json(archive.default_entry_path, pending_entry)
    archive.append_release_event({**manifest, "state": "activation-pending"})

    # Stage 3: Fresh-process public entry verification
    entry_check = _verify_fresh_public_entry(
        entry_pointer_path=archive.default_entry_path,
        expected_source_path=sealed_src,
        expected_sha256=sealed_sha,
        public_entry_symbol=contract.public_entry_symbol,
        entry_probe=entry_probe,
    )
    if not entry_check.get("ok"):
        # Stage 4: Rollback only if pointer still points to this pending version
        cur_ptr = load_json(archive.default_entry_path)
        if cur_ptr.get("active_version_id") == version_id and prior_entry:
            dump_json(archive.default_entry_path, prior_entry)
        archive.append_release_event(
            {
                **manifest,
                "state": "invalidated",
                "invalidated": True,
                "invalidation_reason": f"fresh_entry_check_failed:{entry_check}",
            }
        )
        return {"promoted": False, "stage": "activation_failed_rolled_back", "version_id": version_id, "entry_check": entry_check}

    receipt_path = vdir / "activation_receipt.json"
    dump_json(
        receipt_path,
        {
            "version_id": version_id,
            "trial_id": trial_id,
            "verified_at": utc_now(),
            "entry_check": entry_check,
        },
    )
    archive.append_release_event(
        {
            **manifest,
            "state": "released",
            "activation_receipt_path": str(receipt_path),
        }
    )
    return {
        "promoted": True,
        "version_id": version_id,
        "trial_id": trial_id,
        "speedup_vs_baseline": pre["recomputed_speedup_vs_baseline"],
        "speedup_vs_release_parent": pre["speedup_vs_release_parent"],
        "activation_receipt_path": str(receipt_path),
    }


def audit_run_releases(
    archive: RunArchive,
    entry_probe: EntryProbeCallable | None = None,
) -> dict[str, Any]:
    """Full campaign completion & release audit derived directly from sealed artifacts."""
    issues: list[str] = []
    contract = archive.load_contract()
    releases = archive.query_readonly("SELECT * FROM releases ORDER BY version_id ASC")
    eligible: list[dict[str, Any]] = []
    seen_asts: set[str] = set()

    for r in releases:
        vid = r["version_id"]
        if not VERSION_ID_RE.match(vid):
            issues.append(f"non_canonical_version_id:{vid}")
            continue
        if r["state"] != "released" or r["invalidated"]:
            continue
        src = Path(r["sealed_source_path"])
        if not src.exists():
            issues.append(f"sealed_source_missing:{vid}")
            continue
        actual_sha = sha256_file(src)
        if actual_sha != r["sealed_source_sha256"]:
            issues.append(f"sealed_source_tampered:{vid}")
            continue
        ast_h = effective_python_ast_hash(src.read_text(encoding="utf-8"))
        if ast_h in seen_asts:
            issues.append(f"duplicate_effective_release:{vid}")
            continue
        seen_asts.add(ast_h)

        receipt = r.get("activation_receipt_path")
        if not receipt or not Path(receipt).exists():
            issues.append(f"missing_activation_receipt:{vid}")
            continue
        eligible.append(r)

    # Verify active default entry matches latest eligible release (or baseline if none)
    active = load_json(archive.default_entry_path) if archive.default_entry_path.exists() else {}
    if eligible:
        latest = eligible[-1]
        if active.get("active_version_id") != latest["version_id"]:
            issues.append(
                f"stale_default_entry:active={active.get('active_version_id')}!=latest={latest['version_id']}"
            )
        else:
            fc = _verify_fresh_public_entry(
                archive.default_entry_path,
                Path(latest["sealed_source_path"]),
                latest["sealed_source_sha256"],
                contract.public_entry_symbol,
                entry_probe=entry_probe,
            )
            if not fc.get("ok"):
                issues.append(f"active_entry_fresh_probe_failed:{fc}")

    # Check overall endpoint objective
    final_speedup = eligible[-1]["speedup_vs_baseline"] if eligible else 1.0
    endpoint_met = bool(final_speedup is not None and final_speedup >= contract.budget.endpoint_target_speedup)
    count_met = (
        True
        if contract.target_release_count is None
        else len(eligible) >= contract.target_release_count
    )
    if not endpoint_met:
        issues.append(
            f"endpoint_speedup_not_met:{final_speedup}<{contract.budget.endpoint_target_speedup}"
        )
    if not count_met:
        issues.append(
            f"release_count_not_met:{len(eligible)}<{contract.target_release_count}"
        )

    return {
        "ok": len(issues) == 0,
        "eligible_release_count": len(eligible),
        "total_release_records": len(releases),
        "final_speedup_vs_baseline": final_speedup,
        "endpoint_met": endpoint_met,
        "count_met": count_met,
        "issues": issues,
    }
