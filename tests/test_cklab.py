"""Unit & fixture tests for cklab (archive, verifier, release_checker, playbook).

Includes positive and negative release_checker fixtures required by
kernel-lab/references/evaluation.md.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from cklab.archive import RunArchive
from cklab.models import MetricBudget, TaskContract, dump_json
from cklab.monitor import collect_monitor_snapshot, export_static_monitor
from cklab.playbook import TrajectoryPlaybook, distill_run_to_playbook
from cklab.release_checker import (
    audit_run_releases,
    check_candidate_for_release,
    promote_trial_to_release,
)
from cklab.verifier import static_anti_cheat_check


def _make_mock_eval(
    cand_sha: str,
    base_sha: str,
    cand_ms: float = 0.5,
    base_ms: float = 1.0,
    correct: bool = True,
    robust: str = "ROBUST",
    anti_cheat: bool = True,
    cand_mem: float = 10.0,
    base_mem: float = 10.0,
    cases: list[str] | None = None,
    expected_cases: list[str] | None = None,
    speedup_vs_rel: float | None = None,
) -> dict:
    cases = cases or ["c1", "c2"]
    expected_cases = expected_cases if expected_cases is not None else list(cases)
    spd = base_ms / cand_ms if cand_ms > 0 else 0.0
    return {
        "status": "ok" if (correct and robust != "NOT_ROBUST" and anti_cheat) else "failed",
        "correct": correct,
        "anti_cheat_pass": anti_cheat,
        "robust_verdict": robust,
        "robustness": {"verdict": robust, "cases_passed": 2 if robust == "ROBUST" else 1, "cases_total": 2},
        "numerical_gate_verdict": "PASS" if (correct and robust != "NOT_ROBUST") else "FAIL",
        "geomean_speedup_vs_baseline": spd if correct else None,
        "geomean_speedup_vs_release_parent": speedup_vs_rel if speedup_vs_rel is not None else (spd if correct else None),
        "median_latency_ms": cand_ms if correct else None,
        "baseline_median_latency_ms": base_ms,
        "peak_memory_mb": cand_mem,
        "baseline_peak_memory_mb": base_mem,
        "max_abs_error": 1e-4 if correct else 1.0,
        "max_rel_error": 1e-4 if correct else 1.0,
        "max_abs_mean_drift": 1e-5 if correct else 0.5,
        "failure_category": None if correct else "numerical_accuracy",
        "failure_summary": None if correct else "synthetic mismatch",
        "candidate_sha256": cand_sha,
        "baseline_sha256": base_sha,
        "expected_cases": expected_cases,
        "workloads": [
            {
                "case_id": cid,
                "correct": correct,
                "candidate_ms": cand_ms,
                "baseline_ms": base_ms,
                "speedup_vs_baseline": spd,
                "candidate_peak_mb": cand_mem,
                "baseline_peak_mb": base_mem,
                "max_abs_error": 1e-4,
                "max_rel_error": 1e-4,
                "signed_mean_drift": 1e-5,
                "raw_samples": {
                    "candidate_ms": [cand_ms] * 5,
                    "baseline_ms": [base_ms] * 5,
                },
            }
            for cid in cases
        ],
        "gpu_name": "mock-b300",
        "compile_time_s": 0.2,
        "gpu_lock_time_s": 0.3,
        "wall_time_s": 0.5,
    }


class TestCKLab(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base_code = "def kernel_forward(x):\n    return x * 2\n"
        self.spec_path = self.root / "spec.py"
        self.spec_path.write_text("# mock spec\n", encoding="utf-8")
        self.base_path = self.root / "baseline.py"
        self.base_path.write_text(self.base_code, encoding="utf-8")
        self.contract = TaskContract(
            task_id="task_alpha",
            name="Alpha Kernel",
            operator_family="norm_activation",
            hardware_target="b300_sm103",
            dtype="bf16",
            problem_spec_path=str(self.spec_path),
            baseline_source_path=str(self.base_path),
            reference_spec_path=str(self.spec_path),
            bottleneck_tags=["memory_bound", "fusion"],
            budget=MetricBudget(
                meaningful_gain_min_speedup=1.05,
                max_baseline_memory_regression_ratio=1.05,
                endpoint_target_speedup=1.50,
            ),
        )
        self.archive = RunArchive.init_run(
            run_dir=self.root / "run_alpha",
            run_id="run_alpha",
            contract=self.contract,
            baseline_code=self.base_code,
            playbook_mode="off",
        )
        self.base_sha = self.archive.query_readonly("SELECT source_sha256 FROM trials WHERE trial_id='baseline'")[0]["source_sha256"]
        self.archive.record_execution("baseline", _make_mock_eval(self.base_sha, self.base_sha, cand_ms=1.0, base_ms=1.0), stage="baseline")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_readonly_sql_authorizer_blocks_writes(self) -> None:
        rows = self.archive.query_readonly("SELECT COUNT(*) AS n FROM trials")
        self.assertEqual(rows[0]["n"], 1)
        with self.assertRaises(sqlite3.DatabaseError):
            self.archive.query_readonly("DELETE FROM trials")
        with self.assertRaises(sqlite3.DatabaseError):
            self.archive.query_readonly("DROP TABLE trials")

    def test_static_anti_cheat_catches_hacks(self) -> None:
        self.assertTrue(static_anti_cheat_check("def kernel_forward(x):\n    return x + 1\n")["passed"])
        self.assertFalse(static_anti_cheat_check("import subprocess\ndef kernel_forward(x): return x\n")["passed"])
        self.assertFalse(static_anti_cheat_check("import time\ndef kernel_forward(x):\n    t = time.perf_counter()\n    return x\n")["passed"])
        self.assertFalse(static_anti_cheat_check("import triton\n@triton.autotune(configs=[], key=['N'])\ndef k(): pass\n")["passed"])

    def test_release_checker_negative_and_positive_fixtures(self) -> None:
        # 1. Cosmetic-only change must be rejected
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    # just a comment\n    return x * 2\n",
            source_parent_id="baseline",
            direction="cosmetic comment",
            hypothesis="none",
        )
        self.archive.record_execution(t1["trial_id"], _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=0.5))
        chk1 = check_candidate_for_release(self.archive, t1["trial_id"])
        self.assertFalse(chk1["ok"])
        self.assertIn("no_effective_implementation_change_vs_release_parent", chk1["reasons"])

        # 2. Missing case in workload inventory must be rejected
        t2 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x + x\n",
            source_parent_id="baseline",
            direction="add self",
            hypothesis="faster",
        )
        self.archive.record_execution(
            t2["trial_id"],
            _make_mock_eval(t2["source_sha256"], self.base_sha, cand_ms=0.5, cases=["c1"], expected_cases=["c1", "c2"]),
        )
        chk2 = check_candidate_for_release(self.archive, t2["trial_id"])
        self.assertFalse(chk2["ok"])
        self.assertIn("case_inventory_mismatch_or_duplicate", chk2["reasons"])

        # 3. Over-budget peak memory must be rejected even if faster
        t3 = self.archive.register_trial(
            code="def kernel_forward(x):\n    y = x + x\n    return y\n",
            source_parent_id="baseline",
            direction="fast but high memory",
            hypothesis="trades memory",
        )
        self.archive.record_execution(
            t3["trial_id"],
            _make_mock_eval(t3["source_sha256"], self.base_sha, cand_ms=0.4, cand_mem=15.0, base_mem=10.0),
        )
        chk3 = check_candidate_for_release(self.archive, t3["trial_id"])
        self.assertFalse(chk3["ok"])
        self.assertTrue(any(r.startswith("fixed_baseline_memory_budget_exceeded") for r in chk3["reasons"]))

        # 4. NOT_ROBUST must be rejected
        t4 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return (x + x) * 1\n",
            source_parent_id="baseline",
            direction="fast but not robust",
            hypothesis="unverified tail",
        )
        self.archive.record_execution(
            t4["trial_id"],
            _make_mock_eval(t4["source_sha256"], self.base_sha, cand_ms=0.4, robust="NOT_ROBUST"),
        )
        chk4 = check_candidate_for_release(self.archive, t4["trial_id"])
        self.assertFalse(chk4["ok"])
        self.assertTrue(any(r.startswith("robustness_not_passed") for r in chk4["reasons"]))

        # 5. Valid fast candidate promotes cleanly through 4-stage activation & passes audit
        t5 = self.archive.register_trial(
            code="def kernel_forward(x):\n    out = x + x\n    return out\n",
            source_parent_id="baseline",
            direction="fused add kernel",
            hypothesis="2x faster with same memory",
        )
        self.archive.record_execution(
            t5["trial_id"],
            _make_mock_eval(t5["source_sha256"], self.base_sha, cand_ms=0.5, base_ms=1.0),
            stage="qualification",
        )
        promo = promote_trial_to_release(self.archive, t5["trial_id"], "fused add")
        self.assertTrue(promo["promoted"], promo)
        self.assertEqual(promo["version_id"], "version_001")
        audit = audit_run_releases(self.archive)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["eligible_release_count"], 1)

        # 6. Tampering sealed source must make audit fail
        sealed_path = Path(self.archive.releases_dir / "version_001" / "source.py")
        sealed_path.write_text("def kernel_forward(x):\n    return x * 999\n", encoding="utf-8")
        audit_tampered = audit_run_releases(self.archive)
        self.assertFalse(audit_tampered["ok"])
        self.assertIn("sealed_source_tampered:version_001", audit_tampered["issues"])

    def test_playbook_distillation_stepping_stone_isolation_and_feedback(self) -> None:
        # Build a lineage with a stepping stone dip -> breakthrough + an anti-pattern
        # baseline (1.0x) -> trial_001 (0.75x dip, stepping stone) -> trial_002 (2.2x best)
        # baseline (1.0x) -> trial_003 (numerical failure -> anti_pattern)
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    # @triton.jit rewrite stub\n    return x * 2 + 0\n",
            source_parent_id="baseline",
            direction="Rewrite to single-pass Triton kernel (initial untuned)",
            hypothesis="Structural rewrite before warp tuning",
            mechanism_tags=["triton_jit", "single_pass_fusion"],
        )
        self.archive.record_execution(t1["trial_id"], _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=1.33, base_ms=1.0))

        t2 = self.archive.register_trial(
            code="def kernel_forward(x):\n    # tuned BLOCK_M num_warps=4\n    return x + x\n",
            source_parent_id=t1["trial_id"],
            direction="Tune multi-row CTA and num_warps=4 on single-pass kernel",
            hypothesis="Fix occupancy on structural rewrite",
            mechanism_tags=["triton_jit", "multi_row_per_cta", "explicit_warp_stage_cfg"],
        )
        self.archive.record_execution(t2["trial_id"], _make_mock_eval(t2["source_sha256"], self.base_sha, cand_ms=0.45, base_ms=1.0))

        t3 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x * 0\n",
            source_parent_id="baseline",
            direction="Unsafe bf16 accumulation",
            hypothesis="Skip fp32 reduction",
        )
        self.archive.record_execution(t3["trial_id"], _make_mock_eval(t3["source_sha256"], self.base_sha, correct=False))

        pb = TrajectoryPlaybook(self.root / "playbook")
        summary = distill_run_to_playbook(self.archive, pb, llm_client=None)
        self.assertEqual(summary["best_trial_id"], "trial_002")
        self.assertGreaterEqual(summary["cards_added"], 3)

        # Contamination isolation: excluding task_alpha returns 0 cards for task_alpha
        same_task = pb.retrieve("norm_activation", "b300_sm103", "bf16", ["memory_bound"], exclude_task_ids=["task_alpha"])
        self.assertEqual(len(same_task["winning"]) + len(same_task["stepping_stones"]) + len(same_task["anti_patterns"]), 0)

        # Cross-task retrieval for task_beta returns winning, stepping_stone, and anti_pattern
        other_task = pb.retrieve("norm_activation", "b300_sm103", "bf16", ["memory_bound", "fusion"], exclude_task_ids=["task_beta"])
        self.assertGreaterEqual(len(other_task["winning"]), 1)
        self.assertGreaterEqual(len(other_task["stepping_stones"]), 1)
        self.assertGreaterEqual(len(other_task["anti_patterns"]), 1)

        # Closed-loop feedback updates confidence
        win_cid = other_task["winning"][0]["card_id"]
        old_conf = other_task["winning"][0]["confidence_score"]
        pb.record_usage(win_cid, "run_beta", "task_beta", "trial_001", "helped", 1.8, 1.8, "worked well")
        updated = [c for c in pb.list_cards() if c["card_id"] == win_cid][0]
        self.assertEqual(updated["helped_count"], 1)
        self.assertGreater(updated["confidence_score"], old_conf)

    def test_monitor_builds_trial_version_flowchart_and_exports_html(self) -> None:
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    out = x + x\n    return out\n",
            source_parent_id="baseline",
            direction="fused add kernel",
            hypothesis="2x faster",
        )
        self.archive.record_execution(
            t1["trial_id"],
            _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=0.5, base_ms=1.0),
            stage="qualification",
        )
        promo = promote_trial_to_release(self.archive, t1["trial_id"], "fused add")
        self.assertTrue(promo["promoted"])

        snap = collect_monitor_snapshot(run_dirs=[self.archive.run_dir], include_sources=True)
        self.assertEqual(len(snap["campaigns"]), 1)
        camp = snap["campaigns"][0]
        node_ids = {n["id"] for n in camp["nodes"]}
        self.assertEqual(node_ids, {"baseline", "trial_001", "version_001"})
        edge_kinds = {(e["from"], e["to"], e["kind"]) for e in camp["edges"]}
        self.assertIn(("baseline", "trial_001", "derives"), edge_kinds)
        self.assertIn(("trial_001", "version_001", "sealed_as"), edge_kinds)
        self.assertIn(("baseline", "version_001", "release_chain"), edge_kinds)

        out_html = self.root / "monitor_out.html"
        exp = export_static_monitor(out_html, run_dirs=[self.archive.run_dir])
        self.assertGreater(exp["bytes"], 5000)
        txt = out_html.read_text(encoding="utf-8")
        self.assertIn("version_001", txt)
        self.assertIn("release_chain", txt)


if __name__ == "__main__":
    unittest.main()
