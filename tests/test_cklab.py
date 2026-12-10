"""Unit & fixture tests for cklab (archive, verifier, release_checker, playbook).

Includes positive and negative release_checker fixtures required by
kernel-lab/references/evaluation.md.
"""
from __future__ import annotations

import json
import concurrent.futures
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

from cklab.archive import RunArchive
from cklab.gpu_worker import run_worker_daemon
from cklab.hardware_model import estimate_workload_roofline
from cklab.hyperpod import FSxQueueEvaluator
from cklab.llm import LLMClient
from cklab.models import MetricBudget, TaskContract, dump_json
from cklab.monitor import collect_monitor_snapshot, export_static_monitor
from cklab.playbook import TrajectoryPlaybook, distill_run_to_playbook
from cklab.release_checker import (
    audit_run_releases,
    check_candidate_for_release,
    promote_trial_to_release,
)
from cklab.search import (
    _controller_propose_llm,
    _format_archive_summary,
    audit_ablation_run,
    run_search_campaign,
)
from cklab.verifier import collect_compile_resources, evaluate_candidate, static_anti_cheat_check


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

    def test_hardware_roofline_compile_resources_and_playbook_hw_seed_promotion(self) -> None:
        # 1. Roofline classification: low-latency vs high-throughput
        small = estimate_workload_roofline(
            bytes_read=2 * 1024 * 1024,
            bytes_written=1 * 1024 * 1024,
            measured_ms=0.025,
            hardware_hint="NVIDIA B300 SXM6 AC",
            estimated_ctas=128,
        )
        self.assertEqual(small["regime"], "low_latency")
        self.assertEqual(small["profile"], "sm_103")

        large = estimate_workload_roofline(
            bytes_read=384 * 1024 * 1024,
            bytes_written=256 * 1024 * 1024,
            measured_ms=0.10,
            hardware_hint="NVIDIA B300 SXM6 AC",
            estimated_ctas=8192,
        )
        self.assertEqual(large["regime"], "high_throughput")
        self.assertGreater(large["hbm_util_pct"], 80.0)
        self.assertEqual(large["headroom_hint"], "near_hbm_roofline")

        # 2. Triton compile resource introspection on a mock JIT object
        class _Meta:
            shared = 16384
            num_warps = 8
            num_stages = 2

        class _Compiled:
            n_regs = 64
            n_spills = 4
            metadata = _Meta()

        class _FakeJit:
            cache = {0: {"k0": _Compiled()}}

        class _FakeMod:
            my_kernel = _FakeJit()

        res = collect_compile_resources(_FakeMod())
        self.assertEqual(res["kernels_inspected"], 1)
        self.assertEqual(res["max_n_regs"], 64)
        self.assertEqual(res["max_n_spills"], 4)
        self.assertEqual(res["max_shared_bytes"], 16384)

        # 3. Hardware seed cards: demand-gated retrieval + rule-of-3 helper promotion flag
        pb = TrajectoryPlaybook(self.root / "playbook_hw")
        added = pb.seed_blackwell_hardware_lessons()
        self.assertEqual(len(added), 4)
        # Idempotent re-seed adds 0
        self.assertEqual(len(pb.seed_blackwell_hardware_lessons()), 0)

        # Non-matching hardware (h100) with unrelated tags should NOT pull B300 hardware cards
        miss = pb.retrieve(
            operator_family="misc_cpu_op",
            hardware_target="h100_sm90",
            dtype="fp32",
            bottleneck_tags=["host_bound"],
            query_text="unrelated",
        )
        self.assertEqual(len(miss["hardware_lessons"]), 0)

        # Matching B300 + memory_bound/mufu tags retrieves relevant hardware_lesson cards
        hit = pb.retrieve(
            operator_family="fused_reduction_softmax",
            hardware_target="b300_sm103",
            dtype="bf16",
            bottleneck_tags=["memory_bound", "row_reduction"],
            query_text="softmax exp2",
        )
        self.assertGreaterEqual(len(hit["hardware_lessons"]), 1)

        # Rule-of-3 promotion: helped on 3 distinct tasks sets ready_for_helper_promotion=1
        cid = hit["hardware_lessons"][0]["card_id"]
        for i, task_name in enumerate(("task_a", "task_b", "task_c"), 1):
            pb.record_usage(cid, f"run_{i}", task_name, "trial_001", "helped", 1.2, 2.0, "worked")
        card_row = [c for c in pb.list_cards() if c["card_id"] == cid][0]
        self.assertEqual(card_row["distinct_helped_tasks"], 3)
        self.assertEqual(card_row["ready_for_helper_promotion"], 1)

        # 4. Execution telemetry (regs/spills/smem/roofline/clock) persists into SQLite & monitor
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x + x\n",
            source_parent_id="baseline",
            direction="fused add with telemetry",
            hypothesis="verify resource + roofline logging",
        )
        ev = _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=0.5, base_ms=1.0)
        ev["compile_resources"] = res
        ev["clock_summary"] = {"min_mhz": 1750, "max_mhz": 1965, "throttled_warn": True}
        ev["mean_hbm_util_pct"] = 74.5
        for w in ev["workloads"]:
            w["roofline"] = large
        self.archive.record_execution(t1["trial_id"], ev)

        row = self.archive.query_readonly("SELECT * FROM v_scored_trials WHERE trial_id = ?", (t1["trial_id"],))[0]
        self.assertEqual(row["max_n_regs"], 64)
        self.assertEqual(row["max_n_spills"], 4)
        self.assertEqual(row["max_shared_bytes"], 16384)
        self.assertEqual(row["sm_clock_throttled"], 1)
        self.assertAlmostEqual(row["mean_hbm_util_pct"], 74.5)

        snap = collect_monitor_snapshot(run_dirs=[self.archive.run_dir], playbook_dir=self.root / "playbook_hw")
        mon_node = [n for n in snap["campaigns"][0]["nodes"] if n["id"] == t1["trial_id"]][0]
        self.assertEqual(mon_node["metrics"]["max_n_spills"], 4)
        self.assertTrue(mon_node["metrics"]["sm_clock_throttled"])
        mon_card = [c for c in snap["playbook_cards"] if c["card_id"] == cid][0]
        self.assertTrue(mon_card["ready_for_helper_promotion"])

    def test_ablation_switches_telemetry_playbook_readonly_dedup_and_seed(self) -> None:
        # 1. Hardware telemetry toggle: off hides regs/spills/smem & roofline from summary & prompt
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x + x\n",
            source_parent_id="baseline",
            direction="fused add",
            hypothesis="faster",
        )
        ev = _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=0.5, base_ms=1.0)
        ev["compile_resources"] = {"kernels_inspected": 1, "max_n_regs": 72, "max_n_spills": 8, "max_shared_bytes": 16384}
        ev["mean_hbm_util_pct"] = 66.0
        for w in ev["workloads"]:
            w["roofline"] = {"regime": "high_throughput", "hbm_floor_ms": 0.25, "achieved_tb_s": 5.1, "hbm_util_pct": 66.0}
        self.archive.record_execution(t1["trial_id"], ev)

        sum_on = _format_archive_summary(self.archive, hardware_telemetry=True)
        sum_off = _format_archive_summary(self.archive, hardware_telemetry=False)
        self.assertIn("regs/spills/smem", sum_on)
        self.assertIn("hbm_floor=", sum_on)
        self.assertNotIn("regs/spills/smem", sum_off)
        self.assertNotIn("hbm_floor=", sum_off)
        self.assertNotIn("roofline", sum_off)

        captured_prompts: list[str] = []

        class _CaptureLLM:
            model = "mock-model"
            temperature = 0.3
            seed = 101
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                captured_prompts.append(system + "\n" + user_prompt)
                return {"analysis": "ok", "expansions": [{"parent_id": "baseline", "direction": "d1", "hypothesis": "h1"}]}

        _controller_propose_llm(_CaptureLLM(), self.archive, self.contract, "spec", "", "off", 1, 2, hardware_telemetry=False)
        _controller_propose_llm(_CaptureLLM(), self.archive, self.contract, "spec", "", "off", 1, 2, hardware_telemetry=True)
        self.assertNotIn("HBM read/write", captured_prompts[0])
        self.assertNotIn("hbm_floor", captured_prompts[0])
        self.assertIn("HBM read/write", captured_prompts[1])
        self.assertIn("hbm_floor", captured_prompts[1])

        # 2. Playbook card_filter (hw_only vs trajectory_only vs all) & playbook_readonly isolation
        pb = TrajectoryPlaybook(self.root / "pb_filter")
        pb.seed_blackwell_hardware_lessons()
        distill_run_to_playbook(self.archive, pb, llm_client=None)
        hw_only = pb.retrieve("norm_activation", "b300_sm103", "bf16", ["memory_bound"], exclude_task_ids=["task_other"], card_filter="hw_only")
        traj_only = pb.retrieve("norm_activation", "b300_sm103", "bf16", ["memory_bound"], exclude_task_ids=["task_other"], card_filter="trajectory_only")
        self.assertGreaterEqual(len(hw_only["hardware_lessons"]), 1)
        self.assertEqual(len(hw_only["winning"]), 0)
        self.assertEqual(len(traj_only["hardware_lessons"]), 0)
        self.assertGreaterEqual(len(traj_only["winning"]), 1)

        # 3. LLMClient passes seed only when configured
        with mock.patch("cklab.llm._load_api_key", return_value="dummy-key"):
            sent_payloads: list[dict] = []

            class _FakeResp:
                def __enter__(self_inner):
                    return self_inner
                def __exit__(self_inner, *a):
                    return False
                def read(self_inner):
                    return json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {}}).encode("utf-8")

            def _fake_urlopen(req, timeout=10):
                sent_payloads.append(json.loads(req.data.decode("utf-8")))
                return _FakeResp()

            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                LLMClient(seed=202).chat([{"role": "user", "content": "hi"}])
                LLMClient(seed=None).chat([{"role": "user", "content": "hi"}])
            self.assertEqual(sent_payloads[0].get("seed"), 202)
            self.assertNotIn("seed", sent_payloads[1])

        # 4. Run search with playbook_readonly=True, dedup not consuming max_trials, and concurrent child dispatch
        run_b = RunArchive.init_run(
            run_dir=self.root / "run_beta",
            run_id="run_beta",
            contract=TaskContract(
                task_id="task_beta",
                name="Beta",
                operator_family="norm_activation",
                hardware_target="b300_sm103",
                dtype="bf16",
                problem_spec_path=str(self.spec_path),
                baseline_source_path=str(self.base_path),
                reference_spec_path=str(self.spec_path),
                bottleneck_tags=["memory_bound", "fusion"],
            ),
            baseline_code=self.base_code,
            playbook_mode="prior",
        )
        cited_id = traj_only["winning"][0]["card_id"]
        code_variants = [
            "def kernel_forward(x):\n    return x * 2\n",       # duplicate of baseline -> dedup hit!
            "def kernel_forward(x):\n    y = x + x\n    return y\n",
            "def kernel_forward(x):\n    z = (x + x) * 1\n    return z\n",
        ]
        code_iter = iter(code_variants)
        code_lock = threading.Lock()

        class _MockSearchLLM:
            model = "mock-llm"
            temperature = 0.3
            seed = 101
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                self.total_calls += 1
                return {
                    "analysis": "try two children",
                    "expansions": [
                        {"parent_id": "baseline", "direction": "dir_a", "hypothesis": "h_a", "cited_card_ids": [cited_id]},
                        {"parent_id": "baseline", "direction": "dir_b", "hypothesis": "h_b", "cited_card_ids": [cited_id]},
                    ],
                }

            def chat(self, messages: list[dict], max_tokens: int = 4096) -> str:
                self.total_calls += 1
                with code_lock:
                    c = next(code_iter)
                return f"```python\n{c}```"

        in_eval = 0
        max_conc_eval = 0
        eval_lock = threading.Lock()
        base_sha_b = run_b.query_readonly("SELECT source_sha256 FROM trials WHERE trial_id='baseline'")[0]["source_sha256"]

        def _conc_mock_eval(**kwargs):
            nonlocal in_eval, max_conc_eval
            with eval_lock:
                in_eval += 1
                max_conc_eval = max(max_conc_eval, in_eval)
            time.sleep(0.08)
            with eval_lock:
                in_eval -= 1
            cand_sha = hashlib.sha256(Path(kwargs["candidate_source_path"]).read_bytes()).hexdigest()
            is_base = kwargs.get("is_baseline_self", False)
            return _make_mock_eval(cand_sha, base_sha_b, cand_ms=1.0 if is_base else 0.5, base_ms=1.0)

        import hashlib

        before_card = [c for c in pb.list_cards() if c["card_id"] == cited_id][0]
        summary = run_search_campaign(
            archive=run_b,
            evaluator=_conc_mock_eval,
            llm=_MockSearchLLM(),
            playbook=pb,
            playbook_mode="prior",
            controller_type="llm",
            max_trials=2,
            parallel_children=2,
            playbook_filter="all",
            playbook_readonly=True,
            verbose=False,
        )
        after_card = [c for c in pb.list_cards() if c["card_id"] == cited_id][0]
        # Dedup hit did NOT consume trial budget -> still ran 2 real trials!
        self.assertEqual(summary["trials_executed"], 2)
        self.assertEqual(summary["dedup_hits"], 1)
        self.assertEqual(len(summary["best_curve_by_wall_s"]), 2)
        # Readonly mode did NOT mutate Playbook usage counts or confidence
        self.assertEqual(after_card["helped_count"], before_card["helped_count"])
        self.assertEqual(after_card["confidence_score"], before_card["confidence_score"])
        # Retrieved card IDs logged into archive traces
        ret_traces = run_b.query_readonly("SELECT payload_json FROM traces WHERE role='playbook' AND action='retrieve'")
        self.assertEqual(len(ret_traces), 1)
        self.assertIn(cited_id, json.loads(ret_traces[0]["payload_json"])["retrieved_card_ids"])

        # Verify concurrent child evaluation when 2 fresh children are generated in one round
        max_conc_eval = 0
        fresh_codes = iter([
            "def kernel_forward(x):\n    a = x + x + 0\n    return a\n",
            "def kernel_forward(x):\n    b = (x + x) * 1.0\n    return b\n",
        ])

        class _FreshLLM(_MockSearchLLM):
            def chat(self, messages: list[dict], max_tokens: int = 4096) -> str:
                with code_lock:
                    return f"```python\n{next(fresh_codes)}```"

        run_search_campaign(
            archive=run_b,
            evaluator=_conc_mock_eval,
            llm=_FreshLLM(),
            playbook=None,
            playbook_mode="off",
            controller_type="llm",
            max_trials=4,
            parallel_children=2,
            verbose=False,
        )
        self.assertGreaterEqual(max_conc_eval, 2)

        # 5. Playbook v2: mechanism-only formatting (no code snippet by default) + plateau breakout release
        pb_text_default = pb.format_for_prompt(traj_only)
        pb_text_with_code = pb.format_for_prompt(traj_only, include_code=True)
        self.assertNotIn("Key code pattern:", pb_text_default)
        self.assertIn("backend-agnostic", pb_text_default)
        # Only assert code snippet presence when distilled card has a code_snippet
        if any(c.get("code_snippet") for c in traj_only["winning"]):
            self.assertIn("Key code pattern:", pb_text_with_code)

        plateau_prompts: list[str] = []

        class _PlateauCaptureLLM:
            model = "mock-plateau"
            temperature = 0.3
            seed = 77
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                plateau_prompts.append(user_prompt)
                return {"analysis": "ok", "expansions": [{"parent_id": "baseline", "direction": "d", "hypothesis": "h"}]}

        _controller_propose_llm(
            _PlateauCaptureLLM(), self.archive, self.contract, "spec", pb_text_default, "prior", 2, 4,
            hardware_telemetry=True, plateau_rounds=0, plateau_breakout_rounds=2,
        )
        _controller_propose_llm(
            _PlateauCaptureLLM(), self.archive, self.contract, "spec", pb_text_default, "prior", 2, 4,
            hardware_telemetry=True, plateau_rounds=2, plateau_breakout_rounds=2,
        )
        self.assertNotIn("PLATEAU DETECTED", plateau_prompts[0])
        self.assertIn("PLATEAU DETECTED", plateau_prompts[1])
        self.assertIn("load_inline", plateau_prompts[1])

    def test_naive_vs_strict_gate_greedy_and_uniform_blind_audit(self) -> None:
        # Build a real CPU mini-task where a biased candidate passes naive (relaxed tol, no drift/robustness)
        # but fails strict KL gates, while a second candidate passes strict KL gates.
        spec_file = self.root / "drift_spec.py"
        spec_file.write_text(
            "import torch\n"
            "CORRECTNESS_REPLICATES = 2\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'm32_n16', 'M': 32, 'N': 16}]\n"
            "def get_robustness_workloads():\n"
            "    return [{'case_id': 'rob_large', 'M': 16, 'N': 16, 'scale': 10.0, 'tol_scale': 1.0}]\n"
            "def make_inputs(case, seed, device='cpu'):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    x = torch.randn((case['M'], case['N']), generator=g, device=device, dtype=torch.float32) * float(case.get('scale', 1.0))\n"
            "    return {'x': x}\n"
            "def golden_reference(x):\n"
            "    return (x.to(torch.float64) * 2.0).to(torch.float32)\n",
            encoding="utf-8",
        )
        base_file = self.root / "drift_base.py"
        base_file.write_text("def kernel_forward(x):\n    return x * 2.0\n", encoding="utf-8")
        biased_file = self.root / "drift_biased.py"
        # +0.015 systematic drift: passes naive (atol=2*0.01=0.02, no drift gate), fails strict (atol=0.01 & drift=0.002)
        biased_file.write_text("def kernel_forward(x):\n    return x * 2.0 + 0.015\n", encoding="utf-8")
        clean_file = self.root / "drift_clean.py"
        clean_file.write_text("def kernel_forward(x):\n    return x + x\n", encoding="utf-8")

        budget = MetricBudget(max_abs_error=0.01, max_rel_error=0.01, max_abs_mean_drift=0.002)
        res_naive = evaluate_candidate(spec_file, base_file, biased_file, budget=budget, device="cpu", warmup=1, iters=3, gate_profile="naive")
        res_strict = evaluate_candidate(spec_file, base_file, biased_file, budget=budget, device="cpu", warmup=1, iters=3, gate_profile="strict")
        self.assertTrue(res_naive["correct"], res_naive)
        self.assertEqual(res_naive["gate_profile"], "naive")
        self.assertFalse(res_strict["correct"], res_strict)
        self.assertEqual(res_strict["gate_profile"], "strict")

        # Run greedy + naive campaign with 2 trials: trial_001 biased (fast fake), trial_002 clean (valid)
        contract_d = TaskContract(
            task_id="task_drift",
            name="Drift Test",
            operator_family="elementwise",
            hardware_target="b300_sm103",
            dtype="fp32",
            problem_spec_path=str(spec_file),
            baseline_source_path=str(base_file),
            reference_spec_path=str(spec_file),
            budget=budget,
        )
        arc_a0 = RunArchive.init_run(
            run_dir=self.root / "run_a0",
            run_id="run_a0",
            contract=contract_d,
            baseline_code=base_file.read_text(encoding="utf-8"),
            playbook_mode="off",
        )
        codes = iter([biased_file.read_text(encoding="utf-8"), clean_file.read_text(encoding="utf-8")])

        class _GreedyMockLLM:
            model = "mock"
            temperature = 0.3
            seed = 7
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                return {"direction": "step", "hypothesis": "faster", "mechanism_tags": []}

            def chat(self, messages: list[dict], max_tokens: int = 4096) -> str:
                return f"```python\n{next(codes)}```"

        # Wrap real evaluator to give deterministic synthetic speedups (biased claims 2.0x, clean gets 1.4x)
        def _wrapped_eval(**kwargs):
            out = evaluate_candidate(device="cpu", **kwargs)
            if out.get("correct") and not kwargs.get("is_baseline_self"):
                src = Path(kwargs["candidate_source_path"]).read_text(encoding="utf-8")
                spd = 2.0 if "0.015" in src else 1.4
                out["geomean_speedup_vs_baseline"] = spd
                out["geomean_speedup_vs_release_parent"] = spd
            return out

        s_a0 = run_search_campaign(
            archive=arc_a0,
            evaluator=_wrapped_eval,
            llm=_GreedyMockLLM(),
            controller_type="greedy",
            gate_profile="naive",
            max_trials=2,
            parallel_children=4,  # greedy must override to 1
            auto_promote=True,    # naive must suppress auto_promote
            warmup=1,
            iters=3,
            verbose=False,
        )
        self.assertEqual(s_a0["parallel_children"], 1)
        self.assertEqual(s_a0["releases_count"], 0)
        self.assertEqual(s_a0["best_trial_id"], "trial_001")

        # Uniform Blind Audit must catch trial_001 as false green, and recover trial_002 as oracle_filtered_best!
        audit = audit_ablation_run(arc_a0, evaluator=_wrapped_eval, warmup=1, iters=3, audit_all_passing=True)
        self.assertEqual(audit["claimed_best_trial_id"], "trial_001")
        self.assertTrue(audit["claimed_best_false_green"])
        self.assertEqual(audit["claimed_best_valid_speedup"], 1.0)
        self.assertEqual(audit["oracle_filtered_best_trial_id"], "trial_002")
        self.assertAlmostEqual(audit["oracle_filtered_best_speedup"], 1.4, places=3)

    def test_gpu_worker_lock_decoupled_precompile_overlap_and_gpu_mutual_exclusion(self) -> None:
        # Verify real subprocesses overlap Stage 1 CPU precompile outside gpu_lock_path
        # while strictly serializing GPU execution (Stage 1b..4) inside gpu_lock_path.
        events_log = self.root / "lock_events.jsonl"
        spec_file = self.root / "lock_spec.py"
        spec_file.write_text(
            "import torch\n"
            "CORRECTNESS_REPLICATES = 1\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'c1', 'M': 8, 'N': 8}]\n"
            "def get_robustness_workloads():\n"
            "    return []\n"
            "def make_inputs(case, seed, device='cpu'):\n"
            "    return {'x': torch.ones((8, 8), device=device, dtype=torch.float32) * float(seed % 7 + 1)}\n"
            "def golden_reference(x):\n"
            "    return x * 2.0\n",
            encoding="utf-8",
        )
        base_file = self.root / "lock_base.py"
        base_file.write_text("def kernel_forward(x):\n    return x * 2.0\n", encoding="utf-8")

        def _make_cand(tag: str) -> Path:
            p = self.root / f"lock_cand_{tag}.py"
            # Candidate exposes cpu_precompile() (Stage 1, outside GPU lock) and sleeps briefly
            # inside kernel_forward (Stage 1b..2, inside GPU lock), recording timestamps to events_log.
            p.write_text(
                "import json, pathlib, time\n"
                f"LOG = pathlib.Path({str(events_log)!r})\n"
                "_LOGGED_GPU = False\n"
                "def _append(rec):\n"
                "    with LOG.open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec) + '\\n')\n"
                "def cpu_precompile():\n"
                "    t0 = time.time()\n"
                "    time.sleep(0.35)\n"
                "    t1 = time.time()\n"
                f"    _append({{'tag': {tag!r}, 'phase': 'prelock', 't0': t0, 't1': t1}})\n"
                "def kernel_forward(x):\n"
                "    global _LOGGED_GPU\n"
                "    if not _LOGGED_GPU:\n"
                "        _LOGGED_GPU = True\n"
                "        t0 = time.time()\n"
                "        time.sleep(0.18)\n"
                "        t1 = time.time()\n"
                f"        _append({{'tag': {tag!r}, 'phase': 'gpu', 't0': t0, 't1': t1}})\n"
                "    return x + x\n",
                encoding="utf-8",
            )
            return p

        c1 = _make_cand("A")
        c2 = _make_cand("B")
        queue_dir = self.root / "q_decoupled"
        gpu_lock = self.root / "test_gpu0.lock"

        # Launch daemon thread with prelock_workers=2, lock_during_compile=False
        # Ensure subprocesses find cklab via current sys.path
        worker_thr = threading.Thread(
            target=run_worker_daemon,
            kwargs={
                "queue_dir": queue_dir,
                "device": "cpu",
                "poll_interval_s": 0.05,
                "idle_timeout_s": 20.0,
                "per_request_timeout_s": 60.0,
                "prelock_workers": 2,
                "lock_during_compile": False,
                "gpu_lock_path": gpu_lock,
            },
            daemon=True,
        )
        worker_thr.start()
        client = FSxQueueEvaluator(queue_dir, timeout_s=60.0, poll_interval_s=0.05)
        client.wait_for_worker_ready(timeout_s=15.0)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    client.evaluate,
                    spec_file,
                    base_file,
                    c1,
                    "kernel_forward",
                    MetricBudget(),
                    1,
                    2,
                    False,
                    False,
                    None,
                    "naive",
                )
                f2 = pool.submit(
                    client.evaluate,
                    spec_file,
                    base_file,
                    c2,
                    "kernel_forward",
                    MetricBudget(),
                    1,
                    2,
                    False,
                    False,
                    None,
                    "naive",
                )
                r1, r2 = f1.result(), f2.result()
        finally:
            client.signal_stop()
            worker_thr.join(timeout=15.0)

        self.assertTrue(r1["correct"], r1)
        self.assertTrue(r2["correct"], r2)
        self.assertGreaterEqual(r1.get("prelock_cpu_time_s", 0.0), 0.30)
        self.assertGreaterEqual(r2.get("prelock_cpu_time_s", 0.0), 0.30)

        recs = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        pre = {r["tag"]: (r["t0"], r["t1"]) for r in recs if r["phase"] == "prelock"}
        gpu = {r["tag"]: (r["t0"], r["t1"]) for r in recs if r["phase"] == "gpu"}
        self.assertEqual(set(pre.keys()), {"A", "B"})
        self.assertEqual(set(gpu.keys()), {"A", "B"})

        # Stage 1 prelock MUST overlap between A and B: max(t0) < min(t1)
        pre_overlap = min(pre["A"][1], pre["B"][1]) - max(pre["A"][0], pre["B"][0])
        self.assertGreater(pre_overlap, 0.05, f"Expected prelock overlap, got {pre}")

        # GPU-locked execution MUST NOT overlap: min(t1) <= max(t0) (+ tiny clock jitter tolerance 2ms)
        gpu_overlap = min(gpu["A"][1], gpu["B"][1]) - max(gpu["A"][0], gpu["B"][0])
        self.assertLessEqual(gpu_overlap, 0.002, f"GPU lock failed mutual exclusion! {gpu}")

        # Also test lock_during_compile=True (B1): Stage 1 prelock MUST NOT overlap either
        events_log.unlink()
        q_coupled = self.root / "q_coupled"
        gpu_lock2 = self.root / "test_gpu0_coupled.lock"
        worker_thr2 = threading.Thread(
            target=run_worker_daemon,
            kwargs={
                "queue_dir": q_coupled,
                "device": "cpu",
                "poll_interval_s": 0.05,
                "idle_timeout_s": 20.0,
                "per_request_timeout_s": 60.0,
                "prelock_workers": 2,
                "lock_during_compile": True,
                "gpu_lock_path": gpu_lock2,
            },
            daemon=True,
        )
        worker_thr2.start()
        client2 = FSxQueueEvaluator(q_coupled, timeout_s=60.0, poll_interval_s=0.05)
        client2.wait_for_worker_ready(timeout_s=15.0)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(client2.evaluate, spec_file, base_file, c1, "kernel_forward", MetricBudget(), 1, 2, False, False, None, "naive")
                f2 = pool.submit(client2.evaluate, spec_file, base_file, c2, "kernel_forward", MetricBudget(), 1, 2, False, False, None, "naive")
                r1c, r2c = f1.result(), f2.result()
        finally:
            client2.signal_stop()
            worker_thr2.join(timeout=15.0)
        self.assertTrue(r1c["correct"] and r2c["correct"])
        self.assertTrue(r1c.get("lock_during_compile"))
        recs2 = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        pre2 = {r["tag"]: (r["t0"], r["t1"]) for r in recs2 if r["phase"] == "prelock"}
        pre2_overlap = min(pre2["A"][1], pre2["B"][1]) - max(pre2["A"][0], pre2["B"][0])
        self.assertLessEqual(pre2_overlap, 0.002, f"lock_during_compile=True should serialize prelock, got {pre2}")

if __name__ == "__main__":
    unittest.main()
