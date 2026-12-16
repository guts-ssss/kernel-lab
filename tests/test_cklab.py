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
from cklab.adapters.sol_execbench import compute_sol_score, sanitize_b200_solution
from cklab.cli import main as cli_main
from cklab.gpu_worker import run_worker_daemon
from cklab.hardware_model import estimate_workload_roofline
from cklab.hyperpod import FSxPoolEvaluator, FSxQueueEvaluator
from cklab.llm import LLMClient
from cklab.models import MetricBudget, TaskContract, dump_json
from cklab.monitor import LiveMonitorSession, collect_monitor_snapshot, export_static_monitor
from cklab.playbook import TrajectoryPlaybook, distill_run_to_playbook
from cklab.release_checker import (
    audit_run_releases,
    check_candidate_for_release,
    promote_trial_to_release,
)
from cklab.scaffold import VALID_TEMPLATES, from_torch_module, init_task_scaffold, load_task_config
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

    def test_playbook_strict_dtype_gate_and_high_hurt_retirement(self) -> None:
        pb = TrajectoryPlaybook(self.root / "pb_gates")
        pb.seed_blackwell_hardware_lessons()
        pb.add_cards([
            {
                "card_id": "card_nvfp4_win",
                "card_type": "winning_transition",
                "title": "NVFP4 native scale GEMM",
                "source_run_id": "run_nv",
                "source_task_id": "task_nv",
                "source_trial_id": "trial_001",
                "operator_family": "nvfp4_linear",
                "hardware_target": "b300_sm103",
                "dtype": "nvfp4_bf16",
                "bottleneck_tags": ["sol_execbench", "nvfp4_bf16"],
                "mechanism_tags": ["cublas"],
                "bottleneck_signature": "nvfp4 linear",
                "actionable_pattern": "use cublaslt nvfp4",
                "evidence": {"mean_sol_score": 0.90},
                "speedup_vs_parent": 2.0,
                "speedup_vs_baseline": 5.5,
            },
            {
                "card_id": "card_fp8_good",
                "card_type": "winning_transition",
                "title": "FP8 blockwise Triton GEMM",
                "source_run_id": "run_fp8_a",
                "source_task_id": "task_fp8_a",
                "source_trial_id": "trial_002",
                "operator_family": "fp8_mlp",
                "hardware_target": "b300_sm103",
                "dtype": "fp8_bf16",
                "bottleneck_tags": ["sol_execbench", "fp8_bf16"],
                "mechanism_tags": ["triton"],
                "bottleneck_signature": "fp8 mlp",
                "actionable_pattern": "use triton fp8",
                "evidence": {"mean_sol_score": 0.94},
                "speedup_vs_parent": 1.5,
                "speedup_vs_baseline": 5.7,
            },
            {
                "card_id": "card_fp8_toxic",
                "card_type": "winning_transition",
                "title": "Toxic low-SOL FP8 card",
                "source_run_id": "run_fp8_b",
                "source_task_id": "task_fp8_b",
                "source_trial_id": "trial_003",
                "operator_family": "fp8_moe",
                "hardware_target": "b300_sm103",
                "dtype": "fp8_bf16",
                "bottleneck_tags": ["sol_execbench", "fp8_bf16", "fp8_moe"],
                "mechanism_tags": ["triton"],
                "bottleneck_signature": "fp8 moe",
                "actionable_pattern": "bad pattern",
                "evidence": {"mean_sol_score": 0.43},
                "speedup_vs_parent": 1.1,
                "speedup_vs_baseline": 3.1,
            },
        ])
        for i in range(6):
            pb.record_usage("card_fp8_toxic", "run_x", f"task_x_{i}", f"t{i}", "hurt")
        # Neutral outcomes should keep confidence ~1.0 (not decay to ~0.3)
        for i in range(4):
            pb.record_usage("card_fp8_good", "run_y", "task_y", f"t{i}", "neutral")
        by_id = {c["card_id"]: c for c in pb.list_cards()}
        self.assertGreaterEqual(by_id["card_fp8_good"]["confidence_score"], 0.99)

        res = pb.retrieve(
            operator_family="fp8_moe",
            hardware_target="b300_sm103",
            dtype="fp8_bf16",
            bottleneck_tags=["sol_execbench", "fp8_moe", "fp8_bf16", "memory_bound"],
            query_text="fp8_moe linear",
            strict_dtype_match=True,
            suppress_high_hurt=True,
        )
        win_ids = [c["card_id"] for c in res["winning"]]
        self.assertIn("card_fp8_good", win_ids)
        self.assertNotIn("card_nvfp4_win", win_ids)
        self.assertNotIn("card_fp8_toxic", win_ids)
        # Hardware lessons remain exempt from strict dtype gating
        self.assertTrue(len(res["hardware_lessons"]) >= 1)

    def test_search_compile_self_repair_top4_pinning_and_round_hook(self) -> None:
        spec_file = self.root / "repair_spec.py"
        spec_file.write_text(
            "import torch\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'fast_shape', 'n': 32}, {'case_id': 'slow_shape', 'n': 64}]\n"
            "def get_robustness_workloads():\n"
            "    return [{'case_id': 'rob1', 'n': 17}]\n"
            "def make_inputs(case, seed=0, device='cpu'):\n"
            "    g = torch.Generator(device='cpu').manual_seed(seed)\n"
            "    return (torch.randn((int(case['n']),), generator=g),)\n"
            "def golden_reference(x):\n"
            "    return x.to(torch.float64) * 2.0\n",
            encoding="utf-8",
        )
        base_code = "def kernel_forward(x):\n    return x + x\n"
        base_file = self.root / "repair_base.py"
        base_file.write_text(base_code, encoding="utf-8")
        contract = TaskContract(
            task_id="repair_task",
            name="Compile Repair Task",
            operator_family="elementwise",
            hardware_target="B300_sm103",
            dtype="bf16",
            problem_spec_path=str(spec_file),
            baseline_source_path=str(base_file),
            reference_spec_path=str(spec_file),
        )
        run_dir = self.root / "run_repair"
        arc = RunArchive.init_run(run_dir, "run_repair", contract, base_code, playbook_mode="off")

        # 1. Verify Top-4 elite pinning + slowest-workload-first sorting when archive exceeds max_rows
        base_sha = arc.query_readonly("SELECT source_sha256 FROM trials WHERE trial_id='baseline'")[0]["source_sha256"]
        arc.record_execution("baseline", _make_mock_eval(base_sha, base_sha, cand_ms=1.0, base_ms=1.0), stage="baseline")
        for i in range(1, 10):
            code_i = f"def kernel_forward(x):\n    return x * (2.0 + {i} * 0.0)\n"
            trec = arc.register_trial(code_i, "baseline", f"dir_{i}", f"hyp_{i}")
            spd_ms = 0.25 if i == 1 else (0.30 if i == 2 else 0.90)
            ev = _make_mock_eval(trec["source_sha256"], base_sha, cand_ms=spd_ms, base_ms=1.0)
            # Give slow_shape worse speedup than fast_shape so sorting order is verifiable
            ev["workloads"] = [
                {"case_id": "fast_shape", "candidate_ms": 0.2, "baseline_ms": 1.0, "speedup_vs_baseline": 5.0, "max_abs_error": 0.0, "correct": True, "raw_samples": [{"cand_ms": 0.2, "base_ms": 1.0}]},
                {"case_id": "slow_shape", "candidate_ms": 0.9, "baseline_ms": 1.0, "speedup_vs_baseline": 1.11, "max_abs_error": 0.0, "correct": True, "raw_samples": [{"cand_ms": 0.9, "base_ms": 1.0}]},
            ]
            arc.record_execution(trec["trial_id"], ev, stage="qualification")

        summary_txt = _format_archive_summary(arc, max_rows=3, hardware_telemetry=True)
        self.assertIn("baseline |", summary_txt)
        self.assertIn("trial_001 |", summary_txt)
        self.assertIn("trial_002 |", summary_txt)
        self.assertLess(summary_txt.index("- slow_shape:"), summary_txt.index("- fast_shape:"))

        # 2. Verify 1x compile/JIT self-repair + atomic hash sync + release promotion + on_round_complete
        run_dir2 = self.root / "run_repair_live"
        arc2 = RunArchive.init_run(run_dir2, "run_repair_live", contract, base_code, playbook_mode="off")
        broken_code = "def kernel_forward(x):\n    return undefined_symbol_triggers_compile_err(x)\n"
        fixed_code = "def kernel_forward(x):\n    return x * 2.0\n"

        class RepairFakeLLM:
            model = "fake-repair"
            temperature = 0.0
            seed = 7
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def complete_json(self, prompt: str, system: str = "") -> dict:
                self.total_calls += 1
                return {
                    "analysis": "try vectorized mul",
                    "expansions": [
                        {
                            "parent_id": "baseline",
                            "direction": "vectorized multiply by 2",
                            "hypothesis": "faster than add",
                            "mechanism_tags": ["vectorized_io"],
                            "cited_card_ids": [],
                        }
                    ],
                }

            def chat(self, messages: list[dict[str, str]], max_tokens: int = 8192) -> str:
                self.total_calls += 1
                user_msg = messages[-1]["content"]
                if "COMPILE / JIT SELF-REPAIR REQUIRED" in user_msg:
                    return f"```python\n{fixed_code}```"
                return f"```python\n{broken_code}```"

        def _fake_eval(**kwargs: object) -> dict:
            cand_p = Path(str(kwargs["candidate_source_path"]))
            base_p = Path(str(kwargs["baseline_source_path"]))
            c_txt = cand_p.read_text(encoding="utf-8")
            from cklab.models import sha256_text
            b_sha = sha256_text(base_p.read_text(encoding="utf-8"))
            c_sha = sha256_text(c_txt)
            if kwargs.get("is_baseline_self"):
                return _make_mock_eval(b_sha, b_sha, cand_ms=1.0, base_ms=1.0, cases=["fast_shape", "slow_shape"])
            if "undefined_symbol_triggers_compile_err" in c_txt:
                return {
                    "status": "compile_or_runtime_error",
                    "correct": False,
                    "anti_cheat_pass": True,
                    "robust_verdict": "UNCHECKED",
                    "numerical_gate_verdict": "FAIL",
                    "failure_category": "compile_or_launch",
                    "failure_summary": "NameError: name 'undefined_symbol_triggers_compile_err' is not defined",
                    "candidate_sha256": c_sha,
                    "baseline_sha256": b_sha,
                    "workloads": [],
                }
            return _make_mock_eval(c_sha, b_sha, cand_ms=0.4, base_ms=1.0, cases=["fast_shape", "slow_shape"])

        round_events: list[dict] = []
        res = run_search_campaign(
            archive=arc2,
            evaluator=_fake_eval,
            llm=RepairFakeLLM(),
            max_trials=1,
            parallel_children=1,
            compile_self_repair=True,
            verbose=False,
            on_round_complete=lambda r_idx, info: round_events.append({"r": r_idx, **info}),
        )
        self.assertEqual(res["compile_repairs_used"], 1)
        self.assertEqual(res["compile_repairs_succeeded"], 1)
        self.assertEqual(res["releases_count"], 1)
        self.assertEqual(len(round_events), 1)
        audit = audit_run_releases(arc2)
        self.assertTrue(audit["ok"], f"Audit must pass after compile self-repair hash sync: {audit}")

    def test_fsx_pool_evaluator_failover_and_active_requests_orphan_rescue(self) -> None:
        q0 = self.root / "pool_q0"
        q1 = self.root / "pool_q1"
        for q in (q0, q1):
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True, exist_ok=True)

        # Worker 0 starts DEAD (stale heartbeat), Worker 1 is ALIVE
        dump_json(q0 / "worker_heartbeat.json", {"state": "busy", "epoch": time.time() - 400.0, "active_requests": []})
        dump_json(
            q1 / "worker_heartbeat.json",
            {"state": "busy", "epoch": time.time(), "active_requests": ["req_live_busy"]},
        )

        # Plant a stuck request in dead q0/running and two requests in alive q1/running:
        # one genuinely active (`req_live_busy`) and one genuinely orphaned (`req_orphan`).
        dump_json(q0 / "running" / "req_from_dead.json", {"request_id": "req_from_dead"})
        live_f = q1 / "running" / "req_live_busy.json"
        orphan_f = q1 / "running" / "req_orphan.json"
        dump_json(live_f, {"request_id": "req_live_busy"})
        dump_json(orphan_f, {"request_id": "req_orphan"})
        old_ts = time.time() - 120.0
        import os
        os.utime(live_f, (old_ts, old_ts))
        os.utime(orphan_f, (old_ts, old_ts))

        dead_notifications: list[int] = []
        pool = FSxPoolEvaluator(
            [q0, q1],
            timeout_s=30.0,
            poll_interval_s=0.05,
            alive_stale_s=60.0,
            dead_stale_s=120.0,
            orphan_age_s=30.0,
            relay_interval_s=0.1,
            on_worker_dead=lambda idx, _qd: dead_notifications.append(idx),
        )
        try:
            # First sweep: relay req_from_dead -> q1/pending, rescue req_orphan -> q1/pending, preserve req_live_busy!
            pool.sweep_once()
            self.assertEqual(dead_notifications, [0])
            self.assertTrue((q1 / "pending" / "req_from_dead.json").exists())
            self.assertTrue((q1 / "pending" / "req_orphan.json").exists())
            self.assertTrue(live_f.exists(), "Active request listed in heartbeat must NEVER be rescued as orphan")
            self.assertEqual(pool.relayed_count, 1)
            self.assertEqual(pool.rescued_orphan_count, 1)

            # Simulate q1 completing req_from_dead -> next sweep returns result back to q0/done!
            dump_json(q1 / "done" / "req_from_dead.result.json", {"request_id": "req_from_dead", "correct": True})
            pool.sweep_once()
            self.assertTrue((q0 / "done" / "req_from_dead.result.json").exists())

            # Wait-for-any-ready succeeds immediately with only 1 of 2 workers alive
            ready_cli, hb = pool.wait_for_any_ready(timeout_s=5.0)
            self.assertEqual(ready_cli.queue_dir, q1.resolve())
            self.assertEqual(hb["state"], "busy")
        finally:
            pool.close()

    def test_scaffold_templates_cli_run_status_playbook_tools_and_sol_adapter(self) -> None:
        import torch

        # 1. Verify all 4 scaffold templates generate valid CPU-runnable tasks
        for tpl in VALID_TEMPLATES:
            tdir = self.root / f"tpl_{tpl}"
            info = init_task_scaffold(tdir, template=tpl, name=f"demo_{tpl}", trials=2)
            self.assertTrue((tdir / "cklab.yaml").exists())
            contract, defaults, _ = load_task_config(tdir)
            self.assertEqual(contract.task_id, f"demo_{tpl}")
            self.assertEqual(defaults["trials"], 2)
            ev = evaluate_candidate(
                task_spec_path=Path(contract.problem_spec_path),
                baseline_source_path=Path(contract.baseline_source_path),
                candidate_source_path=Path(contract.baseline_source_path),
                public_entry_symbol=contract.public_entry_symbol,
                budget=contract.budget,
                device="cpu",
                warmup=1,
                iters=2,
                run_robustness=True,
                is_baseline_self=True,
            )
            self.assertTrue(ev["correct"], f"Template {tpl} baseline failed CPU eval: {ev}")
            self.assertEqual(ev["robust_verdict"], "ROBUST")

        # 2. Verify from_torch_module 10-line adapter helper
        spec_hooks = from_torch_module(
            lambda x: torch.relu(x) + 1.0,
            workloads=[{"case_id": "c0", "n": 16}],
            make_inputs=lambda case, seed=0, device="cpu": (torch.randn((case["n"],)),),
        )
        inp = spec_hooks["make_inputs"](spec_hooks["get_workloads"]()[0], seed=0, device="cpu")
        g_out = spec_hooks["golden_reference"](*inp)
        self.assertEqual(g_out.dtype, torch.float64)

        # 3. End-to-end CLI: init-task -> run --dry-run -> run --device cpu -> status -> playbook-doctor & merge
        cli_task = self.root / "cli_op"
        pb_dir = self.root / "cli_pb"
        self.assertEqual(
            cli_main(["init-task", str(cli_task), "--template", "forward", "--name", "cli_rmsnorm", "--trials", "1", "--playbook-dir", str(pb_dir)]),
            0,
        )
        self.assertEqual(cli_main(["run", str(cli_task), "--dry-run"]), 0)

        class StubLLM:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.model = "stub"
                self.temperature = 0.0
                self.seed = 0
                self.total_calls = 0
                self.total_prompt_tokens = 0
                self.total_completion_tokens = 0

            def complete_json(self, prompt: str, system: str = "") -> dict:
                self.total_calls += 1
                return {
                    "analysis": "fuse add and rsqrt",
                    "expansions": [
                        {
                            "parent_id": "baseline",
                            "direction": "fused float32 rmsnorm",
                            "hypothesis": "single pass",
                            "mechanism_tags": ["single_pass_fusion"],
                            "cited_card_ids": [],
                        }
                    ],
                }

            def chat(self, messages: list[dict[str, str]], max_tokens: int = 8192) -> str:
                self.total_calls += 1
                return (
                    "```python\n"
                    "import torch\n"
                    "def kernel_forward(x, residual, weight):\n"
                    "    h = (x + residual).float()\n"
                    "    inv = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6)\n"
                    "    return (h * inv).to(x.dtype) * weight\n"
                    "```\n"
                )

        run_dir = cli_task / "runs" / "cli_rmsnorm_run"
        with mock.patch("cklab.cli.LLMClient", StubLLM):
            rc = cli_main([
                "run", str(cli_task),
                "--device", "cpu",
                "--trials", "1",
                "--parallel", "1",
                "--warmup", "1",
                "--iters", "2",
                "--no-share-monitor",
                "--no-open-browser",
                "--monitor-port", "0",
            ])
        self.assertEqual(rc, 0)
        self.assertTrue((run_dir / "monitor.html").exists())
        self.assertTrue((run_dir / "monitor_session.json").exists())
        final_html = (run_dir / "monitor.html").read_text(encoding="utf-8")
        self.assertIn("const AUTO_RELOAD_S = 0;", final_html)
        self.assertEqual(cli_main(["status", str(run_dir)]), 0)
        self.assertEqual(cli_main(["status", str(run_dir), "--json"]), 0)
        self.assertEqual(cli_main(["playbook-doctor", "--playbook-dir", str(pb_dir)]), 0)
        pb_dst = self.root / "cli_pb_merged"
        self.assertEqual(cli_main(["playbook-merge", "--playbook-dir", str(pb_dst), "--from", str(pb_dir)]), 0)

        # 4. SOL-ExecBench thin adapter checks
        sol_raw = {
            "name": "test_sol",
            "spec": {
                "target_hardware": ["B300"],
                "compile_options": {"cuda_cflags": ["-O3", "-gencode=arch=compute_100f,code=sm_100f"]},
            },
        }
        sol_b200 = sanitize_b200_solution(sol_raw)
        self.assertEqual(sol_b200["spec"]["target_hardware"], ["B200"])
        self.assertIn("-gencode=arch=compute_100a,code=sm_100a", sol_b200["spec"]["compile_options"]["cuda_cflags"])
        self.assertAlmostEqual(compute_sol_score(1.0, 1.0, 0.5), 0.5, places=5)
        self.assertAlmostEqual(compute_sol_score(0.5, 1.0, 0.5), 1.0, places=5)
        self.assertAlmostEqual(compute_sol_score(0.75, 1.0, 0.5), 0.75, places=5)

    def test_live_monitor_session_http_poll_and_auto_refresh_share_sync(self) -> None:
        import urllib.request

        tdir = self.root / "live_mon_task"
        init_task_scaffold(tdir, template="forward", name="live_op", trials=1)
        contract, _, _ = load_task_config(tdir)
        base_code = Path(contract.baseline_source_path).read_text(encoding="utf-8")
        run_dir = self.root / "live_mon_run"
        arc = RunArchive.init_run(run_dir, "live_mon_run", contract, base_code, playbook_mode="off")

        publish_calls: list[dict] = []
        update_calls: list[dict] = []

        class FakeShareMod:
            @staticmethod
            def act_publish(tok: str, **kw: object) -> dict:
                publish_calls.append(dict(kw))
                return {"id": "share_live_123", "url": "https://s.apodex.site/share_live_123"}

            @staticmethod
            def act_update(tok: str, aid: str, **kw: object) -> dict:
                update_calls.append({"aid": aid, **kw})
                return {"id": aid, "url": f"https://s.apodex.site/{aid}"}

        with mock.patch("cklab.monitor._load_apodex_share_client", return_value=(FakeShareMod, "fake-tok")):
            mon = LiveMonitorSession(
                run_dir=run_dir,
                port=0,
                enable_http=True,
                enable_share=True,
                open_browser=False,
                share_reload_s=10,
                title="Live Test",
            )
            info = mon.start()
            try:
                self.assertIsNotNone(info["local_url"])
                self.assertEqual(info["share_url"], "https://s.apodex.site/share_live_123")
                self.assertEqual(len(publish_calls), 1)
                self.assertIn("[LIVE]", publish_calls[0]["title"])
                live_html_on_disk = (run_dir / "monitor.html").read_text(encoding="utf-8")
                self.assertIn("const AUTO_RELOAD_S = 10;", live_html_on_disk)

                # Live localhost HTTP server serves LIVE_MODE=true HTML and /api/snapshot JSON
                with urllib.request.urlopen(info["local_url"] + "/", timeout=5) as r_idx:
                    body_idx = r_idx.read().decode("utf-8")
                self.assertIn("const LIVE_MODE = true;", body_idx)
                with urllib.request.urlopen(info["local_url"] + "/api/snapshot", timeout=5) as r_api:
                    snap_api = json.loads(r_api.read().decode("utf-8"))
                self.assertEqual(len(snap_api["campaigns"]), 1)

                # Register a new trial and sync -> updates the SAME share_id in place
                arc.register_trial(base_code + "\n# v2\n", "baseline", "test_dir", "test_hyp")
                mon.sync(final=False)
                self.assertEqual(len(update_calls), 1)
                self.assertEqual(update_calls[0]["aid"], "share_live_123")
            finally:
                mon.stop()

        # Final stop writes final snapshot with AUTO_RELOAD_S = 0 and strips [LIVE] tag
        self.assertEqual(len(update_calls), 2)
        self.assertEqual(update_calls[-1]["title"], "Live Test")
        final_html = (run_dir / "monitor.html").read_text(encoding="utf-8")
        self.assertIn("const AUTO_RELOAD_S = 0;", final_html)

    def test_adaptive_l2_flush_timing_metadata_and_custom_cmp_inputs(self) -> None:
        from types import SimpleNamespace

        from cklab.verifier import _recommended_l2_flush_bytes

        # L2 flush sizing: >=2x hardware L2 rounded to 64 MiB; 64 MiB floor on CPU.
        self.assertGreaterEqual(_recommended_l2_flush_bytes("cpu"), 64 * 1024 * 1024)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(L2_cache_size=126 * 1024 * 1024),
            ),
        ):
            self.assertEqual(_recommended_l2_flush_bytes("cuda"), 256 * 1024 * 1024)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(L2_cache_size=40 * 1024 * 1024),
            ),
        ):
            self.assertEqual(_recommended_l2_flush_bytes("cuda"), 128 * 1024 * 1024)

        spec_new = self.root / "spec_with_inputs_cmp.py"
        spec_new.write_text(
            "import torch\n"
            "CORRECTNESS_REPLICATES = 1\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'c0', 'N': 16}]\n"
            "def get_robustness_workloads():\n"
            "    return [{'case_id': 'r0', 'N': 8}]\n"
            "def make_inputs(case, seed=0, device='cpu'):\n"
            "    g = torch.Generator(device='cpu').manual_seed(seed)\n"
            "    return {'x': torch.randn(case['N'], generator=g, dtype=torch.float32, device=device)}\n"
            "def golden_reference(x):\n"
            "    return x * 2.0\n"
            "def compare_outputs(c, g, r, *, case, atol, rtol, inputs=None):\n"
            "    assert inputs is not None and 'x' in inputs\n"
            "    ok = bool(torch.allclose(c, inputs['x'] * 2.0, atol=atol, rtol=rtol))\n"
            "    return {'shape_dtype_ok': True, 'finite_ok': True, 'within_tol': ok, "
            "'max_tol_excess': 0.0 if ok else 1.0, 'max_abs_error': 0.0, 'max_rel_error': 0.0, "
            "'rms_error': 0.0, 'signed_mean_drift': 0.0, 'reason': 'ok' if ok else 'bad'}\n",
            encoding="utf-8",
        )
        cand_path = self.root / "cand_ok.py"
        cand_path.write_text("def kernel_forward(x):\n    return x * 2.0\n", encoding="utf-8")

        res = evaluate_candidate(
            task_spec_path=spec_new,
            baseline_source_path=cand_path,
            candidate_source_path=cand_path,
            device="cpu",
            warmup=1,
            iters=3,
            run_robustness=True,
            timing_mode="event",
        )
        self.assertTrue(res["correct"], res)
        self.assertEqual(res["robust_verdict"], "ROBUST")
        self.assertIsNotNone(res.get("aggregate_speedup_vs_baseline"))
        self.assertIsNotNone(res.get("sum_latency_ms"))
        self.assertEqual(res.get("timing_mode"), "cpu_perf_counter")
        self.assertEqual(res.get("l2_flush_mib"), 0.0)
        self.assertEqual(res["workloads"][0].get("timing_mode"), "cpu_perf_counter")
        self.assertEqual(res["workloads"][0].get("l2_flush_mib"), 0.0)

        # Legacy compare_outputs signature without `inputs` remains supported.
        spec_old = self.root / "spec_old_cmp.py"
        spec_old.write_text(
            "import torch\n"
            "CORRECTNESS_REPLICATES = 1\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'c0', 'N': 16}]\n"
            "def get_robustness_workloads():\n"
            "    return [{'case_id': 'r0', 'N': 8}]\n"
            "def make_inputs(case, seed=0, device='cpu'):\n"
            "    g = torch.Generator(device='cpu').manual_seed(seed)\n"
            "    return {'x': torch.randn(case['N'], generator=g, dtype=torch.float32, device=device)}\n"
            "def golden_reference(x):\n"
            "    return x * 2.0\n"
            "def compare_outputs(c, g, r, *, case, atol, rtol):\n"
            "    ok = bool(torch.allclose(c, g, atol=atol, rtol=rtol))\n"
            "    return {'shape_dtype_ok': True, 'finite_ok': True, 'within_tol': ok, "
            "'max_tol_excess': 0.0 if ok else 1.0, 'max_abs_error': 1e-6, 'max_rel_error': 1e-6, "
            "'rms_error': 0.0, 'signed_mean_drift': 0.0, 'reason': 'ok' if ok else 'bad'}\n",
            encoding="utf-8",
        )
        res_old = evaluate_candidate(
            task_spec_path=spec_old,
            baseline_source_path=cand_path,
            candidate_source_path=cand_path,
            device="cpu",
            warmup=1,
            iters=2,
            run_robustness=True,
        )
        self.assertTrue(res_old["correct"], res_old)

        # Unsupported modes fail loudly instead of silently changing measurement semantics.
        with self.assertRaises(ValueError):
            evaluate_candidate(
                task_spec_path=spec_new,
                baseline_source_path=cand_path,
                candidate_source_path=cand_path,
                device="cpu",
                warmup=1,
                iters=1,
                timing_mode="device_auto",
            )

    def test_remote_probe_entry_roundtrip_fail_closed_and_pythonpath(self) -> None:
        import os

        qdir = self.root / "q_probe"
        worker_thread = threading.Thread(
            target=run_worker_daemon,
            kwargs={
                "queue_dir": qdir,
                "device": "cpu",
                "poll_interval_s": 0.05,
                "idle_timeout_s": 30.0,
                "per_request_timeout_s": 60.0,
                "prelock_workers": 1,
                "gpu_lock_path": self.root / "probe.lock",
            },
            daemon=True,
        )
        worker_thread.start()
        qeval = FSxQueueEvaluator(qdir, timeout_s=60.0, poll_interval_s=0.05)
        try:
            qeval.wait_for_worker_ready(timeout_s=15.0)

            # 1. Remote fresh-process probe + promotion + audit, with PYTHONPATH cleared
            #    so worker subprocess PYTHONPATH propagation is actually exercised.
            t1 = self.archive.register_trial(
                code="def kernel_forward(x):\n    return x * 2.0\n",
                source_parent_id="baseline",
                direction="remote probe candidate",
                hypothesis="valid public entry",
            )
            self.archive.record_execution(
                t1["trial_id"],
                _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=0.5, base_ms=1.0),
                stage="qualification",
            )
            with mock.patch.dict(os.environ, {"PYTHONPATH": ""}, clear=False):
                promo = promote_trial_to_release(
                    self.archive,
                    t1["trial_id"],
                    "remote worker verified",
                    entry_probe=qeval.probe_entry,
                )
            self.assertTrue(promo["promoted"], promo)
            self.assertEqual(promo["version_id"], "version_001")
            receipt = json.loads(Path(promo["activation_receipt_path"]).read_text(encoding="utf-8"))
            self.assertTrue(str(receipt["entry_check"].get("probe_mode", "")).startswith("remote_worker:"))
            self.assertTrue(receipt["entry_check"].get("worker_host"))
            with mock.patch.dict(os.environ, {"PYTHONPATH": ""}, clear=False):
                audit = audit_run_releases(self.archive, entry_probe=qeval.probe_entry)
            self.assertTrue(audit["ok"], audit)

            # 2. Worker evaluate path carries timing_mode through the queue payload.
            spec_cpu = self.root / "spec_worker_cpu.py"
            spec_cpu.write_text(
                "import torch\n"
                "CORRECTNESS_REPLICATES = 1\n"
                "def get_workloads():\n"
                "    return [{'case_id': 'c0', 'N': 16}]\n"
                "def get_robustness_workloads():\n"
                "    return [{'case_id': 'r0', 'N': 8}]\n"
                "def make_inputs(case, seed=0, device='cpu'):\n"
                "    g = torch.Generator(device='cpu').manual_seed(seed)\n"
                "    return {'x': torch.randn(case['N'], generator=g, dtype=torch.float32, device=device)}\n"
                "def golden_reference(x):\n"
                "    return x * 2.0\n",
                encoding="utf-8",
            )
            ev = qeval.evaluate(
                task_spec_path=spec_cpu,
                baseline_source_path=Path(t1["source_path"]),
                candidate_source_path=Path(t1["source_path"]),
                public_entry_symbol="kernel_forward",
                budget=self.contract.budget,
                warmup=1,
                iters=2,
                run_robustness=True,
                timing_mode="event",
            )
            self.assertEqual(ev.get("status"), "ok", ev)
            self.assertEqual(ev.get("timing_mode"), "cpu_perf_counter")
            self.assertEqual(ev.get("l2_flush_mib"), 0.0)
            self.assertTrue(ev.get("request_id"))

            # 3. A remote probe returning a non-dict must fail closed (no local fallback).
            t2 = self.archive.register_trial(
                code="def kernel_forward(x):\n    return x + x\n",
                source_parent_id=t1["trial_id"],
                direction="probe returns non-dict",
                hypothesis="must roll back",
            )
            self.archive.record_execution(
                t2["trial_id"],
                _make_mock_eval(t2["source_sha256"], self.base_sha, cand_ms=0.4, base_ms=1.0),
                stage="qualification",
            )
            promo2 = promote_trial_to_release(
                self.archive,
                t2["trial_id"],
                "bad probe",
                entry_probe=lambda *args, **kwargs: None,
            )
            self.assertFalse(promo2["promoted"])
            self.assertEqual(promo2["stage"], "activation_failed_rolled_back")
            self.assertIn("remote_entry_probe_invalid_result", str(promo2.get("entry_check")))
            active = json.loads(self.archive.default_entry_path.read_text(encoding="utf-8"))
            self.assertEqual(active["active_version_id"], "version_001")

            # 4. A real broken import is caught by the remote worker's fresh-process probe.
            t3 = self.archive.register_trial(
                code=(
                    "import nonexistent_module_cklab_probe_test\n"
                    "def kernel_forward(x):\n    return x\n"
                ),
                source_parent_id=t1["trial_id"],
                direction="broken import",
                hypothesis="must roll back",
            )
            self.archive.record_execution(
                t3["trial_id"],
                _make_mock_eval(t3["source_sha256"], self.base_sha, cand_ms=0.3, base_ms=1.0),
                stage="qualification",
            )
            promo3 = promote_trial_to_release(
                self.archive,
                t3["trial_id"],
                "broken import",
                entry_probe=qeval.probe_entry,
            )
            self.assertFalse(promo3["promoted"])
            self.assertEqual(promo3["stage"], "activation_failed_rolled_back")
            active3 = json.loads(self.archive.default_entry_path.read_text(encoding="utf-8"))
            self.assertEqual(active3["active_version_id"], "version_001")
        finally:
            qeval.signal_stop()
            worker_thread.join(timeout=10.0)

    def test_release_parent_race_uses_conservative_current_release_ratio(self) -> None:
        # Promote version_001 at 1.5x vs baseline.
        t1 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x * 2.0\n",
            source_parent_id="baseline",
            direction="parent release",
            hypothesis="1.5x vs baseline",
        )
        self.archive.record_execution(
            t1["trial_id"],
            _make_mock_eval(t1["source_sha256"], self.base_sha, cand_ms=2.0 / 3.0, base_ms=1.0),
            stage="qualification",
        )
        promo1 = promote_trial_to_release(self.archive, t1["trial_id"], "parent 1.5x")
        self.assertTrue(promo1["promoted"], promo1)

        # Candidate is 1.57x vs baseline (~1.047x vs current active release) even though
        # its direct comparison against an older parent reported 1.12x.
        t2 = self.archive.register_trial(
            code="def kernel_forward(x):\n    return x + x\n",
            source_parent_id=t1["trial_id"],
            direction="stale parent candidate",
            hypothesis="direct ratio is stale",
        )
        self.archive.record_execution(
            t2["trial_id"],
            _make_mock_eval(
                t2["source_sha256"],
                self.base_sha,
                cand_ms=0.637,
                base_ms=1.0,
                speedup_vs_rel=1.12,
            ),
            stage="qualification",
        )
        chk = check_candidate_for_release(self.archive, t2["trial_id"])
        self.assertFalse(chk["ok"])
        self.assertLess(chk["speedup_vs_release_parent"], 1.05)
        self.assertTrue(any(r.startswith("meaningful_gain_not_met") for r in chk["reasons"]))

    def test_cuobjdump_parser_extension_discovery_and_multifloat_playbook(self) -> None:
        import types

        from cklab.verifier import _find_extension_so_paths, _parse_cuobjdump_res_usage

        sample = (
            "Resource usage:\n"
            " Function _Z13select_kernelILb1ELi64EEvPKvPvPiii:\n"
            "  REG:168 STACK:256 SHARED:16512 LOCAL:128 CONSTANT[0]:384\n"
            " Function _Z12staged_smem_kPKvPvPiii:\n"
            "  REG:48 STACK:0 SHARED:2048 LOCAL:0 CONSTANT[0]:356\n"
        )
        parsed = _parse_cuobjdump_res_usage(sample)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["n_regs"], 168)
        self.assertEqual(parsed[0]["n_spills"], 384)
        self.assertEqual(parsed[0]["shared_bytes"], 16512)
        self.assertEqual(parsed[0]["backend"], "cuda_cpp")
        self.assertEqual(parsed[1]["n_regs"], 48)
        self.assertEqual(parsed[1]["n_spills"], 0)

        user_so = self.root / "torch_extensions" / "user_ext.so"
        conda_user_so = self.root / "site-packages" / "user_pkg" / "ext.so"
        torch_so = self.root / "site-packages" / "torch" / "_C.so"
        stdlib_so = self.root / "lib" / "python3.12" / "lib-dynload" / "_math.so"
        for p in (user_so, conda_user_so, torch_so, stdlib_so):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake-so")

        ext_mod = types.ModuleType("user_ext")
        ext_mod.__file__ = str(user_so)
        conda_mod = types.ModuleType("conda_user_ext")
        conda_mod.__file__ = str(conda_user_so)
        torch_mod = types.ModuleType("torch_fake")
        torch_mod.__file__ = str(torch_so)
        stdlib_mod = types.ModuleType("math_fake")
        stdlib_mod.__file__ = str(stdlib_so)
        cand_mod = types.ModuleType("cand")
        cand_mod.ext = ext_mod
        cand_mod.conda_ext = conda_mod
        cand_mod.torch_c = torch_mod
        cand_mod.math_c = stdlib_mod
        found = {p.resolve() for p in _find_extension_so_paths(cand_mod)}
        self.assertIn(user_so.resolve(), found)
        self.assertIn(conda_user_so.resolve(), found)
        self.assertNotIn(torch_so.resolve(), found)
        self.assertNotIn(stdlib_so.resolve(), found)

        pb = TrajectoryPlaybook(self.root / "pb_multifloat")
        pb.add_cards(
            [
                {
                    "card_id": "card_fp16_row",
                    "card_type": "winning_transition",
                    "title": "FP16 single-pass row reduction",
                    "source_run_id": "r1",
                    "source_task_id": "t_fp16",
                    "source_trial_id": "trial_001",
                    "operator_family": "norm_activation",
                    "hardware_target": "b300_sm103",
                    "dtype": "fp16",
                    "bottleneck_tags": ["memory_bound", "reduction"],
                    "mechanism_tags": ["triton_jit"],
                    "bottleneck_signature": "row reduction",
                    "actionable_pattern": "single-pass register reduction",
                    "speedup_vs_parent": 1.5,
                    "speedup_vs_baseline": 2.0,
                },
                {
                    "card_id": "card_fp8_other",
                    "card_type": "winning_transition",
                    "title": "FP8 quantized GEMM",
                    "source_run_id": "r2",
                    "source_task_id": "t_fp8",
                    "source_trial_id": "trial_001",
                    "operator_family": "norm_activation",
                    "hardware_target": "b300_sm103",
                    "dtype": "fp8_bf16",
                    "bottleneck_tags": ["memory_bound", "reduction"],
                    "mechanism_tags": ["triton_jit"],
                    "bottleneck_signature": "fp8",
                    "actionable_pattern": "fp8",
                    "speedup_vs_parent": 1.5,
                    "speedup_vs_baseline": 2.0,
                },
            ]
        )
        ret = pb.retrieve(
            operator_family="norm_activation",
            hardware_target="b300_sm103",
            dtype="fp16_fp32",
            bottleneck_tags=["memory_bound", "reduction"],
            query_text="row reduction",
            strict_dtype_match=True,
        )
        winning_ids = [c["card_id"] for c in ret["winning"]]
        self.assertIn("card_fp16_row", winning_ids)
        self.assertNotIn("card_fp8_other", winning_ids)

    def test_readonly_env_whitelist_and_auto_edge_k_dim(self):
        good_code = (
            "import os\n"
            "CUTLASS = os.environ.get('CUTLASS_DIR', '/opt/cutlass')\n"
            "CUDA = os.getenv('CUDA_HOME', '/usr/local/cuda')\n"
            "def kernel_forward(x):\n"
            "    return x\n"
        )
        res_good = static_anti_cheat_check(good_code)
        self.assertTrue(res_good["passed"], res_good)

        self.assertFalse(static_anti_cheat_check("import os\nos.environ['FOO'] = '1'\ndef kernel_forward(x): return x\n")["passed"])
        self.assertFalse(static_anti_cheat_check("import os\ntok = os.environ.get('SECRET_TOKEN')\ndef kernel_forward(x): return x\n")["passed"])
        self.assertFalse(static_anti_cheat_check("import os\ntok = os.getenv('AWS_ACCESS_KEY_ID')\ndef kernel_forward(x): return x\n")["passed"])

        gemm_spec = self.root / "gemm_mnk_spec.py"
        gemm_spec.write_text(
            "import torch\n"
            "CORRECTNESS_REPLICATES = 1\n"
            "def get_workloads():\n"
            "    return [{'case_id': 'g1', 'M': 16, 'N': 16, 'K': 32}]\n"
            "def get_robustness_workloads():\n"
            "    return []\n"
            "def make_inputs(case, seed=0, device='cpu'):\n"
            "    g = torch.Generator().manual_seed(seed)\n"
            "    M, N, K = case['M'], case['N'], case['K']\n"
            "    return {'a': torch.randn((M, K), generator=g), 'b': torch.randn((N, K), generator=g)}\n"
            "def golden_reference(a, b):\n"
            "    return a @ b.T\n",
            encoding="utf-8",
        )
        gemm_base = self.root / "gemm_mnk_base.py"
        gemm_base.write_text("def kernel_forward(a, b):\n    return a @ b.T\n", encoding="utf-8")
        res_full = evaluate_candidate(
            task_spec_path=gemm_spec,
            baseline_source_path=gemm_base,
            candidate_source_path=gemm_base,
            device="cpu",
            warmup=1,
            iters=2,
            run_robustness=True,
            is_baseline_self=True,
        )
        self.assertTrue(res_full["correct"], res_full)
        self.assertEqual(res_full["robust_verdict"], "ROBUST", res_full.get("robustness"))
        self.assertGreaterEqual(res_full["robustness"]["cases_passed"], 3)

        res_screen = evaluate_candidate(
            task_spec_path=gemm_spec,
            baseline_source_path=gemm_base,
            candidate_source_path=gemm_base,
            device="cpu",
            warmup=1,
            iters=2,
            run_robustness=True,
            screen_only=True,
        )
        self.assertEqual(res_screen["status"], "screen_ok")
        self.assertTrue(res_screen["correct"])
        self.assertEqual(res_screen["robust_verdict"], "UNCHECKED")
        self.assertEqual(len(res_screen["workloads"]), 1)
        self.assertIsNone(res_screen["workloads"][0]["candidate_ms"])

    def test_streaming_slot_refill_no_batch_barrier(self):
        import threading
        import time
        from cklab.models import sha256_text
        from cklab.search import run_search_campaign

        contract = TaskContract(
            task_id="test_stream_slots",
            name="Streaming Slot Refill Test",
            operator_family="elementwise",
            hardware_target="cpu",
            dtype="fp32",
            public_entry_symbol="kernel_forward",
            problem_spec_path=str(self.spec_path),
            reference_spec_path=str(self.spec_path),
            baseline_source_path=str(self.base_path),
        )
        archive = RunArchive.init_run(
            self.root / "run_streaming",
            "run_streaming",
            contract,
            self.base_path.read_text(encoding="utf-8"),
            playbook_mode="off",
        )

        events: list[tuple[str, float]] = []
        ev_lock = threading.Lock()
        t0 = time.perf_counter()
        slow_started = threading.Event()
        fast_followup_started_while_slow_running = False
        slow_done = threading.Event()

        class _StreamLLM:
            model = "mock-stream"
            temperature = 0.0
            seed = 0
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def __init__(self) -> None:
                self._n = 0
                self._c = 0
                self._lock = threading.Lock()

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                with self._lock:
                    self.total_calls += 1
                    if self._n == 0:
                        self._n += 2
                        return {
                            "analysis": "initial wave",
                            "expansions": [
                                {"parent_id": "baseline", "direction": "SLOW_BRANCH", "hypothesis": "slow compile"},
                                {"parent_id": "baseline", "direction": "FAST_BRANCH_1", "hypothesis": "fast compile"},
                            ],
                        }
                    self._n += 1
                    return {
                        "analysis": "refill slot",
                        "expansions": [
                            {"parent_id": "baseline", "direction": f"FAST_FOLLOWUP_{self._n}", "hypothesis": "refill"},
                        ],
                    }

            def chat(self, messages: list[dict[str, str]], max_tokens: int = 4096) -> str:
                prompt = messages[-1]["content"]
                with self._lock:
                    self.total_calls += 1
                    self._c += 1
                    cid = self._c
                tag = "SLOW_BRANCH" if "SLOW_BRANCH" in prompt else f"FAST_{cid}"
                return f"```python\n# TAG={tag}\ndef kernel_forward(x):\n    return x * 1.0 + ({cid} * 0.0)\n```"

        def _eval_stream(
            task_spec_path,
            baseline_source_path,
            candidate_source_path,
            public_entry_symbol="kernel_forward",
            budget=None,
            warmup=1,
            iters=1,
            run_robustness=True,
            is_baseline_self=False,
            release_parent_source_path=None,
            gate_profile="strict",
            screen_only=False,
        ):
            nonlocal fast_followup_started_while_slow_running
            code = Path(candidate_source_path).read_text(encoding="utf-8")
            b_sha = sha256_text(Path(baseline_source_path).read_text(encoding="utf-8"))
            c_sha = sha256_text(code)
            if is_baseline_self:
                return _make_mock_eval(cand_sha=c_sha, base_sha=b_sha, cand_ms=1.0, base_ms=1.0)
            if screen_only:
                return {"status": "screen_ok", "screen_only": True, "correct": True, "anti_cheat_pass": True, "robust_verdict": "UNCHECKED", "workloads": []}
            if "TAG=SLOW_BRANCH" in code:
                slow_started.set()
                with ev_lock:
                    events.append(("slow_start", time.perf_counter() - t0))
                time.sleep(0.6)
                slow_done.set()
                with ev_lock:
                    events.append(("slow_end", time.perf_counter() - t0))
                return _make_mock_eval(cand_sha=c_sha, base_sha=b_sha, cand_ms=1.0 / 1.30, base_ms=1.0)
            slow_started.wait(timeout=2.0)
            if "TAG=FAST_3" in code and not slow_done.is_set():
                fast_followup_started_while_slow_running = True
            with ev_lock:
                events.append((f"fast_{code.splitlines()[0]}", time.perf_counter() - t0))
            time.sleep(0.05)
            return _make_mock_eval(cand_sha=c_sha, base_sha=b_sha, cand_ms=1.0 / 1.15, base_ms=1.0)

        summary = run_search_campaign(
            archive=archive,
            evaluator=_eval_stream,
            llm=_StreamLLM(),
            controller_type="llm",
            max_trials=3,
            parallel_children=2,
            auto_promote=False,
            streaming_slots=True,
            fast_screen_enabled=False,
            verbose=False,
        )
        self.assertTrue(summary["streaming_slots"])
        self.assertEqual(summary["trials_executed"], 3)
        self.assertTrue(
            fast_followup_started_while_slow_running,
            f"Expected 3rd child to launch before slow sibling finished; events={events}",
        )

    def test_multiturn_fast_screen_inner_repair_and_grafting(self):
        from cklab.models import sha256_text
        from cklab.search import _compute_per_shape_pareto, _format_archive_summary, run_search_campaign

        contract = TaskContract(
            task_id="test_inner_graft",
            name="Inner Screen Repair & Grafting Test",
            operator_family="gemm",
            hardware_target="B300_sm103",
            dtype="fp16",
            public_entry_symbol="kernel_forward",
            problem_spec_path=str(self.spec_path),
            reference_spec_path=str(self.spec_path),
            baseline_source_path=str(self.base_path),
        )
        archive = RunArchive.init_run(
            self.root / "run_inner_graft",
            "run_inner_graft",
            contract,
            self.base_path.read_text(encoding="utf-8"),
            playbook_mode="off",
        )

        base_code = self.base_path.read_text(encoding="utf-8")
        base_sha = sha256_text(base_code)
        archive.record_execution("baseline", _make_mock_eval(cand_sha=base_sha, base_sha=base_sha, cand_ms=1.0, base_ms=1.0), stage="baseline")

        def _two_shape_eval(code: str, spd_small: float, spd_large: float) -> dict:
            gm = (spd_small * spd_large) ** 0.5
            res = _make_mock_eval(cand_sha=sha256_text(code), base_sha=base_sha, cand_ms=1.0 / gm, base_ms=1.0, cases=["shape_small", "shape_large"])
            res["workloads"] = [
                {
                    "case_id": "shape_small",
                    "correct": True,
                    "candidate_ms": 1.0 / spd_small,
                    "baseline_ms": 1.0,
                    "speedup_vs_baseline": spd_small,
                    "candidate_peak_mb": 10.0,
                    "baseline_peak_mb": 10.0,
                    "max_abs_error": 1e-4,
                    "max_rel_error": 1e-4,
                    "signed_mean_drift": 0.0,
                    "raw_samples": {"candidate_ms": [1.0 / spd_small] * 5, "baseline_ms": [1.0] * 5},
                },
                {
                    "case_id": "shape_large",
                    "correct": True,
                    "candidate_ms": 1.0 / spd_large,
                    "baseline_ms": 1.0,
                    "speedup_vs_baseline": spd_large,
                    "candidate_peak_mb": 10.0,
                    "baseline_peak_mb": 10.0,
                    "max_abs_error": 1e-4,
                    "max_rel_error": 1e-4,
                    "signed_mean_drift": 0.0,
                    "raw_samples": {"candidate_ms": [1.0 / spd_large] * 5, "baseline_ms": [1.0] * 5},
                },
            ]
            return res

        code_a = "# SPECIALIST_SMALL\ndef kernel_forward(x):\n    return x * 1.0\n"
        code_b = "# SPECIALIST_LARGE\ndef kernel_forward(x):\n    return x + 0.0\n"
        t1 = archive.register_trial(code=code_a, source_parent_id="baseline", direction="small specialist", hypothesis="fast small")
        archive.record_execution(t1["trial_id"], _two_shape_eval(code_a, 1.50, 0.90), stage="qualification")
        t2 = archive.register_trial(code=code_b, source_parent_id="baseline", direction="large specialist", hypothesis="fast large")
        archive.record_execution(t2["trial_id"], _two_shape_eval(code_b, 0.90, 1.60), stage="qualification")

        pareto = _compute_per_shape_pareto(archive)
        self.assertTrue(pareto["has_opportunity"], pareto)
        self.assertEqual(pareto["cases"]["shape_small"]["trial_id"], "trial_001")
        self.assertEqual(pareto["cases"]["shape_large"]["trial_id"], "trial_002")
        self.assertAlmostEqual(pareto["grafted_geomean"], (1.50 * 1.60) ** 0.5, places=3)
        summary_txt = _format_archive_summary(archive)
        self.assertIn("CROSS-BRANCH PER-SHAPE GRAFTING OPPORTUNITY", summary_txt)
        self.assertIn("shape_small", summary_txt)
        self.assertIn("shape_large", summary_txt)

        seen_child_prompts: list[str] = []
        full_eval_calls = 0
        screen_calls = 0

        class _GraftRepairLLM:
            model = "mock-graft"
            temperature = 0.0
            seed = 0
            total_calls = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            def __init__(self) -> None:
                self.attempt = 0

            def complete_json(self, user_prompt: str, system: str = "") -> dict:
                self.total_calls += 1
                return {
                    "analysis": "graft small + large specialists",
                    "expansions": [
                        {
                            "parent_id": "trial_002",
                            "donor_ids": ["trial_001"],
                            "direction": "Graft trial_001 small kernel with trial_002 large kernel",
                            "hypothesis": "Reach 1.55x geomean via per-shape dispatch",
                            "mechanism_tags": ["shape_dispatch"],
                        }
                    ],
                }

            def chat(self, messages: list[dict[str, str]], max_tokens: int = 4096) -> str:
                self.total_calls += 1
                self.attempt += 1
                seen_child_prompts.append(messages[-1]["content"])
                if self.attempt == 1:
                    return "```python\n# ATTEMPT=1_COMPILE_ERR\ndef kernel_forward(x):\n    return x\n```"
                if self.attempt == 2:
                    return "```python\n# ATTEMPT=2_NUM_ERR\ndef kernel_forward(x):\n    return x\n```"
                return "```python\n# ATTEMPT=3_GRAFT_OK\ndef kernel_forward(x):\n    return x + 0.0 * 1.0\n```"

        def _eval_graft(
            task_spec_path,
            baseline_source_path,
            candidate_source_path,
            public_entry_symbol="kernel_forward",
            budget=None,
            warmup=1,
            iters=1,
            run_robustness=True,
            is_baseline_self=False,
            release_parent_source_path=None,
            gate_profile="strict",
            screen_only=False,
        ):
            nonlocal full_eval_calls, screen_calls
            code = Path(candidate_source_path).read_text(encoding="utf-8")
            if screen_only:
                screen_calls += 1
                if "ATTEMPT=1_COMPILE_ERR" in code:
                    return {
                        "status": "compile_or_runtime_error",
                        "screen_only": True,
                        "correct": False,
                        "anti_cheat_pass": True,
                        "robust_verdict": "UNCHECKED",
                        "failure_category": "compile_or_launch",
                        "failure_summary": "nvcc error: identifier foo undefined",
                        "workloads": [],
                    }
                if "ATTEMPT=2_NUM_ERR" in code:
                    return {
                        "status": "screen_failed",
                        "screen_only": True,
                        "correct": False,
                        "anti_cheat_pass": True,
                        "robust_verdict": "UNCHECKED",
                        "failure_category": "numerical_accuracy",
                        "failure_summary": "case=shape_small max_abs=2.5e-1",
                        "workloads": [],
                    }
                return {
                    "status": "screen_ok",
                    "screen_only": True,
                    "correct": True,
                    "anti_cheat_pass": True,
                    "robust_verdict": "UNCHECKED",
                    "workloads": [],
                }
            full_eval_calls += 1
            return _two_shape_eval(code, 1.50, 1.60)

        summary = run_search_campaign(
            archive=archive,
            evaluator=_eval_graft,
            llm=_GraftRepairLLM(),
            controller_type="llm",
            max_trials=3,
            parallel_children=1,
            child_max_inner_turns=3,
            fast_screen_enabled=True,
            verbose=False,
        )
        self.assertEqual(screen_calls, 3)
        self.assertEqual(full_eval_calls, 1)
        self.assertEqual(summary["fast_screens_run"], 3)
        self.assertEqual(summary["inner_repairs_used"], 2)
        self.assertEqual(summary["inner_repairs_succeeded"], 1)
        self.assertEqual(summary["graft_trials"], 1)
        self.assertAlmostEqual(summary["best_speedup_vs_baseline"], (1.50 * 1.60) ** 0.5, places=3)
        self.assertIn("SPECIALIST_SMALL", seen_child_prompts[0])
        self.assertIn("CROSS-BRANCH GRAFTING DONORS", seen_child_prompts[0])
        row3 = archive.query_readonly("SELECT donor_ids_json FROM trials WHERE trial_id = 'trial_003'")[0]
        self.assertEqual(json.loads(row3["donor_ids_json"]), ["trial_001"])

if __name__ == "__main__":
    unittest.main()
