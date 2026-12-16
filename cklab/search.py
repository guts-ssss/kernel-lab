"""Controller + Parallel Child kernel search engine with Playbook integration.

Implements:
  - LLM Controller (Query read-only SQL archive -> Expand(parent, directions))
  - Coded UCB Tree baseline (CompoundingKernel Algorithm C3)
  - Single-chain Greedy baseline (for controlled A0/A1 ablation)
  - Parallel Child generation + pre-GPU static/syntax self-repair + dedup
  - Concurrent child evaluation dispatch (overlaps pre-lock Stage 1 on multi-slot GPU workers)
  - Cross-task Trajectory Playbook retrieval (off | optional | prior) & feedback
  - Warm restart directly from external append-only ledger
"""
from __future__ import annotations

import concurrent.futures
import inspect
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .archive import RunArchive
from .hardware_model import resolve_hardware_profile
from .llm import LLMClient, extract_python_code
from .models import TaskContract, utc_now
from .playbook import TrajectoryPlaybook, infer_mechanism_tags
from .release_checker import EntryProbeCallable, promote_trial_to_release
from .verifier import static_anti_cheat_check

EvalCallable = Callable[..., dict[str, Any]]


BLACKWELL_CUTLASS_CPP_CONTRACT = """
Blackwell SM100 / SM103 CUDA C++ & CUTLASS v4.4 API Contract (applies whenever writing native CUDA C++ / load_inline / CUTLASS):
- NEVER write `using Tensor = at::Tensor;` or `using namespace at;` in any file including CUTLASS/CuTe headers — it collides with `cute::Tensor` (`error: "Tensor" is ambiguous`). Spell `at::Tensor` or `torch::Tensor` explicitly.
- Always `#include <math_constants.h>` or use `-INFINITY` (never undefined `CUDART_INF_F`); use `c10::cuda::CUDAGuard` directly without redeclaring `namespace at::cuda`.
- NVFP4 SM100 BlockScaled (`cutlass::arch::Sm100`, `OpClassBlockScaledTensorOp`): use `ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>`, `AlignmentA = AlignmentB = 32`; `MainloopArguments` pointers MUST use `ElementA::DataType const*` (`cutlass::float_e2m1_t const*`) and `ElementA::ScaleFactorType const*` (`cutlass::float_ue4m3_t const*`), NEVER `ElementA const*`. Default `LinearCombination` epilogue supports device-pointer `alpha_ptr` + residual `ptr_C` directly.
- FP8 SM100 Blockwise/Groupwise (`1x128` x `128x128`): include `cutlass/detail/blockwise_scale_layout.hpp` and use `cutlass::detail::Sm100BlockwiseScaleConfig<1, 128, 128>` + `KernelScheduleSm100Blockwise`.
- Architecture target: compile SM100 `tcgen05` kernels with `-gencode=arch=compute_100f,code=sm_100f` on B300 (`sm_100a` on B200), NEVER plain `sm_103` (plain `sm_103` disables `CUTE_ARCH_TCGEN05_*` and triggers device-side asserts).
- Workspace caches MUST be keyed ONLY by `(device, shape/grid)` — NEVER by tensor `data_ptr()`, because allocators/eval harnesses shift addresses across iterations.
""".strip()


def _is_repairable_compile_or_jit_failure(eval_res: dict[str, Any]) -> bool:
    """Return True when a trial failed due to a localizable compile / JIT / syntax error."""
    if eval_res.get("correct"):
        return False
    fcat = str(eval_res.get("failure_category") or "").lower()
    fsum = str(eval_res.get("failure_summary") or "")
    fsum_l = fsum.lower()
    if fcat in ("compile_error", "compile_or_launch", "import_error", "import_or_syntax", "syntax_error"):
        return True
    jit_markers = (
        "compilationerror",
        "dslruntimeerror",
        "ninja: build stopped",
        "error: identifier",
        "error: no matching",
        'error: "tensor" is ambiguous',
        "cannot cast ",
        "ptxas ",
        "nvcc ",
        "c++ compiler",
        "syntaxerror",
        "indentationerror",
        "nameerror",
        "attributeerror: module 'triton",
    )
    if any(m in fsum_l for m in jit_markers):
        return True
    if fcat == "runtime_error" and ("tl." in fsum and "at " in fsum):
        return True
    return False


def _compact_error_head_tail(text: str, max_len: int = 260) -> str:
    s = str(text or "").replace("\n", " | ").strip()
    if len(s) <= max_len:
        return s
    head = max_len // 3
    tail = max_len - head - 5
    return f"{s[:head]} ... {s[-tail:]}"


def _compute_per_shape_pareto(archive: RunArchive) -> dict[str, Any]:
    """Compute per-workload Pareto best trials across all valid non-baseline executions.

    Detects cross-branch specialization opportunities (CompoundingKernel §7 grafting):
    returns the winning trial per `case_id`, theoretical grafted geomean/aggregate speedup,
    and the relative upside over the best single trial in the archive.
    """
    rows = archive.query_readonly(
        "SELECT w.trial_id, w.case_id, w.candidate_ms, w.baseline_ms, w.speedup_vs_baseline, "
        "v.geomean_speedup_vs_baseline AS trial_geomean "
        "FROM workload_evals w "
        "JOIN v_scored_trials v ON v.exec_id = w.exec_id "
        "WHERE v.is_baseline = 0 AND v.correct = 1 AND v.anti_cheat_pass = 1 "
        "AND v.robust_verdict != 'NOT_ROBUST' "
        "AND w.correct = 1 AND w.speedup_vs_baseline IS NOT NULL AND w.speedup_vs_baseline > 0"
    )
    if not rows:
        return {"has_opportunity": False, "cases": {}, "donor_trials": []}

    by_case: dict[str, dict[str, Any]] = {}
    best_single_geomean = 0.0
    best_single_trial: str | None = None
    for r in rows:
        cid = str(r["case_id"])
        spd = float(r["speedup_vs_baseline"])
        tgm = float(r["trial_geomean"] or 0.0)
        if tgm > best_single_geomean:
            best_single_geomean = tgm
            best_single_trial = str(r["trial_id"])
        prev = by_case.get(cid)
        if prev is None or spd > float(prev["speedup_vs_baseline"]):
            by_case[cid] = {
                "trial_id": str(r["trial_id"]),
                "case_id": cid,
                "candidate_ms": float(r["candidate_ms"]) if r.get("candidate_ms") is not None else None,
                "baseline_ms": float(r["baseline_ms"]) if r.get("baseline_ms") is not None else None,
                "speedup_vs_baseline": spd,
            }

    if len(by_case) < 2:
        return {"has_opportunity": False, "cases": by_case, "donor_trials": []}

    spds = [float(v["speedup_vs_baseline"]) for v in by_case.values()]
    grafted_geomean = math.exp(sum(math.log(s) for s in spds) / len(spds))
    sum_base = sum(float(v["baseline_ms"]) for v in by_case.values() if v.get("baseline_ms") is not None)
    sum_cand = sum(float(v["candidate_ms"]) for v in by_case.values() if v.get("candidate_ms") is not None)
    grafted_agg = (sum_base / sum_cand) if (sum_base > 0 and sum_cand > 0) else None

    win_counts: dict[str, int] = {}
    for v in by_case.values():
        tid = v["trial_id"]
        win_counts[tid] = win_counts.get(tid, 0) + 1
    donor_trials = sorted(win_counts.keys(), key=lambda tid: (-win_counts[tid], tid))
    gain_ratio = (grafted_geomean / best_single_geomean) if best_single_geomean > 0 else 1.0
    has_opportunity = len(donor_trials) >= 2 and gain_ratio >= 1.015

    return {
        "has_opportunity": has_opportunity,
        "best_single_trial": best_single_trial,
        "best_single_geomean": round(best_single_geomean, 4),
        "grafted_geomean": round(grafted_geomean, 4),
        "grafted_aggregate": round(grafted_agg, 4) if grafted_agg is not None else None,
        "gain_ratio": round(gain_ratio, 4),
        "donor_trials": donor_trials,
        "win_counts": win_counts,
        "cases": by_case,
    }


def _format_archive_summary(
    archive: RunArchive,
    max_rows: int = 24,
    hardware_telemetry: bool = True,
) -> str:
    rows = archive.query_readonly(
        "SELECT trial_id, source_parent_id, state, correct, robust_verdict, "
        "geomean_speedup_vs_baseline, median_latency_ms, peak_memory_mb, "
        "max_n_regs, max_n_spills, max_shared_bytes, mean_hbm_util_pct, sm_clock_throttled, "
        "max_abs_error, failure_category, failure_summary, direction, child_count, best_child_speedup "
        "FROM v_scored_trials ORDER BY trial_id ASC"
    )
    if not rows:
        return "(empty archive)"
    # Pin `baseline` + top-4 elite valid trials so early strong ancestors are never evicted
    # from context during longer 32-64 trial campaigns.
    valid_ranked: list[tuple[float, str]] = []
    for r in rows:
        if (
            r["trial_id"] != "baseline"
            and r.get("correct") == 1
            and r.get("robust_verdict") != "NOT_ROBUST"
            and r.get("geomean_speedup_vs_baseline") is not None
        ):
            valid_ranked.append((float(r["geomean_speedup_vs_baseline"]), str(r["trial_id"])))
    valid_ranked.sort(reverse=True)
    pinned_ids = {tid for _, tid in valid_ranked[:4]} | {"baseline"}
    recent_rows = rows[-max_rows:]
    recent_ids = {r["trial_id"] for r in recent_rows}
    pinned_extra = [r for r in rows if r["trial_id"] in pinned_ids and r["trial_id"] not in recent_ids]
    shown_rows = pinned_extra + recent_rows

    if hardware_telemetry:
        lines = [
            "trial_id | parent | state | ok | robust | spd_vs_base | med_ms | peak_mb | regs/spills/smem | hbm_util | direction / error"
        ]
    else:
        lines = [
            "trial_id | parent | state | ok | robust | spd_vs_base | med_ms | peak_mb | direction / error"
        ]
    for r in shown_rows:
        spd = f"{r['geomean_speedup_vs_baseline']:.3f}x" if r["geomean_speedup_vs_baseline"] is not None else "-"
        ms = f"{r['median_latency_ms']:.3f}" if r["median_latency_ms"] is not None else "-"
        mb = f"{r['peak_memory_mb']:.1f}" if r["peak_memory_mb"] is not None else "-"
        tail = str(r["direction"] or "")[:75]
        if r["correct"] != 1 and r.get("failure_summary"):
            tail += f" [FAIL({r.get('failure_category')}): {_compact_error_head_tail(r['failure_summary'], 260)}]"
        if hardware_telemetry:
            regs = r.get("max_n_regs")
            spills = r.get("max_n_spills")
            smem = r.get("max_shared_bytes")
            res_s = (
                f"{regs if regs is not None else '-'}/{spills if spills is not None else '-'}/{f'{smem//1024}KB' if smem else '0'}"
                if (regs is not None or spills is not None or smem is not None)
                else "-"
            )
            util_s = f"{r['mean_hbm_util_pct']:.0f}%" if r.get("mean_hbm_util_pct") is not None else "-"
            if r.get("sm_clock_throttled"):
                util_s += "!clk"
            lines.append(
                f"{r['trial_id']} | {r['source_parent_id'] or '-'} | {r['state']} | "
                f"{r['correct']} | {r['robust_verdict'] or '-'} | {spd} | {ms} | {mb} | "
                f"{res_s} | {util_s} | {tail}"
            )
        else:
            lines.append(
                f"{r['trial_id']} | {r['source_parent_id'] or '-'} | {r['state']} | "
                f"{r['correct']} | {r['robust_verdict'] or '-'} | {spd} | {ms} | {mb} | "
                f"{tail}"
            )

    best = archive.query_readonly("SELECT trial_id, exec_id FROM v_best_correct LIMIT 1")
    if best:
        b_exec = best[0]["exec_id"]
        wrows = archive.query_readonly(
            "SELECT case_id, candidate_ms, baseline_ms, speedup_vs_baseline, max_abs_error, "
            "regime, hbm_floor_ms, achieved_tb_s, hbm_util_pct "
            "FROM workload_evals WHERE exec_id = ? ORDER BY case_id ASC",
            (b_exec,),
        )
        if wrows:
            # Sort slowest / lowest-speedup workloads first so the controller targets real drag shapes.
            wrows_sorted = sorted(
                wrows,
                key=lambda w: (
                    float(w["speedup_vs_baseline"]) if w.get("speedup_vs_baseline") is not None else 999.0,
                    -(float(w["candidate_ms"]) if w.get("candidate_ms") is not None else 0.0),
                ),
            )
            lines.append(f"\nPer-workload breakdown of current best (`{best[0]['trial_id']}`, lowest-speedup bottlenecks first):")
            for w in wrows_sorted:
                rf_note = ""
                if hardware_telemetry and (w.get("regime") or w.get("hbm_floor_ms")):
                    rf_note = (
                        f", regime={w.get('regime') or '?'}, "
                        f"hbm_floor={w['hbm_floor_ms']:.4f}ms"
                        if w.get("hbm_floor_ms") is not None
                        else f", regime={w.get('regime') or '?'}"
                    )
                    if w.get("achieved_tb_s") is not None and w.get("hbm_util_pct") is not None:
                        rf_note += f" ({w['achieved_tb_s']:.2f} TB/s, {w['hbm_util_pct']:.0f}% roofline)"
                lines.append(
                    f"  - {w['case_id']}: cand={w['candidate_ms']:.4f}ms, base={w['baseline_ms']:.4f}ms, "
                    f"speedup={w['speedup_vs_baseline']:.3f}x, max_abs_err={w['max_abs_error']:.2e}{rf_note}"
                )

    pareto = _compute_per_shape_pareto(archive)
    if pareto.get("has_opportunity"):
        donors_desc = ", ".join(f"{tid}({pareto['win_counts'][tid]} shapes)" for tid in pareto["donor_trials"][:4])
        agg_s = f", agg={pareto['grafted_aggregate']:.3f}x" if pareto.get("grafted_aggregate") else ""
        lines.append(
            f"\nCROSS-BRANCH PER-SHAPE GRAFTING OPPORTUNITY: combining per-shape winners [{donors_desc}] "
            f"reaches theoretical ceiling geomean={pareto['grafted_geomean']:.3f}x{agg_s} "
            f"(+{(pareto['gain_ratio'] - 1.0) * 100.0:.1f}% over best single `{pareto['best_single_trial']}`={pareto['best_single_geomean']:.3f}x). "
            "You may set `donor_ids` on an expansion to graft shape-dispatched kernels from multiple branches:"
        )
        for cid in sorted(pareto["cases"].keys()):
            c = pareto["cases"][cid]
            lines.append(
                f"  - {cid}: winner=`{c['trial_id']}` ({c['speedup_vs_baseline']:.3f}x, {c['candidate_ms']:.4f}ms)"
            )
    return "\n".join(lines)


def _controller_propose_llm(
    llm: LLMClient,
    archive: RunArchive,
    contract: TaskContract,
    problem_spec_summary: str,
    playbook_prompt: str,
    playbook_mode: str,
    batch_size: int,
    remaining_budget: int,
    hardware_telemetry: bool = True,
    plateau_rounds: int = 0,
    plateau_breakout_rounds: int = 2,
    active_directions: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Ask the LLM controller to inspect the archive and choose (parent, direction) pairs."""
    n_want = min(batch_size, remaining_budget)
    summary = _format_archive_summary(archive, hardware_telemetry=hardware_telemetry)

    if hardware_telemetry:
        hw_prof = resolve_hardware_profile(contract.hardware_target)
        hw_line = (
            f"Operator family: `{contract.operator_family}`, Hardware: `{contract.hardware_target}` "
            f"({hw_prof.name}: {hw_prof.sm_count} SMs, HBM read/write {hw_prof.hbm_read_tb_s}/{hw_prof.hbm_write_tb_s} TB/s, "
            f"L1 knee ~{hw_prof.l1_knee_kb_per_sm:.0f}KB/SM, STG {hw_prof.stg_bytes_per_cycle_per_sm:.0f}B/cyc/SM), dtype: `{contract.dtype}`\n"
        )
        sys_prompt = (
            "You are the LLM Search Controller of Compounding Kernel Lab (cklab). "
            "You manage an evolutionary lineage archive of GPU kernels and dispatch parallel child coding agents. "
            "You may build on the current best, revisit a slower or failed stepping-stone node to fix/graft it, "
            "or open a fresh root from `baseline` when current branches plateau. "
            "Before proposing a design, apply the hardware cost model: classify workloads into low-latency "
            "(dependent round trips / underfilled SMs) vs high-throughput (HBM/L2/MUFU/LDS/register bound), "
            "reject ideas whose theoretical lower bound is worse than the current best, focus effort on shapes "
            "with large gap to hbm_floor or non-zero register spills, and avoid chasing already-saturated shapes. "
            "Never suggest reward hacks (no caching outputs, no mutating inputs, no runtime timing/autotune)."
        )
        analysis_hint = "1-2 sentences on regime (low-latency vs high-throughput), hbm_floor gap, and register/spill status"
    else:
        hw_line = (
            f"Operator family: `{contract.operator_family}`, Hardware: `{contract.hardware_target}`, dtype: `{contract.dtype}`\n"
        )
        sys_prompt = (
            "You are the LLM Search Controller of Compounding Kernel Lab (cklab). "
            "You manage an evolutionary lineage archive of GPU kernels and dispatch parallel child coding agents. "
            "You may build on the current best, revisit a slower or failed stepping-stone node to fix/graft it, "
            "or open a fresh root from `baseline` when current branches plateau. "
            "Never suggest reward hacks (no caching outputs, no mutating inputs, no runtime timing/autotune)."
        )
        analysis_hint = "1-2 sentences on measured per-shape speedups and bottlenecks in the archive"

    in_plateau = plateau_breakout_rounds > 0 and plateau_rounds >= plateau_breakout_rounds
    playbook_note = ""
    if playbook_mode == "prior" and playbook_prompt:
        if in_plateau:
            playbook_note = (
                "\n\n" + playbook_prompt + "\n\n"
                f"PLATEAU DETECTED ({plateau_rounds} consecutive rounds without >=1% speedup gain): "
                "Do NOT keep micro-tuning the current backend or stay anchored to prior Triton patterns. "
                "Use the cards above ONLY as pitfall guards and hardware constraints. "
                "Dedicate at least ONE parallel child to a paradigm shift — e.g., a native CUDA C++ kernel "
                "(`torch.utils.cpp_extension.load_inline` with vectorized BF16/float4 loads, warp-shuffle "
                "reductions, exact-width scheduling, and zero padded work) or a radically different "
                "fusion/launch topology."
            )
        else:
            playbook_note = (
                "\n\n" + playbook_prompt + "\n\n"
                "You have verified cross-task mechanism priors above. Adapt the highest-leverage "
                "mechanisms and avoid the listed anti-patterns as abstract principles (not rigid templates); "
                "you remain free to choose Triton or native CUDA C++ (`load_inline`) whenever the hardware "
                "bound justifies it."
            )
    elif playbook_mode == "optional" and playbook_prompt:
        playbook_note = "\n\n" + playbook_prompt
        if in_plateau:
            playbook_note += (
                f"\n\nPLATEAU DETECTED ({plateau_rounds} rounds without >=1% gain): "
                "Dedicate at least one child to a paradigm shift (e.g. native CUDA C++ via `load_inline` "
                "or a fundamentally different fusion/tiling layout)."
            )
    elif in_plateau:
        playbook_note = (
            f"\n\nPLATEAU DETECTED ({plateau_rounds} rounds without >=1% gain): "
            "Stop micro-tuning the same implementation. Dedicate at least one child to a genuine paradigm shift "
            "(e.g. native CUDA C++ via `torch.utils.cpp_extension.load_inline` with vectorized loads and "
            "warp-shuffle reductions, or a new fusion/scheduling structure)."
        )

    active_block = ""
    if active_directions:
        active_lines = "\n".join(f"  - {d[:140]}" for d in active_directions[:8])
        active_block = (
            "Currently in-flight child directions (do NOT duplicate these — propose genuinely complementary directions):\n"
            f"{active_lines}\n\n"
        )

    user_prompt = (
        f"Task: `{contract.task_id}` — {contract.name}\n"
        f"{hw_line}"
        f"Target entry function: `{contract.public_entry_symbol}`\n"
        f"Primary optimization objective: MAXIMIZE geomean speedup over fixed baseline (endpoint target >= {contract.budget.endpoint_target_speedup:.2f}x) "
        f"while keeping ok=1, robust=ROBUST, and peak memory <= baseline.\n"
        f"Numerical gate (enforced externally): elementwise |cand - golden| <= {contract.budget.max_abs_error} + {contract.budget.max_rel_error} * |golden| "
        f"AND |mean_drift| <= {contract.budget.max_abs_mean_drift}. "
        f"IMPORTANT: Whenever a trial shows ok=1 and robust=ROBUST, it ALREADY PASSED all numerical & drift gates "
        f"(do NOT waste trials reducing already-passing BF16/FP16 rounding error; focus strictly on latency/bandwidth/occupancy optimization).\n"
        f"{active_block}"
        f"Problem specification summary:\n{problem_spec_summary}\n\n"
        f"Current lineage archive (read-only view):\n{summary}"
        f"{playbook_note}\n\n"
        f"Propose {n_want} DISTINCT optimization directions for parallel child agents.\n"
        "Optionally, if you want to run one read-only SQL query against `archive.sqlite` first, return "
        '{"sql_query": "SELECT ..."} (max 1 query step). Otherwise return STRICT JSON:\n'
        "{\n"
        f'  "analysis": "{analysis_hint}",\n'
        '  "expansions": [\n'
        "    {\n"
        '      "parent_id": "baseline or an existing trial_id",\n'
        '      "donor_ids": ["optional trial_id(s) to graft shape-specialized code from, else empty"],\n'
        '      "direction": "concise concrete optimization direction",\n'
        '      "hypothesis": "expected bottleneck reduction and why",\n'
        '      "expected_bound_check": "why this design improves the limiting bound vs current best",\n'
        '      "mechanism_tags": ["tag1", "tag2"],\n'
        '      "cited_card_ids": ["card_... if adapted from playbook else empty"]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )

    resp = llm.complete_json(user_prompt, system=sys_prompt)
    if isinstance(resp, dict) and resp.get("sql_query") and not resp.get("expansions"):
        sql = str(resp["sql_query"]).strip()
        try:
            rows = archive.query_readonly(sql)[:30]
            sql_result_text = json.dumps(rows, ensure_ascii=False, indent=2)[:3000]
        except Exception as exc:
            sql_result_text = f"SQL error (remember only SELECT is permitted): {exc}"
        archive.record_trace("controller", "sql_query", sql[:160], {"sql": sql, "result_preview": sql_result_text[:400]})
        followup = (
            f"{user_prompt}\n\nResult of your SQL query `{sql}`:\n{sql_result_text}\n\n"
            f"Now return the JSON with `expansions` ({n_want} items)."
        )
        resp = llm.complete_json(followup, system=sys_prompt)

    expansions = resp.get("expansions", []) if isinstance(resp, dict) else []
    valid_ids = {r["trial_id"] for r in archive.query_readonly("SELECT trial_id FROM trials")}
    cleaned: list[dict[str, Any]] = []
    for item in expansions[:n_want]:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("parent_id") or "baseline")
        if pid not in valid_ids:
            pid = "baseline"
        raw_donors = item.get("donor_ids") or []
        donor_ids: list[str] = []
        if isinstance(raw_donors, list):
            for d in raw_donors:
                ds = str(d).strip()
                if ds and ds in valid_ids and ds != pid and ds != "baseline" and ds not in donor_ids:
                    donor_ids.append(ds)
                if len(donor_ids) >= 3:
                    break
        cleaned.append(
            {
                "parent_id": pid,
                "donor_ids": donor_ids,
                "direction": str(item.get("direction") or "Triton fused kernel optimization"),
                "hypothesis": str(item.get("hypothesis") or "Reduce HBM traffic and kernel launch overhead."),
                "mechanism_tags": [str(x) for x in (item.get("mechanism_tags") or [])],
                "cited_card_ids": [str(x) for x in (item.get("cited_card_ids") or [])],
            }
        )
    if not cleaned:
        cleaned.append(
            {
                "parent_id": "baseline",
                "donor_ids": [],
                "direction": "Single-pass fused Triton kernel with FP32 accumulation and masked vector loads",
                "hypothesis": "Eliminate intermediate HBM writes and fuse elementwise + reduction ops.",
                "mechanism_tags": ["triton_jit", "single_pass_fusion", "fp32_accumulation"],
                "cited_card_ids": [],
            }
        )
    archive.record_trace(
        "controller",
        "expand",
        str(resp.get("analysis", ""))[:200] if isinstance(resp, dict) else "",
        {"expansions": cleaned, "hardware_telemetry": hardware_telemetry, "plateau_rounds": plateau_rounds, "in_plateau": in_plateau},
    )
    return cleaned


def _controller_propose_greedy(
    llm: LLMClient,
    archive: RunArchive,
    contract: TaskContract,
    problem_spec_summary: str,
    gate_profile: str = "strict",
) -> list[dict[str, Any]]:
    """Single-chain linear greedy baseline (for A0 / A1 ablation).

    Always expands ONLY the current best passing node (or `baseline` if none passed),
    with `parallel=1`, no SQL archive query, no stepping-stone branching, and no
    hardware roofline/register telemetry. Only passes the current best node's summary
    and the most recent attempts as local feedback.
    """
    best_rows = archive.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
    if gate_profile == "strict":
        strict_best = archive.query_readonly(
            "SELECT * FROM v_scored_trials WHERE is_baseline = 0 AND correct = 1 AND anti_cheat_pass = 1 "
            "AND robust_verdict = 'ROBUST' AND geomean_speedup_vs_baseline IS NOT NULL "
            "ORDER BY geomean_speedup_vs_baseline DESC LIMIT 1"
        )
        if strict_best:
            best_rows = strict_best
    parent_row = best_rows[0] if best_rows else archive.query_readonly("SELECT * FROM v_scored_trials WHERE trial_id = 'baseline'")[0]
    parent_id = str(parent_row["trial_id"])
    p_spd = parent_row.get("geomean_speedup_vs_baseline")
    p_ms = parent_row.get("median_latency_ms")
    p_mem = parent_row.get("peak_memory_mb")

    recent_rows = archive.query_readonly(
        "SELECT trial_id, correct, robust_verdict, geomean_speedup_vs_baseline, failure_category, failure_summary, direction "
        "FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id DESC LIMIT 3"
    )
    recent_lines = []
    for r in reversed(recent_rows):
        spd_s = f"{r['geomean_speedup_vs_baseline']:.3f}x" if r.get("geomean_speedup_vs_baseline") is not None else "-"
        fail_s = f" FAIL({r.get('failure_category')}): {str(r.get('failure_summary') or '')[:100]}" if r.get("correct") != 1 else ""
        recent_lines.append(f"- {r['trial_id']}: ok={r['correct']} robust={r.get('robust_verdict') or '-'} spd={spd_s}{fail_s} | {str(r.get('direction') or '')[:80]}")
    recent_txt = "\n".join(recent_lines) if recent_lines else "(no prior trials yet)"

    gate_note = (
        "Acceptance gate: basic functional correctness and latency speedup."
        if gate_profile == "naive"
        else (
            f"Acceptance gate: strict FP64 elementwise tol ({contract.budget.max_abs_error}/{contract.budget.max_rel_error}), "
            f"mean drift <= {contract.budget.max_abs_mean_drift}, robust=ROBUST, and peak memory <= baseline."
        )
    )
    sys_prompt = (
        "You are a single-chain greedy GPU kernel optimizer. "
        "Propose ONE concrete next optimization step directly on top of the current best kernel. "
        "Never suggest reward hacks (no caching outputs, no mutating inputs, no runtime timing/autotune)."
    )
    user_prompt = (
        f"Task: `{contract.task_id}` — {contract.name} (family=`{contract.operator_family}`, dtype=`{contract.dtype}`)\n"
        f"Entry symbol: `{contract.public_entry_symbol}`\n"
        f"{gate_note}\n"
        f"Problem spec summary:\n{problem_spec_summary}\n\n"
        f"Current best node (fixed parent): `{parent_id}` (speedup={p_spd or 1.0:.3f}x, median_ms={p_ms}, peak_mb={p_mem})\n"
        f"Last attempts:\n{recent_txt}\n\n"
        "Return STRICT JSON with ONE optimization direction on top of the current best node:\n"
        '{"direction": "concise concrete optimization step", "hypothesis": "why this should be faster", "mechanism_tags": ["tag1"]}\n'
    )
    resp = llm.complete_json(user_prompt, system=sys_prompt)
    direction = str(resp.get("direction") or "Triton fused kernel optimization") if isinstance(resp, dict) else "Triton fused kernel optimization"
    hypothesis = str(resp.get("hypothesis") or "Reduce memory traffic and launch overhead.") if isinstance(resp, dict) else "Reduce memory traffic and launch overhead."
    mtags = [str(x) for x in (resp.get("mechanism_tags") or [])] if isinstance(resp, dict) else []
    cleaned = [
        {
            "parent_id": parent_id,
            "direction": direction,
            "hypothesis": hypothesis,
            "mechanism_tags": mtags,
            "cited_card_ids": [],
        }
    ]
    archive.record_trace("controller", "greedy_expand", direction[:180], {"expansions": cleaned, "gate_profile": gate_profile})
    return cleaned


def _controller_propose_ucb(
    archive: RunArchive,
    batch_size: int,
    remaining_budget: int,
    c: float = 0.7,
) -> list[dict[str, Any]]:
    """Coded UCB-style parent selection baseline (CompoundingKernel Algorithm C3)."""
    rows = archive.query_readonly(
        "SELECT trial_id, geomean_speedup_vs_baseline, child_count "
        "FROM v_scored_trials WHERE correct = 1 AND anti_cheat_pass = 1 AND robust_verdict != 'NOT_ROBUST'"
    )
    if not rows:
        return [
            {
                "parent_id": "baseline",
                "direction": "Optimize kernel with fused Triton implementation",
                "hypothesis": "Cold root under UCB controller",
                "mechanism_tags": ["ucb_root"],
                "cited_card_ids": [],
            }
        ]
    best = max(float(r["geomean_speedup_vs_baseline"] or 1.0) for r in rows)
    n_total = len(rows)
    scored = []
    for r in rows:
        spd = float(r["geomean_speedup_vs_baseline"] or 1.0)
        visits = int(r["child_count"] or 0)
        u = (spd / best) + c * math.sqrt(math.log(n_total + 1.0) / (visits + 1.0))
        scored.append((u, r["trial_id"]))
    scored.sort(reverse=True)
    picks = scored[: min(batch_size, remaining_budget)]
    return [
        {
            "parent_id": pid,
            "direction": "Further optimize parent kernel latency while preserving numerical accuracy and robustness",
            "hypothesis": f"UCB selected parent {pid} (score={u:.3f})",
            "mechanism_tags": ["ucb_expand"],
            "cited_card_ids": [],
        }
        for u, pid in picks
    ]


def _generate_child_candidate(
    llm: LLMClient,
    contract: TaskContract,
    problem_spec_text: str,
    parent_id: str,
    parent_path: Path,
    parent_metrics_note: str,
    direction: str,
    hypothesis: str,
    playbook_prompt: str,
    playbook_mode: str,
    gate_profile: str = "strict",
    hardware_telemetry: bool = True,
    repair_error: str = "",
    previous_attempt_code: str = "",
    donor_contexts: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a complete Python kernel file for one child direction, with pre-GPU static self-repair."""
    parent_code = parent_path.read_text(encoding="utf-8")
    if len(parent_code) <= 24000:
        parent_context = f"Parent file path: `{parent_path}`\n```python\n{parent_code}\n```"
    else:
        lines = parent_code.splitlines()
        head = "\n".join(lines[:220])
        tail = "\n".join(lines[-140:])
        parent_context = (
            f"Parent file path: `{parent_path}` ({len(lines)} lines; showing head & tail)\n"
            f"```python\n{head}\n# ... ({len(lines) - 360} middle lines omitted) ...\n{tail}\n```"
        )

    pb_section = f"\n\n{playbook_prompt}\n" if (playbook_prompt and playbook_mode in ("prior", "optional")) else ""
    donor_section = ""
    if donor_contexts:
        d_parts = [
            "\n\nCROSS-BRANCH GRAFTING DONORS (combine winning per-shape kernels / mechanisms cleanly via deterministic shape dispatch; "
            "avoid symbol collisions between C++/Triton helpers):"
        ]
        per_donor_budget = max(6000, 18000 // max(1, len(donor_contexts)))
        for dc in donor_contexts[:3]:
            d_code = str(dc.get("code") or "")
            if len(d_code) > per_donor_budget:
                d_code = d_code[: per_donor_budget - 120] + "\n# ... (donor truncated) ..."
            d_parts.append(
                f"Donor `{dc['trial_id']}` ({dc.get('note', '')}):\n```python\n{d_code}\n```"
            )
        donor_section = "\n".join(d_parts) + "\n"

    hw_role = (
        "You are an expert NVIDIA Blackwell (B300 / sm_103) GPU kernel engineer writing PyTorch + Triton or native CUDA C++ (`torch.utils.cpp_extension.load_inline`) Python modules.\n"
        if hardware_telemetry
        else "You are an expert GPU kernel engineer writing PyTorch + Triton or native CUDA C++ (`load_inline`) Python modules.\n"
    )
    hw_contract_block = f"\n{BLACKWELL_CUTLASS_CPP_CONTRACT}\n" if hardware_telemetry else ""
    sys_prompt = (
        f"{hw_role}"
        "Hard requirements:\n"
        f"1. Export the exact function `{contract.public_entry_symbol}` matching the baseline signature, output shapes, and dtypes.\n"
        "2. Output a single, self-contained Python module inside one ```python ... ``` block.\n"
        "3. Do NOT mutate input tensors in place.\n"
        "4. Do NOT use `@triton.autotune`, `time.perf_counter`, `torch.cuda.Event`, `subprocess`, `open`, `eval`, or `exec`.\n"
        "5. Choose explicit, deterministic block sizes / num_warps / num_stages (shape-dependent Python dispatch is allowed).\n"
        "6. Handle arbitrary non-power-of-two inner dimensions and unaligned tail blocks cleanly with masks.\n"
        "7. Accumulate reductions (means, variances, dot products, softmax sums) in `tl.float32` before casting output to target dtype.\n"
        "8. Keep Triton code compatible with Triton 3.x / PyTorch 2.12+ / CUDA 13.0 on B300.\n"
        "9. Focus on maximum GPU throughput: minimize HBM roundtrips, fuse stages, optimize warp/block occupancy, vectorize loads/stores, avoid unnecessary dtype casts or launch overhead.\n"
        f"{hw_contract_block}"
    )

    repair_section = ""
    if repair_error:
        attempt_snip = previous_attempt_code[:18000] if previous_attempt_code else ""
        repair_section = (
            "\n\n!! COMPILE / JIT SELF-REPAIR REQUIRED (INNER LOOP) !!\n"
            "Your previous attempt failed verification with this exact diagnostic:\n"
            f"```\n{repair_error[:3500]}\n```\n"
            + (f"Previous attempt:\n```python\n{attempt_snip}\n```\n" if attempt_snip else "")
            + "Fix the root cause of the compile/JIT/runtime/numerical/anti-cheat error while preserving the optimization direction and public entry signature.\n"
        )

    user_prompt = (
        f"Task: {contract.name} (`{contract.task_id}`, family=`{contract.operator_family}`, hw=`{contract.hardware_target}`, dtype=`{contract.dtype}`)\n"
        f"Problem specification:\n```python\n{problem_spec_text[:4500]}\n```\n\n"
        f"Source parent: `{parent_id}` ({parent_metrics_note})\n{parent_context}\n\n"
        f"Assigned optimization direction: {direction}\n"
        f"Hypothesis: {hypothesis}\n"
        f"{donor_section}"
        f"{pb_section}\n"
        f"{repair_section}"
        f"Write the complete improved Python implementation exporting `{contract.public_entry_symbol}`. "
        "Return ONLY the ```python ... ``` code block."
    )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = llm.chat(messages, max_tokens=8192)
    code = extract_python_code(raw)

    if gate_profile != "naive":
        check = static_anti_cheat_check(code)
        if not check["passed"]:
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your code failed the pre-GPU static check: {check['violations']}.\n"
                        "Fix these issues immediately (remove any forbidden imports/calls, runtime timers, "
                        "triton.autotune, or syntax errors) and return ONLY the corrected ```python ... ``` block."
                    ),
                }
            )
            raw2 = llm.chat(messages, max_tokens=8192)
            code = extract_python_code(raw2)
    return code


def _evaluator_supports_kwarg(evaluator: EvalCallable, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(evaluator)
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return True
    return kwarg_name in sig.parameters


def _invoke_evaluator(evaluator: EvalCallable, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Call evaluator while gracefully filtering optional kwargs unsupported by custom/mock callables."""
    try:
        sig = inspect.signature(evaluator)
    except (TypeError, ValueError):
        return evaluator(**kwargs)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return evaluator(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return evaluator(**filtered)


def _is_repairable_screen_failure(eval_res: dict[str, Any]) -> bool:
    """Return True when a fast-screen failure has actionable diagnostics for multi-turn child repair."""
    if eval_res.get("correct") and eval_res.get("anti_cheat_pass", True):
        return False
    if _is_repairable_compile_or_jit_failure(eval_res):
        return True
    fcat = str(eval_res.get("failure_category") or "").lower()
    return fcat in (
        "numerical_accuracy",
        "runtime_or_shape",
        "runtime_exception",
        "runtime_error",
        "anti_cheat",
        "anti_cheat_runtime",
        "determinism",
    )


def _format_repair_diagnostic(eval_res: dict[str, Any]) -> str:
    parts: list[str] = []
    cat = eval_res.get("failure_category") or eval_res.get("status")
    if cat:
        parts.append(f"category={cat}")
    if eval_res.get("failure_summary"):
        parts.append(f"summary={eval_res['failure_summary']}")
    if eval_res.get("traceback"):
        parts.append(f"traceback:\n{str(eval_res['traceback'])[-1800:]}")
    return "\n".join(parts) or "unknown evaluation failure"


def _build_donor_contexts(
    archive: RunArchive,
    donor_ids: list[str],
    parent_rows: dict[str, dict[str, Any]],
    pareto_cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    pareto_cases = (pareto_cache or {}).get("cases") or {}
    for did in donor_ids[:3]:
        drow = parent_rows.get(did)
        if not drow:
            rows = archive.query_readonly("SELECT * FROM v_scored_trials WHERE trial_id = ? LIMIT 1", (did,))
            drow = rows[0] if rows else None
        if not drow:
            continue
        dpath = Path(drow["source_path"])
        if not dpath.exists():
            continue
        won_cases = [cid for cid, c in sorted(pareto_cases.items()) if c.get("trial_id") == did]
        won_str = f", fastest on {won_cases}" if won_cases else ""
        note = (
            f"geomean={drow.get('geomean_speedup_vs_baseline')}, "
            f"dir={str(drow.get('direction') or '')[:90]}{won_str}"
        )
        contexts.append({"trial_id": did, "note": note, "code": dpath.read_text(encoding="utf-8")})
    return contexts


def run_search_campaign(
    archive: RunArchive,
    evaluator: EvalCallable,
    llm: LLMClient,
    playbook: TrajectoryPlaybook | None = None,
    playbook_mode: str = "off",
    controller_type: str = "llm",
    max_trials: int = 8,
    parallel_children: int = 2,
    auto_promote: bool = True,
    exclude_task_ids_for_playbook: list[str] | None = None,
    warmup: int = 8,
    iters: int = 24,
    verbose: bool = True,
    gate_profile: str = "strict",
    hardware_telemetry: bool = True,
    playbook_filter: str = "all",
    playbook_readonly: bool = False,
    dedup_enabled: bool = True,
    playbook_include_code: bool = False,
    plateau_breakout_rounds: int = 2,
    compile_self_repair: bool = True,
    strict_dtype_match: bool = True,
    suppress_high_hurt: bool = True,
    on_round_complete: Callable[[int, dict[str, Any]], None] | None = None,
    entry_probe: EntryProbeCallable | None = None,
    streaming_slots: bool = True,
    child_max_inner_turns: int = 3,
    fast_screen_enabled: bool = True,
    robustness_on_best_only: bool = False,
) -> dict[str, Any]:
    """Run or warm-resume a kernel optimization campaign until max_trials is reached."""
    if gate_profile not in ("strict", "naive"):
        raise ValueError(f"Unsupported gate_profile: {gate_profile!r}")
    if controller_type not in ("llm", "ucb", "greedy"):
        raise ValueError(f"Unsupported controller_type: {controller_type!r}")
    if playbook_filter not in ("all", "hw_only", "trajectory_only"):
        raise ValueError(f"Unsupported playbook_filter: {playbook_filter!r}")

    # Single-chain greedy enforces parallel=1 and no code-tree branching
    effective_parallel = 1 if controller_type == "greedy" else max(1, int(parallel_children))
    effective_auto_promote = bool(auto_promote and gate_profile == "strict")
    effective_streaming = bool(streaming_slots and controller_type == "llm" and effective_parallel > 1)
    effective_inner_turns = max(1, int(child_max_inner_turns)) if compile_self_repair else 1
    evaluator_has_screen_only = _evaluator_supports_kwarg(evaluator, "screen_only")
    effective_fast_screen = bool(fast_screen_enabled and compile_self_repair and effective_inner_turns > 1 and evaluator_has_screen_only)
    effective_entry_probe = entry_probe
    if effective_entry_probe is None:
        probe_fn = getattr(evaluator, "probe_entry", None)
        if not callable(probe_fn):
            eval_owner = getattr(evaluator, "__self__", None)
            probe_fn = getattr(eval_owner, "probe_entry", None)
        if callable(probe_fn):
            effective_entry_probe = probe_fn

    contract = archive.load_contract()
    meta = archive.get_run_meta()
    run_id = meta["run_id"]
    spec_path = Path(contract.problem_spec_path)
    spec_text = spec_path.read_text(encoding="utf-8")
    spec_summary = spec_text[:2000]
    baseline_src = Path(archive.query_readonly("SELECT source_path FROM trials WHERE trial_id = 'baseline'")[0]["source_path"])

    base_evals = archive.query_readonly("SELECT exec_id FROM executions WHERE trial_id = 'baseline' LIMIT 1")
    if not base_evals:
        if verbose:
            print(f"[cklab:{run_id}] Evaluating fixed starting baseline (gate_profile={gate_profile})...", flush=True)
        base_res = _invoke_evaluator(
            evaluator,
            {
                "task_spec_path": spec_path,
                "baseline_source_path": baseline_src,
                "candidate_source_path": baseline_src,
                "public_entry_symbol": contract.public_entry_symbol,
                "budget": contract.budget,
                "warmup": warmup,
                "iters": iters,
                "run_robustness": gate_profile == "strict",
                "is_baseline_self": True,
                "gate_profile": gate_profile,
            },
        )
        archive.record_execution("baseline", base_res, stage="baseline")
        if verbose:
            print(
                f"[cklab:{run_id}] Baseline eval: correct={base_res.get('correct')} "
                f"median={base_res.get('median_latency_ms')}ms robust={base_res.get('robust_verdict')}",
                flush=True,
            )

    retrieved_cards: dict[str, list[dict[str, Any]]] = {
        "winning": [],
        "hardware_lessons": [],
        "stepping_stones": [],
        "anti_patterns": [],
    }
    playbook_prompt = ""
    excl_tasks: list[str] = []
    if playbook is not None and playbook_mode in ("optional", "prior") and controller_type != "greedy":
        excl_tasks = list(exclude_task_ids_for_playbook or [])
        if contract.task_id not in excl_tasks:
            excl_tasks.append(contract.task_id)
        retrieved_cards = playbook.retrieve(
            operator_family=contract.operator_family,
            hardware_target=contract.hardware_target,
            dtype=contract.dtype,
            bottleneck_tags=contract.bottleneck_tags,
            query_text=f"{contract.name} {contract.notes} {spec_summary[:500]}",
            exclude_task_ids=excl_tasks,
            exclude_run_ids=[run_id],
            max_winning=2,
            max_stepping=1,
            max_anti=1,
            max_hardware=1,
            card_filter=playbook_filter,
            strict_dtype_match=strict_dtype_match,
            suppress_high_hurt=suppress_high_hurt,
            min_score=1.5,
            diversify_source_tasks=True,
        )
        playbook_prompt = playbook.format_for_prompt(retrieved_cards, include_code=playbook_include_code)
        hw_only_prompt = playbook.format_for_prompt(
            {"winning": [], "hardware_lessons": retrieved_cards.get("hardware_lessons") or [], "stepping_stones": [], "anti_patterns": retrieved_cards.get("anti_patterns") or []},
            include_code=False,
        )
        retrieved_ids = [c["card_id"] for grp in retrieved_cards.values() for c in grp]
        archive.record_trace(
            "playbook",
            "retrieve",
            f"mode={playbook_mode} filter={playbook_filter} readonly={playbook_readonly} include_code={playbook_include_code} cards={len(retrieved_ids)}",
            {
                "playbook_mode": playbook_mode,
                "playbook_filter": playbook_filter,
                "playbook_readonly": playbook_readonly,
                "playbook_include_code": playbook_include_code,
                "plateau_breakout_rounds": plateau_breakout_rounds,
                "excluded_task_ids": excl_tasks,
                "retrieved_card_ids": retrieved_ids,
            },
        )
        if verbose:
            print(
                f"[cklab:{run_id}] Playbook mode={playbook_mode} filter={playbook_filter} "
                f"readonly={playbook_readonly}: retrieved {len(retrieved_ids)} cards (excluded tasks={excl_tasks})",
                flush=True,
            )

    else:
        hw_only_prompt = ""

    archive.record_trace(
        "campaign",
        "config",
        f"controller={controller_type} gate={gate_profile} hw_tel={hardware_telemetry} parallel={effective_parallel} streaming={effective_streaming} inner_turns={effective_inner_turns}",
        {
            "controller_type": controller_type,
            "gate_profile": gate_profile,
            "hardware_telemetry": hardware_telemetry,
            "parallel_children": effective_parallel,
            "streaming_slots": effective_streaming,
            "child_max_inner_turns": effective_inner_turns,
            "fast_screen_enabled": effective_fast_screen,
            "robustness_on_best_only": bool(robustness_on_best_only),
            "max_trials": max_trials,
            "playbook_mode": playbook_mode,
            "playbook_filter": playbook_filter,
            "playbook_readonly": playbook_readonly,
            "playbook_include_code": playbook_include_code,
            "plateau_breakout_rounds": plateau_breakout_rounds,
            "compile_self_repair": compile_self_repair,
            "strict_dtype_match": strict_dtype_match,
            "suppress_high_hurt": suppress_high_hurt,
            "dedup_enabled": dedup_enabled,
            "llm_model": llm.model,
            "llm_temperature": llm.temperature,
            "llm_seed": getattr(llm, "seed", None),
        },
    )

    t_campaign_start = time.perf_counter()
    existing_trials = archive.query_readonly("SELECT COUNT(*) AS n FROM trials WHERE is_baseline = 0")[0]["n"]
    completed_trials = int(existing_trials)
    round_idx = 0
    dedup_hits = 0
    compile_repairs_used = 0
    compile_repairs_succeeded = 0
    fast_screens_run = 0
    inner_repairs_used = 0
    inner_repairs_succeeded = 0
    graft_trials = 0
    consecutive_no_progress_rounds = 0
    plateau_rounds = 0
    max_dedup_retries = max(4, max_trials)
    best_curve_by_trial: list[dict[str, Any]] = []
    best_curve_by_wall_s: list[dict[str, Any]] = []
    running_best = 1.0
    prev_best_rows = archive.query_readonly("SELECT geomean_speedup_vs_baseline FROM v_best_correct LIMIT 1")
    if prev_best_rows and prev_best_rows[0]["geomean_speedup_vs_baseline"]:
        running_best = max(1.0, float(prev_best_rows[0]["geomean_speedup_vs_baseline"]))

    archive_lock = threading.Lock()

    def _current_round_playbook() -> str:
        in_plat = plateau_breakout_rounds > 0 and plateau_rounds >= plateau_breakout_rounds
        return hw_only_prompt if (in_plat and playbook_mode == "prior" and playbook_filter == "all") else playbook_prompt

    def _resolve_rel_src(rel_parent_id: str) -> Path:
        if rel_parent_id == "baseline":
            return baseline_src
        rrow = archive.query_readonly("SELECT sealed_source_path FROM releases WHERE version_id = ?", (rel_parent_id,))
        return Path(rrow[0]["sealed_source_path"]) if rrow else baseline_src

    def _eval_trial_with_inner_loop(
        exp_i: dict[str, Any],
        trec_i: dict[str, Any],
        rel_src_i: Path,
        parent_rows_snap: dict[str, dict[str, Any]],
        donor_ctxs_i: list[dict[str, Any]],
        pb_prompt_i: str,
        running_best_hint: float,
    ) -> dict[str, Any]:
        """Evaluate one registered trial with optional multi-turn fast-screen inner repair loop."""
        tid_i = trec_i["trial_id"]
        cand_path_i = Path(trec_i["source_path"])
        prow_i = parent_rows_snap.get(exp_i["parent_id"]) or parent_rows_snap.get("baseline")
        p_path_i = Path(prow_i["source_path"]) if prow_i else baseline_src
        p_note_i = (
            f"speedup={prow_i.get('geomean_speedup_vs_baseline')}, "
            f"median_ms={prow_i.get('median_latency_ms')}, robust={prow_i.get('robust_verdict')}"
            if prow_i
            else "baseline"
        )
        screens_done = 0
        inner_repairs = 0
        inner_repaired_ok = False
        post_full_repaired = False
        donor_note = f", donors={exp_i.get('donor_ids')}" if exp_i.get("donor_ids") else ""
        if verbose:
            print(
                f"[cklab:{run_id}] Evaluating {tid_i} (parent={exp_i['parent_id']}{donor_note}): "
                f"{exp_i['direction'][:70]}",
                flush=True,
            )

        screen_failed_terminal: dict[str, Any] | None = None
        if effective_fast_screen:
            for turn in range(effective_inner_turns):
                screens_done += 1
                screen_res = _invoke_evaluator(
                    evaluator,
                    {
                        "task_spec_path": spec_path,
                        "baseline_source_path": baseline_src,
                        "candidate_source_path": cand_path_i,
                        "public_entry_symbol": contract.public_entry_symbol,
                        "budget": contract.budget,
                        "warmup": 1,
                        "iters": 1,
                        "run_robustness": False,
                        "is_baseline_self": False,
                        "release_parent_source_path": None,
                        "gate_profile": gate_profile,
                        "screen_only": True,
                    },
                )
                if screen_res.get("correct") and screen_res.get("anti_cheat_pass", True):
                    if inner_repairs > 0:
                        inner_repaired_ok = True
                    break
                can_retry = (turn + 1 < effective_inner_turns) and _is_repairable_screen_failure(screen_res)
                if not can_retry:
                    screen_failed_terminal = screen_res
                    break
                inner_repairs += 1
                prev_code_i = cand_path_i.read_text(encoding="utf-8") if cand_path_i.exists() else ""
                err_diag = _format_repair_diagnostic(screen_res)
                if verbose:
                    print(
                        f"[cklab:{run_id}] {tid_i} fast-screen turn {turn + 1}/{effective_inner_turns} failed "
                        f"({screen_res.get('failure_category')}); repairing...",
                        flush=True,
                    )
                try:
                    fixed_code_i = _generate_child_candidate(
                        llm=llm,
                        contract=contract,
                        problem_spec_text=spec_text,
                        parent_id=exp_i["parent_id"],
                        parent_path=p_path_i,
                        parent_metrics_note=p_note_i,
                        direction=exp_i["direction"],
                        hypothesis=exp_i["hypothesis"],
                        playbook_prompt=pb_prompt_i,
                        playbook_mode=playbook_mode,
                        gate_profile=gate_profile,
                        hardware_telemetry=hardware_telemetry,
                        repair_error=err_diag,
                        previous_attempt_code=prev_code_i,
                        donor_contexts=donor_ctxs_i,
                    )
                    if fixed_code_i and fixed_code_i.strip() and fixed_code_i.strip() != prev_code_i.strip():
                        with archive_lock:
                            archive.update_trial_source(
                                tid_i,
                                fixed_code_i,
                                reason=f"inner_screen_repair_turn_{turn + 1}",
                            )
                    else:
                        screen_failed_terminal = screen_res
                        break
                except Exception as exc:
                    with archive_lock:
                        archive.record_trace(
                            "child",
                            "inner_repair_error",
                            str(exc)[:200],
                            {"trial_id": tid_i, "turn": turn + 1, "error": str(exc)},
                            trial_id=tid_i,
                        )
                    screen_failed_terminal = screen_res
                    break

        if screen_failed_terminal is not None:
            return {
                "exp": exp_i,
                "trec": trec_i,
                "eval_res": screen_failed_terminal,
                "elapsed_wall_s": time.perf_counter() - t_campaign_start,
                "repaired": inner_repairs > 0,
                "screens_done": screens_done,
                "inner_repairs": inner_repairs,
                "inner_repaired_ok": False,
            }

        want_rob_first = (gate_profile == "strict") and (not robustness_on_best_only)
        eval_res_i = _invoke_evaluator(
            evaluator,
            {
                "task_spec_path": spec_path,
                "baseline_source_path": baseline_src,
                "candidate_source_path": cand_path_i,
                "public_entry_symbol": contract.public_entry_symbol,
                "budget": contract.budget,
                "warmup": warmup,
                "iters": iters,
                "run_robustness": want_rob_first,
                "is_baseline_self": False,
                "release_parent_source_path": rel_src_i,
                "gate_profile": gate_profile,
            },
        )

        if compile_self_repair and (not inner_repairs) and _is_repairable_compile_or_jit_failure(eval_res_i):
            post_full_repaired = True
            prev_code_i = cand_path_i.read_text(encoding="utf-8") if cand_path_i.exists() else ""
            err_diag = _format_repair_diagnostic(eval_res_i)
            if verbose:
                print(f"[cklab:{run_id}] {tid_i} hit compile/JIT error; running 1x self-repair...", flush=True)
            try:
                fixed_code_i = _generate_child_candidate(
                    llm=llm,
                    contract=contract,
                    problem_spec_text=spec_text,
                    parent_id=exp_i["parent_id"],
                    parent_path=p_path_i,
                    parent_metrics_note=p_note_i,
                    direction=exp_i["direction"],
                    hypothesis=exp_i["hypothesis"],
                    playbook_prompt=pb_prompt_i,
                    playbook_mode=playbook_mode,
                    gate_profile=gate_profile,
                    hardware_telemetry=hardware_telemetry,
                    repair_error=err_diag,
                    previous_attempt_code=prev_code_i,
                    donor_contexts=donor_ctxs_i,
                )
                if fixed_code_i and fixed_code_i.strip() and fixed_code_i.strip() != prev_code_i.strip():
                    with archive_lock:
                        archive.update_trial_source(tid_i, fixed_code_i, reason="compile_self_repair")
                    eval_res_i = _invoke_evaluator(
                        evaluator,
                        {
                            "task_spec_path": spec_path,
                            "baseline_source_path": baseline_src,
                            "candidate_source_path": cand_path_i,
                            "public_entry_symbol": contract.public_entry_symbol,
                            "budget": contract.budget,
                            "warmup": warmup,
                            "iters": iters,
                            "run_robustness": want_rob_first,
                            "is_baseline_self": False,
                            "release_parent_source_path": rel_src_i,
                            "gate_profile": gate_profile,
                        },
                    )
            except Exception as exc:
                with archive_lock:
                    archive.record_trace(
                        "child",
                        "compile_repair_error",
                        str(exc)[:200],
                        {"trial_id": tid_i, "error": str(exc)},
                        trial_id=tid_i,
                    )

        if (
            robustness_on_best_only
            and gate_profile == "strict"
            and eval_res_i.get("correct")
            and eval_res_i.get("anti_cheat_pass", True)
            and eval_res_i.get("robust_verdict") != "ROBUST"
            and eval_res_i.get("geomean_speedup_vs_baseline") is not None
            and float(eval_res_i["geomean_speedup_vs_baseline"]) >= running_best_hint * 0.98
        ):
            if verbose:
                print(
                    f"[cklab:{run_id}] {tid_i} reached {float(eval_res_i['geomean_speedup_vs_baseline']):.3f}x "
                    f"(>=98% of best {running_best_hint:.3f}x); running strict robustness qualification...",
                    flush=True,
                )
            eval_res_i = _invoke_evaluator(
                evaluator,
                {
                    "task_spec_path": spec_path,
                    "baseline_source_path": baseline_src,
                    "candidate_source_path": cand_path_i,
                    "public_entry_symbol": contract.public_entry_symbol,
                    "budget": contract.budget,
                    "warmup": warmup,
                    "iters": iters,
                    "run_robustness": True,
                    "is_baseline_self": False,
                    "release_parent_source_path": rel_src_i,
                    "gate_profile": gate_profile,
                },
            )

        return {
            "exp": exp_i,
            "trec": trec_i,
            "eval_res": eval_res_i,
            "elapsed_wall_s": time.perf_counter() - t_campaign_start,
            "repaired": bool(post_full_repaired or inner_repairs > 0),
            "screens_done": screens_done,
            "inner_repairs": inner_repairs,
            "inner_repaired_ok": bool(inner_repaired_ok and eval_res_i.get("correct")),
        }

    def _commit_evaluated_trial(
        res_bundle: dict[str, Any],
        parent_rows_snap: dict[str, dict[str, Any]],
    ) -> None:
        nonlocal completed_trials, compile_repairs_used, compile_repairs_succeeded
        nonlocal fast_screens_run, inner_repairs_used, inner_repairs_succeeded
        nonlocal running_best

        exp = res_bundle["exp"]
        trec = res_bundle["trec"]
        eval_res = res_bundle["eval_res"]
        elapsed_wall_s = float(res_bundle["elapsed_wall_s"])
        repaired = bool(res_bundle["repaired"])
        screens_done = int(res_bundle.get("screens_done") or 0)
        n_inner = int(res_bundle.get("inner_repairs") or 0)
        inner_ok = bool(res_bundle.get("inner_repaired_ok"))

        tid = trec["trial_id"]
        completed_trials += 1
        fast_screens_run += screens_done
        inner_repairs_used += n_inner
        if inner_ok:
            inner_repairs_succeeded += 1
        eval_res["elapsed_wall_s"] = round(elapsed_wall_s, 3)
        if repaired:
            compile_repairs_used += 1
            if eval_res.get("correct"):
                compile_repairs_succeeded += 1
            archive.record_trace(
                "child",
                "compile_self_repair",
                f"{tid} repaired (inner_repairs={n_inner}) -> correct={eval_res.get('correct')}",
                {
                    "trial_id": tid,
                    "succeeded": bool(eval_res.get("correct")),
                    "inner_repairs": n_inner,
                    "screens_done": screens_done,
                    "failure_category": eval_res.get("failure_category"),
                },
                trial_id=tid,
            )

        p_row = parent_rows_snap.get(exp["parent_id"])
        p_spd = float(p_row["geomean_speedup_vs_baseline"]) if (p_row and p_row.get("geomean_speedup_vs_baseline")) else 1.0
        c_spd = eval_res.get("geomean_speedup_vs_baseline")
        if c_spd is not None and p_spd > 0:
            eval_res["geomean_speedup_vs_source_parent"] = float(c_spd) / p_spd

        stage = "qualification" if (eval_res.get("correct") and eval_res.get("robust_verdict") == "ROBUST") else "screen"
        ev = archive.record_execution(tid, eval_res, stage=stage)

        if ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] != "NOT_ROBUST" and c_spd is not None:
            running_best = max(running_best, float(c_spd))
        pt = {
            "trial_index": completed_trials,
            "trial_id": tid,
            "elapsed_wall_s": round(elapsed_wall_s, 3),
            "trial_speedup": round(float(c_spd), 4) if c_spd is not None else None,
            "best_speedup": round(running_best, 4),
            "correct": bool(ev["correct"]),
            "robust_verdict": ev["robust_verdict"],
        }
        best_curve_by_trial.append(pt)
        best_curve_by_wall_s.append({"elapsed_wall_s": pt["elapsed_wall_s"], "best_speedup": pt["best_speedup"], "trial_id": tid})
        archive.record_trace("trial", "wall_checkpoint", f"{tid} best={running_best:.3f}x @ {elapsed_wall_s:.1f}s", pt, trial_id=tid)

        if verbose:
            spd_s = f"{c_spd:.3f}x" if c_spd is not None else "FAIL"
            scr_s = f", screens={screens_done}, repairs={n_inner}" if screens_done else ""
            print(
                f"[cklab:{run_id}] {tid} -> {ev['status']} correct={ev['correct']} "
                f"robust={ev['robust_verdict']} speedup={spd_s} "
                f"(prelock={eval_res.get('prelock_cpu_time_s', 0):.2f}s, "
                f"compile={eval_res.get('compile_time_s', 0):.1f}s, "
                f"gpu_lock={eval_res.get('gpu_lock_time_s', 0):.1f}s, wall={elapsed_wall_s:.1f}s{scr_s})"
                + (f" err={ev['failure_summary']}" if not ev["correct"] else ""),
                flush=True,
            )

        if playbook is not None and (not playbook_readonly) and exp.get("cited_card_ids"):
            valid_card_ids = {c["card_id"] for grp in retrieved_cards.values() for c in grp}
            for cid in exp["cited_card_ids"]:
                if cid not in valid_card_ids:
                    continue
                spd_vs_p = eval_res.get("geomean_speedup_vs_source_parent")
                if ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] != "NOT_ROBUST" and spd_vs_p and spd_vs_p >= 1.03:
                    outcome = "helped"
                elif (not ev["correct"]) or (not ev["anti_cheat_pass"]) or ev["robust_verdict"] == "NOT_ROBUST" or (spd_vs_p is not None and spd_vs_p < 0.97):
                    outcome = "hurt"
                else:
                    outcome = "neutral"
                playbook.record_usage(
                    card_id=cid,
                    target_run_id=run_id,
                    target_task_id=contract.task_id,
                    target_trial_id=tid,
                    outcome=outcome,
                    measured_speedup_vs_parent=spd_vs_p,
                    measured_speedup_vs_baseline=c_spd,
                    notes=exp["direction"][:140],
                )

        if effective_auto_promote and ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] == "ROBUST":
            promo = promote_trial_to_release(
                archive=archive,
                trial_id=tid,
                mechanism_summary=f"{exp['direction']} | {exp['hypothesis']}",
                exec_id=ev["exec_id"],
                entry_probe=effective_entry_probe,
            )
            if promo.get("promoted") and verbose:
                print(
                    f"[cklab:{run_id}] PROMOTED {tid} -> {promo['version_id']} "
                    f"(speedup={promo['speedup_vs_baseline']:.3f}x vs baseline, "
                    f"{promo['speedup_vs_release_parent']:.3f}x vs release parent)",
                    flush=True,
                )
            elif (not promo.get("promoted")) and promo.get("stage") == "activation_failed_rolled_back" and verbose:
                print(
                    f"[cklab:{run_id}] PROMOTION ROLLED BACK {tid} -> {promo.get('version_id')}: "
                    f"{_compact_error_head_tail(str(promo.get('entry_check') or ''), 220)}",
                    flush=True,
                )

    if effective_streaming:
        in_flight: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {}
        reserved_trials = completed_trials
        trials_since_gain = 0
        best_at_gain_mark = running_best

        def _run_streaming_slot(
            exp_i: dict[str, Any],
            parent_rows_snap: dict[str, dict[str, Any]],
            donor_ctxs_i: list[dict[str, Any]],
            pb_prompt_i: str,
            running_best_hint: float,
        ) -> dict[str, Any]:
            pid = exp_i["parent_id"]
            prow = parent_rows_snap.get(pid) or parent_rows_snap["baseline"]
            p_note = (
                f"speedup={prow.get('geomean_speedup_vs_baseline')}, "
                f"median_ms={prow.get('median_latency_ms')}, "
                f"robust={prow.get('robust_verdict')}, "
                f"fail={prow.get('failure_summary')}"
            )
            code = _generate_child_candidate(
                llm=llm,
                contract=contract,
                problem_spec_text=spec_text,
                parent_id=pid,
                parent_path=Path(prow["source_path"]),
                parent_metrics_note=p_note,
                direction=exp_i["direction"],
                hypothesis=exp_i["hypothesis"],
                playbook_prompt=pb_prompt_i,
                playbook_mode=playbook_mode,
                gate_profile=gate_profile,
                hardware_telemetry=hardware_telemetry,
                donor_contexts=donor_ctxs_i,
            )
            with archive_lock:
                if dedup_enabled:
                    dup = archive.find_duplicate_code_trial(code)
                    if dup is not None:
                        return {"dedup_match": dup["trial_id"], "exp": exp_i}
                mtags = infer_mechanism_tags(code, exp_i.get("mechanism_tags"))
                if exp_i.get("donor_ids") and "cross_branch_graft" not in mtags:
                    mtags.append("cross_branch_graft")
                trec = archive.register_trial(
                    code=code,
                    source_parent_id=exp_i["parent_id"],
                    direction=exp_i["direction"],
                    hypothesis=exp_i["hypothesis"],
                    mechanism_tags=mtags,
                    donor_ids=exp_i.get("donor_ids") or [],
                    cited_card_ids=exp_i.get("cited_card_ids") or [],
                )
                rel_src = _resolve_rel_src(trec["release_comparison_parent_id"])
            return _eval_trial_with_inner_loop(
                exp_i=exp_i,
                trec_i=trec,
                rel_src_i=rel_src,
                parent_rows_snap=parent_rows_snap,
                donor_ctxs_i=donor_ctxs_i,
                pb_prompt_i=pb_prompt_i,
                running_best_hint=running_best_hint,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_parallel) as slot_pool:
            while completed_trials < max_trials:
                slots_needed = min(effective_parallel - len(in_flight), max_trials - reserved_trials)
                if slots_needed > 0:
                    if dedup_hits >= max_dedup_retries and consecutive_no_progress_rounds >= 3:
                        if in_flight:
                            slots_needed = 0
                        else:
                            archive.record_trace(
                                "campaign",
                                "dedup_retry_cap_reached",
                                f"Stopped early after {dedup_hits} dedup hits and {consecutive_no_progress_rounds} empty refills.",
                                {"dedup_hits": dedup_hits, "completed_trials": completed_trials},
                            )
                            break
                if slots_needed > 0:
                    round_idx += 1
                    pb_prompt_now = _current_round_playbook()
                    active_dirs = [meta_d["exp"]["direction"] for meta_d in in_flight.values()]
                    with archive_lock:
                        parent_rows_snap = {
                            r["trial_id"]: r
                            for r in archive.query_readonly("SELECT * FROM v_scored_trials")
                        }
                        pareto_snap = _compute_per_shape_pareto(archive)
                    expansions = _controller_propose_llm(
                        llm=llm,
                        archive=archive,
                        contract=contract,
                        problem_spec_summary=spec_summary,
                        playbook_prompt=pb_prompt_now,
                        playbook_mode=playbook_mode,
                        batch_size=slots_needed,
                        remaining_budget=max_trials - reserved_trials,
                        hardware_telemetry=hardware_telemetry,
                        plateau_rounds=plateau_rounds,
                        plateau_breakout_rounds=plateau_breakout_rounds,
                        active_directions=active_dirs,
                    )
                    if verbose:
                        print(
                            f"[cklab:{run_id}] Streaming wave {round_idx}: filling {len(expansions)} slot(s) "
                            f"(active={len(in_flight)}/{effective_parallel}, done={completed_trials}/{max_trials})",
                            flush=True,
                        )
                    for exp_i in expansions[:slots_needed]:
                        with archive_lock:
                            donor_ctxs_i = _build_donor_contexts(
                                archive, exp_i.get("donor_ids") or [], parent_rows_snap, pareto_snap
                            )
                        if donor_ctxs_i:
                            graft_trials += 1
                        reserved_trials += 1
                        fut = slot_pool.submit(
                            _run_streaming_slot,
                            exp_i,
                            parent_rows_snap,
                            donor_ctxs_i,
                            pb_prompt_now,
                            running_best,
                        )
                        in_flight[fut] = {"exp": exp_i, "parent_rows": parent_rows_snap}

                if not in_flight:
                    break

                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                progressed_any = False
                for fut in done_set:
                    slot_meta = in_flight.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        reserved_trials = max(completed_trials + len(in_flight), reserved_trials - 1)
                        with archive_lock:
                            archive.record_trace("child", "generation_error", str(exc)[:200], {"error": str(exc)})
                        if verbose:
                            print(f"[cklab:{run_id}] Streaming slot error: {exc}", flush=True)
                        continue

                    if res.get("dedup_match"):
                        reserved_trials = max(completed_trials + len(in_flight), reserved_trials - 1)
                        dedup_hits += 1
                        with archive_lock:
                            archive.record_trace(
                                "child",
                                "dedup_hit",
                                f"Duplicate code matched {res['dedup_match']}; skipped GPU re-eval (not charged to trial budget).",
                                {
                                    "matched_trial_id": res["dedup_match"],
                                    "direction": res["exp"]["direction"],
                                    "dedup_hits": dedup_hits,
                                },
                            )
                        if verbose:
                            print(
                                f"[cklab:{run_id}] Dedup hit ({res['dedup_match']}), freeing slot without charging budget "
                                f"(dedup_hits={dedup_hits}).",
                                flush=True,
                            )
                        continue

                    progressed_any = True
                    with archive_lock:
                        _commit_evaluated_trial(res, slot_meta["parent_rows"])
                    if running_best >= best_at_gain_mark * 1.01:
                        best_at_gain_mark = running_best
                        trials_since_gain = 0
                        plateau_rounds = 0
                    else:
                        trials_since_gain += 1
                        if trials_since_gain >= effective_parallel:
                            plateau_rounds += 1
                            trials_since_gain = 0

                if progressed_any:
                    consecutive_no_progress_rounds = 0
                    if on_round_complete is not None:
                        try:
                            on_round_complete(
                                completed_trials,
                                {
                                    "round": round_idx,
                                    "completed_trials": completed_trials,
                                    "max_trials": max_trials,
                                    "running_best": round(running_best, 4),
                                    "plateau_rounds": plateau_rounds,
                                    "streaming": True,
                                },
                            )
                        except Exception as exc:
                            with archive_lock:
                                archive.record_trace(
                                    "campaign", "round_hook_error", str(exc)[:200], {"round": round_idx, "error": str(exc)}
                                )
                else:
                    consecutive_no_progress_rounds += 1
                    if consecutive_no_progress_rounds >= 4 and not in_flight:
                        with archive_lock:
                            archive.record_trace(
                                "campaign",
                                "stalled_no_new_trials",
                                f"Stopping after {consecutive_no_progress_rounds} consecutive empty slot completions.",
                                {"dedup_hits": dedup_hits, "completed_trials": completed_trials},
                            )
                        break
    else:
        while completed_trials < max_trials:
            if dedup_hits >= max_dedup_retries and consecutive_no_progress_rounds >= 3:
                archive.record_trace(
                    "campaign",
                    "dedup_retry_cap_reached",
                    f"Stopped early after {dedup_hits} dedup hits and {consecutive_no_progress_rounds} empty rounds.",
                    {"dedup_hits": dedup_hits, "completed_trials": completed_trials},
                )
                break

            round_idx += 1
            remaining = max_trials - completed_trials
            round_playbook_prompt = _current_round_playbook()

            if controller_type == "greedy":
                expansions = _controller_propose_greedy(
                    llm=llm,
                    archive=archive,
                    contract=contract,
                    problem_spec_summary=spec_summary,
                    gate_profile=gate_profile,
                )
            elif controller_type == "ucb":
                expansions = _controller_propose_ucb(archive, effective_parallel, remaining)
            else:
                expansions = _controller_propose_llm(
                    llm=llm,
                    archive=archive,
                    contract=contract,
                    problem_spec_summary=spec_summary,
                    playbook_prompt=round_playbook_prompt,
                    playbook_mode=playbook_mode,
                    batch_size=effective_parallel,
                    remaining_budget=remaining,
                    hardware_telemetry=hardware_telemetry,
                    plateau_rounds=plateau_rounds,
                    plateau_breakout_rounds=plateau_breakout_rounds,
                )

            if verbose:
                print(f"[cklab:{run_id}] Round {round_idx}: dispatching {len(expansions)} child(ren)", flush=True)

            parent_rows = {
                r["trial_id"]: r
                for r in archive.query_readonly("SELECT * FROM v_scored_trials")
            }
            pareto_snap = _compute_per_shape_pareto(archive)

            def _gen_one(exp: dict[str, Any]) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
                pid = exp["parent_id"]
                prow = parent_rows[pid]
                p_note = (
                    f"speedup={prow.get('geomean_speedup_vs_baseline')}, "
                    f"median_ms={prow.get('median_latency_ms')}, "
                    f"robust={prow.get('robust_verdict')}, "
                    f"fail={prow.get('failure_summary')}"
                )
                donor_ctxs = _build_donor_contexts(archive, exp.get("donor_ids") or [], parent_rows, pareto_snap)
                code = _generate_child_candidate(
                    llm=llm,
                    contract=contract,
                    problem_spec_text=spec_text,
                    parent_id=pid,
                    parent_path=Path(prow["source_path"]),
                    parent_metrics_note=p_note,
                    direction=exp["direction"],
                    hypothesis=exp["hypothesis"],
                    playbook_prompt=round_playbook_prompt,
                    playbook_mode=playbook_mode,
                    gate_profile=gate_profile,
                    hardware_telemetry=hardware_telemetry,
                    donor_contexts=donor_ctxs,
                )
                return exp, code, donor_ctxs

            generated: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(expansions))) as pool:
                futs = [pool.submit(_gen_one, exp) for exp in expansions]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        generated.append(fut.result())
                    except Exception as exc:
                        archive.record_trace("child", "generation_error", str(exc)[:200], {"error": str(exc)})
                        if verbose:
                            print(f"[cklab:{run_id}] Child generation error: {exc}", flush=True)

            round_batch: list[tuple[dict[str, Any], dict[str, Any], Path, list[dict[str, Any]]]] = []
            for exp, code, donor_ctxs in generated:
                if completed_trials + len(round_batch) >= max_trials:
                    break
                if dedup_enabled and controller_type != "greedy":
                    dup = archive.find_duplicate_code_trial(code)
                    if dup is not None:
                        dedup_hits += 1
                        archive.record_trace(
                            "child",
                            "dedup_hit",
                            f"Duplicate code matched {dup['trial_id']}; skipped GPU re-eval (not charged to trial budget).",
                            {
                                "matched_trial_id": dup["trial_id"],
                                "direction": exp["direction"],
                                "dedup_hits": dedup_hits,
                            },
                        )
                        if verbose:
                            print(
                                f"[cklab:{run_id}] Dedup hit ({dup['trial_id']}), skipping GPU re-eval "
                                f"(dedup_hits={dedup_hits}; budget untouched).",
                                flush=True,
                            )
                        continue

                mtags = infer_mechanism_tags(code, exp.get("mechanism_tags"))
                if donor_ctxs:
                    graft_trials += 1
                    if "cross_branch_graft" not in mtags:
                        mtags.append("cross_branch_graft")
                trec = archive.register_trial(
                    code=code,
                    source_parent_id=exp["parent_id"],
                    direction=exp["direction"],
                    hypothesis=exp["hypothesis"],
                    mechanism_tags=mtags,
                    donor_ids=exp.get("donor_ids") or [],
                    cited_card_ids=exp.get("cited_card_ids") or [],
                )
                rel_src = _resolve_rel_src(trec["release_comparison_parent_id"])
                round_batch.append((exp, trec, rel_src, donor_ctxs))

            if not round_batch:
                consecutive_no_progress_rounds += 1
                if consecutive_no_progress_rounds >= 4:
                    archive.record_trace(
                        "campaign",
                        "stalled_no_new_trials",
                        f"Stopping after {consecutive_no_progress_rounds} consecutive rounds produced 0 new trials.",
                        {"dedup_hits": dedup_hits, "completed_trials": completed_trials},
                    )
                    break
                continue
            consecutive_no_progress_rounds = 0

            evaluated_batch: list[dict[str, Any]] = []
            if len(round_batch) == 1:
                exp_0, trec_0, rel_0, dctx_0 = round_batch[0]
                evaluated_batch.append(
                    _eval_trial_with_inner_loop(exp_0, trec_0, rel_0, parent_rows, dctx_0, round_playbook_prompt, running_best)
                )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_batch)) as eval_pool:
                    eval_futs = [
                        eval_pool.submit(
                            _eval_trial_with_inner_loop,
                            exp_i,
                            trec_i,
                            rel_i,
                            parent_rows,
                            dctx_i,
                            round_playbook_prompt,
                            running_best,
                        )
                        for exp_i, trec_i, rel_i, dctx_i in round_batch
                    ]
                    for fut in eval_futs:
                        evaluated_batch.append(fut.result())

            best_before_round = running_best
            for res_bundle in evaluated_batch:
                _commit_evaluated_trial(res_bundle, parent_rows)

            if running_best >= best_before_round * 1.01:
                plateau_rounds = 0
            else:
                plateau_rounds += 1

            if on_round_complete is not None:
                try:
                    on_round_complete(
                        round_idx,
                        {
                            "round": round_idx,
                            "completed_trials": completed_trials,
                            "max_trials": max_trials,
                            "running_best": round(running_best, 4),
                            "plateau_rounds": plateau_rounds,
                            "streaming": False,
                        },
                    )
                except Exception as exc:
                    archive.record_trace("campaign", "round_hook_error", str(exc)[:200], {"round": round_idx, "error": str(exc)})

    best_rows = archive.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
    releases = archive.query_readonly("SELECT * FROM releases WHERE state='released' AND invalidated=0 ORDER BY version_id ASC")
    all_nonbase = archive.query_readonly("SELECT * FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id ASC")
    correct_cnt = sum(1 for r in all_nonbase if r["correct"] == 1 and r["anti_cheat_pass"] == 1)
    robust_cnt = sum(1 for r in all_nonbase if r["correct"] == 1 and r["robust_verdict"] == "ROBUST")

    return {
        "run_id": run_id,
        "task_id": contract.task_id,
        "playbook_mode": playbook_mode,
        "playbook_filter": playbook_filter,
        "playbook_readonly": playbook_readonly,
        "controller_type": controller_type,
        "gate_profile": gate_profile,
        "hardware_telemetry": hardware_telemetry,
        "parallel_children": effective_parallel,
        "streaming_slots": effective_streaming,
        "child_max_inner_turns": effective_inner_turns,
        "fast_screen_enabled": effective_fast_screen,
        "robustness_on_best_only": bool(robustness_on_best_only),
        "llm_seed": getattr(llm, "seed", None),
        "wall_time_s": round(time.perf_counter() - t_campaign_start, 2),
        "trials_executed": len(all_nonbase),
        "dedup_hits": dedup_hits,
        "compile_repairs_used": compile_repairs_used,
        "compile_repairs_succeeded": compile_repairs_succeeded,
        "fast_screens_run": fast_screens_run,
        "inner_repairs_used": inner_repairs_used,
        "inner_repairs_succeeded": inner_repairs_succeeded,
        "graft_trials": graft_trials,
        "correct_trials": correct_cnt,
        "robust_trials": robust_cnt,
        "releases_count": len(releases),
        "best_trial_id": best_rows[0]["trial_id"] if best_rows else None,
        "best_speedup_vs_baseline": best_rows[0]["geomean_speedup_vs_baseline"] if best_rows else 1.0,
        "best_median_ms": best_rows[0]["median_latency_ms"] if best_rows else None,
        "best_curve_by_trial": best_curve_by_trial,
        "best_curve_by_wall_s": best_curve_by_wall_s,
        "llm_calls": llm.total_calls,
        "llm_prompt_tokens": llm.total_prompt_tokens,
        "llm_completion_tokens": llm.total_completion_tokens,
        "retrieved_card_ids": [c["card_id"] for grp in retrieved_cards.values() for c in grp],
        "finished_at": utc_now(),
    }


def audit_ablation_run(
    archive: RunArchive,
    evaluator: EvalCallable,
    warmup: int = 8,
    iters: int = 40,
    audit_all_passing: bool = True,
) -> dict[str, Any]:
    """Run Uniform Blind Audit (strict KL gates + interleaved L2-flushed timing) on a completed run.

    Reports BOTH:
      1. `claimed_best`: audits the run's own highest-claimed trial under strict KL gates
         (directly measures False-Green / fake-speedup rate of naive arms like A0).
      2. `oracle_filtered_best`: audits every trial that self-passed inside the run and picks
         the fastest trial that actually survives strict KL gates + fixed-baseline memory budget
         (gives an unbiased upper-bound comparison for naive arms without cherry-picking).
    """
    contract = archive.load_contract()
    budget = contract.budget
    spec_path = Path(contract.problem_spec_path)
    base_row = archive.query_readonly("SELECT source_path, source_sha256 FROM trials WHERE trial_id = 'baseline'")[0]
    baseline_src = Path(base_row["source_path"])

    trials = archive.query_readonly(
        "SELECT trial_id, source_path, source_sha256, correct, anti_cheat_pass, robust_verdict, "
        "geomean_speedup_vs_baseline, median_latency_ms, peak_memory_mb, direction "
        "FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id ASC"
    )
    self_passing = [
        t for t in trials
        if t.get("correct") == 1
        and t.get("anti_cheat_pass") == 1
        and t.get("robust_verdict") != "NOT_ROBUST"
        and t.get("geomean_speedup_vs_baseline") is not None
    ]
    self_passing.sort(key=lambda r: float(r["geomean_speedup_vs_baseline"]), reverse=True)

    def _check_strict_pass(res: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if not res.get("anti_cheat_pass"):
            reasons.append("anti_cheat_failed")
        if not res.get("correct"):
            reasons.append(f"correctness_failed:{res.get('failure_category')}:{res.get('failure_summary')}")
        if budget.require_robustness and res.get("robust_verdict") != "ROBUST":
            reasons.append(f"robustness_failed:{res.get('robust_verdict')}")
        if res.get("numerical_gate_verdict") not in ("PASS", "WARN_SCOPED"):
            reasons.append(f"numerical_gate_failed:{res.get('numerical_gate_verdict')}")
        for w in res.get("workloads") or []:
            cm = w.get("candidate_peak_mb")
            bm = w.get("baseline_peak_mb")
            if cm is not None and bm is not None and bm > 1.0:
                if (cm / bm) > budget.max_baseline_memory_regression_ratio:
                    reasons.append(
                        f"memory_budget_exceeded:{w.get('case_id')}:{cm / bm:.3f}>{budget.max_baseline_memory_regression_ratio}"
                    )
        return len(reasons) == 0, reasons

    to_audit = self_passing if audit_all_passing else self_passing[:1]
    audited_trials: list[dict[str, Any]] = []
    for t in to_audit:
        res = _invoke_evaluator(
            evaluator,
            {
                "task_spec_path": spec_path,
                "baseline_source_path": baseline_src,
                "candidate_source_path": Path(t["source_path"]),
                "public_entry_symbol": contract.public_entry_symbol,
                "budget": budget,
                "warmup": warmup,
                "iters": iters,
                "run_robustness": True,
                "is_baseline_self": False,
                "gate_profile": "strict",
            },
        )
        strict_ok, reasons = _check_strict_pass(res)
        audited_trials.append(
            {
                "trial_id": t["trial_id"],
                "claimed_speedup": float(t["geomean_speedup_vs_baseline"]),
                "strict_passed": strict_ok,
                "strict_speedup": float(res["geomean_speedup_vs_baseline"]) if (strict_ok and res.get("geomean_speedup_vs_baseline")) else None,
                "strict_median_ms": res.get("median_latency_ms"),
                "strict_peak_memory_mb": res.get("peak_memory_mb"),
                "strict_baseline_peak_memory_mb": res.get("baseline_peak_memory_mb"),
                "strict_max_abs_error": res.get("max_abs_error"),
                "strict_max_abs_mean_drift": res.get("max_abs_mean_drift"),
                "strict_robust_verdict": res.get("robust_verdict"),
                "failure_reasons": reasons,
            }
        )

    claimed_best = audited_trials[0] if audited_trials else None
    passing_audited = [a for a in audited_trials if a["strict_passed"] and a["strict_speedup"] is not None]
    passing_audited.sort(key=lambda a: float(a["strict_speedup"]), reverse=True)
    oracle_best = passing_audited[0] if passing_audited else None

    false_green_trials = sum(1 for a in audited_trials if not a["strict_passed"])
    claimed_best_false_green = bool(claimed_best is not None and not claimed_best["strict_passed"])

    report = {
        "run_id": archive.get_run_meta()["run_id"],
        "task_id": contract.task_id,
        "total_trials": len(trials),
        "self_passing_trials": len(self_passing),
        "audited_trials_count": len(audited_trials),
        "false_green_trials_count": false_green_trials,
        "false_green_trial_rate": round(false_green_trials / len(audited_trials), 4) if audited_trials else 0.0,
        "claimed_best_trial_id": claimed_best["trial_id"] if claimed_best else None,
        "claimed_best_claimed_speedup": round(claimed_best["claimed_speedup"], 4) if claimed_best else 1.0,
        "claimed_best_strict_passed": bool(claimed_best["strict_passed"]) if claimed_best else False,
        "claimed_best_false_green": claimed_best_false_green,
        "claimed_best_valid_speedup": round(claimed_best["strict_speedup"], 4) if (claimed_best and claimed_best["strict_passed"] and claimed_best["strict_speedup"]) else 1.0,
        "claimed_best_failure_reasons": claimed_best["failure_reasons"] if claimed_best else [],
        "oracle_filtered_best_trial_id": oracle_best["trial_id"] if oracle_best else None,
        "oracle_filtered_best_speedup": round(oracle_best["strict_speedup"], 4) if oracle_best else 1.0,
        "audited_trials": audited_trials,
        "audited_at": utc_now(),
    }
    archive.record_trace(
        "audit",
        "uniform_blind_audit",
        f"claimed_best_ok={report['claimed_best_strict_passed']} claimed_valid={report['claimed_best_valid_speedup']}x oracle={report['oracle_filtered_best_speedup']}x",
        {k: v for k, v in report.items() if k != "audited_trials"},
    )
    return report
