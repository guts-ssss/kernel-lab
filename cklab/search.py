"""Controller + Parallel Child kernel search engine with Playbook integration.

Implements:
  - LLM Controller (Query read-only SQL archive -> Expand(parent, directions))
  - Coded UCB Tree baseline (CompoundingKernel Algorithm C3)
  - Parallel Child generation + pre-GPU static/syntax self-repair + dedup
  - Cross-task Trajectory Playbook retrieval (off | optional | prior) & feedback
  - Warm restart directly from external append-only ledger
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from .archive import RunArchive
from .hardware_model import resolve_hardware_profile
from .llm import LLMClient, extract_python_code
from .models import TaskContract, utc_now
from .playbook import TrajectoryPlaybook, infer_mechanism_tags
from .release_checker import promote_trial_to_release
from .verifier import static_anti_cheat_check

EvalCallable = Callable[..., dict[str, Any]]


def _format_archive_summary(archive: RunArchive, max_rows: int = 24) -> str:
    rows = archive.query_readonly(
        "SELECT trial_id, source_parent_id, state, correct, robust_verdict, "
        "geomean_speedup_vs_baseline, median_latency_ms, peak_memory_mb, "
        "max_n_regs, max_n_spills, max_shared_bytes, mean_hbm_util_pct, sm_clock_throttled, "
        "max_abs_error, failure_category, failure_summary, direction, child_count, best_child_speedup "
        "FROM v_scored_trials ORDER BY trial_id ASC"
    )
    if not rows:
        return "(empty archive)"
    lines = [
        "trial_id | parent | state | ok | robust | spd_vs_base | med_ms | peak_mb | regs/spills/smem | hbm_util | direction / error"
    ]
    for r in rows[-max_rows:]:
        spd = f"{r['geomean_speedup_vs_baseline']:.3f}x" if r["geomean_speedup_vs_baseline"] is not None else "-"
        ms = f"{r['median_latency_ms']:.3f}" if r["median_latency_ms"] is not None else "-"
        mb = f"{r['peak_memory_mb']:.1f}" if r["peak_memory_mb"] is not None else "-"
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
        tail = str(r["direction"] or "")[:75]
        if r["correct"] != 1 and r.get("failure_summary"):
            tail += f" [FAIL({r.get('failure_category')}): {str(r['failure_summary'])[:90]}]"
        lines.append(
            f"{r['trial_id']} | {r['source_parent_id'] or '-'} | {r['state']} | "
            f"{r['correct']} | {r['robust_verdict'] or '-'} | {spd} | {ms} | {mb} | "
            f"{res_s} | {util_s} | {tail}"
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
            lines.append(f"\nPer-workload breakdown of current best (`{best[0]['trial_id']}`):")
            for w in wrows:
                rf_note = ""
                if w.get("regime") or w.get("hbm_floor_ms"):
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
) -> list[dict[str, Any]]:
    """Ask the LLM controller to inspect the archive and choose (parent, direction) pairs."""
    n_want = min(batch_size, remaining_budget)
    summary = _format_archive_summary(archive)
    hw_prof = resolve_hardware_profile(contract.hardware_target)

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

    playbook_note = ""
    if playbook_mode == "prior" and playbook_prompt:
        playbook_note = (
            "\n\n" + playbook_prompt + "\n\n"
            "You have verified cross-task trajectory cards above. Explicitly adapt the highest-leverage "
            "winning mechanisms and avoid the listed anti-patterns when proposing your directions."
        )
    elif playbook_mode == "optional" and playbook_prompt:
        playbook_note = "\n\n" + playbook_prompt

    user_prompt = (
        f"Task: `{contract.task_id}` — {contract.name}\n"
        f"Operator family: `{contract.operator_family}`, Hardware: `{contract.hardware_target}` "
        f"({hw_prof.name}: {hw_prof.sm_count} SMs, HBM read/write {hw_prof.hbm_read_tb_s}/{hw_prof.hbm_write_tb_s} TB/s, "
        f"L1 knee ~{hw_prof.l1_knee_kb_per_sm:.0f}KB/SM, STG {hw_prof.stg_bytes_per_cycle_per_sm:.0f}B/cyc/SM), dtype: `{contract.dtype}`\n"
        f"Target entry function: `{contract.public_entry_symbol}`\n"
        f"Primary optimization objective: MAXIMIZE geomean speedup over fixed baseline (endpoint target >= {contract.budget.endpoint_target_speedup:.2f}x) "
        f"while keeping ok=1, robust=ROBUST, and peak memory <= baseline.\n"
        f"Numerical gate (enforced externally): elementwise |cand - golden| <= {contract.budget.max_abs_error} + {contract.budget.max_rel_error} * |golden| "
        f"AND |mean_drift| <= {contract.budget.max_abs_mean_drift}. "
        f"IMPORTANT: Whenever a trial shows ok=1 and robust=ROBUST, it ALREADY PASSED all numerical & drift gates "
        f"(do NOT waste trials reducing already-passing BF16/FP16 rounding error; focus strictly on latency/bandwidth/occupancy optimization).\n"
        f"Problem specification summary:\n{problem_spec_summary}\n\n"
        f"Current lineage archive (read-only view):\n{summary}"
        f"{playbook_note}\n\n"
        f"Propose {n_want} DISTINCT optimization directions for parallel child agents.\n"
        "Optionally, if you want to run one read-only SQL query against `archive.sqlite` first, return "
        '{"sql_query": "SELECT ..."} (max 1 query step). Otherwise return STRICT JSON:\n'
        "{\n"
        '  "analysis": "1-2 sentences on regime (low-latency vs high-throughput), hbm_floor gap, and register/spill status",\n'
        '  "expansions": [\n'
        "    {\n"
        '      "parent_id": "baseline or an existing trial_id",\n'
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
        cleaned.append(
            {
                "parent_id": pid,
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
        {"expansions": cleaned},
    )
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
) -> str:
    """Generate a complete Python kernel file for one child direction, with pre-GPU static self-repair."""
    parent_code = parent_path.read_text(encoding="utf-8")
    if len(parent_code) <= 8500:
        parent_context = f"Parent file path: `{parent_path}`\n```python\n{parent_code}\n```"
    else:
        lines = parent_code.splitlines()
        head = "\n".join(lines[:120])
        tail = "\n".join(lines[-80:])
        parent_context = (
            f"Parent file path: `{parent_path}` ({len(lines)} lines; showing head & tail)\n"
            f"```python\n{head}\n# ... ({len(lines) - 200} middle lines omitted) ...\n{tail}\n```"
        )

    pb_section = f"\n\n{playbook_prompt}\n" if (playbook_prompt and playbook_mode in ("prior", "optional")) else ""

    sys_prompt = (
        "You are an expert NVIDIA Blackwell (B300 / sm_103) GPU kernel engineer writing PyTorch + Triton Python code.\n"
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
    )

    user_prompt = (
        f"Task: {contract.name} (`{contract.task_id}`, family=`{contract.operator_family}`, hw=`{contract.hardware_target}`, dtype=`{contract.dtype}`)\n"
        f"Problem specification:\n```python\n{problem_spec_text[:4500]}\n```\n\n"
        f"Source parent: `{parent_id}` ({parent_metrics_note})\n{parent_context}\n\n"
        f"Assigned optimization direction: {direction}\n"
        f"Hypothesis: {hypothesis}\n"
        f"{pb_section}\n"
        f"Write the complete improved Python implementation exporting `{contract.public_entry_symbol}`. "
        "Return ONLY the ```python ... ``` code block."
    )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = llm.chat(messages, max_tokens=4096)
    code = extract_python_code(raw)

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
        raw2 = llm.chat(messages, max_tokens=4096)
        code = extract_python_code(raw2)
    return code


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
) -> dict[str, Any]:
    """Run or warm-resume a kernel optimization campaign until max_trials is reached."""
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
            print(f"[cklab:{run_id}] Evaluating fixed starting baseline...", flush=True)
        base_res = evaluator(
            task_spec_path=spec_path,
            baseline_source_path=baseline_src,
            candidate_source_path=baseline_src,
            public_entry_symbol=contract.public_entry_symbol,
            budget=contract.budget,
            warmup=warmup,
            iters=iters,
            run_robustness=True,
            is_baseline_self=True,
        )
        archive.record_execution("baseline", base_res, stage="baseline")
        if verbose:
            print(
                f"[cklab:{run_id}] Baseline eval: correct={base_res.get('correct')} "
                f"median={base_res.get('median_latency_ms')}ms robust={base_res.get('robust_verdict')}",
                flush=True,
            )

    retrieved_cards: dict[str, list[dict[str, Any]]] = {"winning": [], "stepping_stones": [], "anti_patterns": []}
    playbook_prompt = ""
    if playbook is not None and playbook_mode in ("optional", "prior"):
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
        )
        playbook_prompt = playbook.format_for_prompt(retrieved_cards, include_code=True)
        if verbose:
            n_cards = sum(len(v) for v in retrieved_cards.values())
            print(
                f"[cklab:{run_id}] Playbook mode={playbook_mode}: retrieved {n_cards} cross-task cards "
                f"(excluded tasks={excl_tasks})",
                flush=True,
            )

    t_campaign_start = time.perf_counter()
    existing_trials = archive.query_readonly("SELECT COUNT(*) AS n FROM trials WHERE is_baseline = 0")[0]["n"]
    completed_trials = int(existing_trials)
    round_idx = 0

    while completed_trials < max_trials:
        round_idx += 1
        remaining = max_trials - completed_trials
        if controller_type == "ucb":
            expansions = _controller_propose_ucb(archive, parallel_children, remaining)
        else:
            expansions = _controller_propose_llm(
                llm=llm,
                archive=archive,
                contract=contract,
                problem_spec_summary=spec_summary,
                playbook_prompt=playbook_prompt,
                playbook_mode=playbook_mode,
                batch_size=parallel_children,
                remaining_budget=remaining,
            )

        if verbose:
            print(f"[cklab:{run_id}] Round {round_idx}: dispatching {len(expansions)} parallel children", flush=True)

        parent_rows = {
            r["trial_id"]: r
            for r in archive.query_readonly("SELECT * FROM v_scored_trials")
        }

        def _gen_one(exp: dict[str, Any]) -> tuple[dict[str, Any], str]:
            pid = exp["parent_id"]
            prow = parent_rows[pid]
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
                direction=exp["direction"],
                hypothesis=exp["hypothesis"],
                playbook_prompt=playbook_prompt,
                playbook_mode=playbook_mode,
            )
            return exp, code

        generated: list[tuple[dict[str, Any], str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(expansions))) as pool:
            futs = [pool.submit(_gen_one, exp) for exp in expansions]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    generated.append(fut.result())
                except Exception as exc:
                    archive.record_trace("child", "generation_error", str(exc)[:200], {"error": str(exc)})
                    if verbose:
                        print(f"[cklab:{run_id}] Child generation error: {exc}", flush=True)

        for exp, code in generated:
            if completed_trials >= max_trials:
                break
            dup = archive.find_duplicate_code_trial(code)
            if dup is not None:
                archive.record_trace(
                    "child",
                    "dedup_hit",
                    f"Duplicate code matched {dup['trial_id']}; skipped GPU re-eval.",
                    {"matched_trial_id": dup["trial_id"], "direction": exp["direction"]},
                )
                if verbose:
                    print(f"[cklab:{run_id}] Dedup hit ({dup['trial_id']}), skipping GPU re-eval.", flush=True)
                completed_trials += 1
                continue

            mtags = infer_mechanism_tags(code, exp.get("mechanism_tags"))
            trec = archive.register_trial(
                code=code,
                source_parent_id=exp["parent_id"],
                direction=exp["direction"],
                hypothesis=exp["hypothesis"],
                mechanism_tags=mtags,
                cited_card_ids=exp.get("cited_card_ids") or [],
            )
            tid = trec["trial_id"]
            completed_trials += 1

            rel_parent_id = trec["release_comparison_parent_id"]
            if rel_parent_id == "baseline":
                rel_src = baseline_src
            else:
                rrow = archive.query_readonly("SELECT sealed_source_path FROM releases WHERE version_id = ?", (rel_parent_id,))
                rel_src = Path(rrow[0]["sealed_source_path"]) if rrow else baseline_src

            if verbose:
                print(f"[cklab:{run_id}] Evaluating {tid} (parent={exp['parent_id']}): {exp['direction'][:70]}", flush=True)
            eval_res = evaluator(
                task_spec_path=spec_path,
                baseline_source_path=baseline_src,
                candidate_source_path=Path(trec["source_path"]),
                public_entry_symbol=contract.public_entry_symbol,
                budget=contract.budget,
                warmup=warmup,
                iters=iters,
                run_robustness=True,
                is_baseline_self=False,
                release_parent_source_path=rel_src,
            )

            p_row = parent_rows.get(exp["parent_id"])
            p_spd = float(p_row["geomean_speedup_vs_baseline"]) if (p_row and p_row.get("geomean_speedup_vs_baseline")) else 1.0
            c_spd = eval_res.get("geomean_speedup_vs_baseline")
            if c_spd is not None and p_spd > 0:
                eval_res["geomean_speedup_vs_source_parent"] = float(c_spd) / p_spd

            stage = "qualification" if (eval_res.get("correct") and eval_res.get("robust_verdict") == "ROBUST") else "screen"
            ev = archive.record_execution(tid, eval_res, stage=stage)

            if verbose:
                spd_s = f"{c_spd:.3f}x" if c_spd is not None else "FAIL"
                print(
                    f"[cklab:{run_id}] {tid} -> {ev['status']} correct={ev['correct']} "
                    f"robust={ev['robust_verdict']} speedup={spd_s} "
                    f"(compile={eval_res.get('compile_time_s', 0):.1f}s, gpu_lock={eval_res.get('gpu_lock_time_s', 0):.1f}s)"
                    + (f" err={ev['failure_summary']}" if not ev["correct"] else ""),
                    flush=True,
                )

            if playbook is not None and exp.get("cited_card_ids"):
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

            if auto_promote and ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] == "ROBUST":
                promo = promote_trial_to_release(
                    archive=archive,
                    trial_id=tid,
                    mechanism_summary=f"{exp['direction']} | {exp['hypothesis']}",
                    exec_id=ev["exec_id"],
                )
                if promo.get("promoted") and verbose:
                    print(
                        f"[cklab:{run_id}] PROMOTED {tid} -> {promo['version_id']} "
                        f"(speedup={promo['speedup_vs_baseline']:.3f}x vs baseline, "
                        f"{promo['speedup_vs_release_parent']:.3f}x vs release parent)",
                        flush=True,
                    )

    best_rows = archive.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
    releases = archive.query_readonly("SELECT * FROM releases WHERE state='released' AND invalidated=0 ORDER BY version_id ASC")
    all_nonbase = archive.query_readonly("SELECT * FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id ASC")
    correct_cnt = sum(1 for r in all_nonbase if r["correct"] == 1 and r["anti_cheat_pass"] == 1)
    robust_cnt = sum(1 for r in all_nonbase if r["correct"] == 1 and r["robust_verdict"] == "ROBUST")

    return {
        "run_id": run_id,
        "task_id": contract.task_id,
        "playbook_mode": playbook_mode,
        "controller_type": controller_type,
        "wall_time_s": round(time.perf_counter() - t_campaign_start, 2),
        "trials_executed": len(all_nonbase),
        "correct_trials": correct_cnt,
        "robust_trials": robust_cnt,
        "releases_count": len(releases),
        "best_trial_id": best_rows[0]["trial_id"] if best_rows else None,
        "best_speedup_vs_baseline": best_rows[0]["geomean_speedup_vs_baseline"] if best_rows else 1.0,
        "best_median_ms": best_rows[0]["median_latency_ms"] if best_rows else None,
        "llm_calls": llm.total_calls,
        "llm_prompt_tokens": llm.total_prompt_tokens,
        "llm_completion_tokens": llm.total_completion_tokens,
        "retrieved_card_ids": [c["card_id"] for grp in retrieved_cards.values() for c in grp],
        "finished_at": utc_now(),
    }
