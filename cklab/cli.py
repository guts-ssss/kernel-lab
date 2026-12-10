"""Unified CLI for Compounding Kernel Lab (cklab)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .archive import RunArchive
from .hyperpod import DEFAULT_IMAGE, DEFAULT_TOPIC_ID, HyperPodClient, SharedQueueEvaluator
from .llm import LLMClient
from .models import TaskContract, load_json
from .monitor import export_static_monitor, serve_monitor
from .playbook import TrajectoryPlaybook, distill_run_to_playbook
from .release_checker import audit_run_releases, promote_trial_to_release
from .search import audit_ablation_run, run_search_campaign
from .verifier import evaluate_candidate


def _pp(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def cmd_init_run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.task_config).resolve()
    task_cfg = load_json(cfg_path)
    for key in ("problem_spec_path", "baseline_source_path", "reference_spec_path"):
        val = task_cfg.get(key)
        if val and not Path(val).is_absolute():
            task_cfg[key] = str((cfg_path.parent / val).resolve())
    contract = TaskContract.from_dict(task_cfg)
    base_code = Path(contract.baseline_source_path).read_text(encoding="utf-8")
    archive = RunArchive.init_run(
        run_dir=Path(args.run_dir),
        run_id=args.run_id,
        contract=contract,
        baseline_code=base_code,
        playbook_mode=args.playbook_mode,
    )
    _pp({"initialized": True, "run_dir": str(archive.run_dir), "run_id": args.run_id})
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    llm = LLMClient(model=args.model or None, base_url=args.llm_url or None, temperature=args.temperature, seed=args.seed)
    playbook = TrajectoryPlaybook(Path(args.playbook_dir)) if args.playbook_dir else None

    if args.queue_dir:
        qeval = SharedQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        evaluator = qeval.evaluate
    else:
        def _local_eval(**kwargs: Any) -> dict[str, Any]:
            return evaluate_candidate(device=args.device, **kwargs)
        evaluator = _local_eval

    summary = run_search_campaign(
        archive=archive,
        evaluator=evaluator,
        llm=llm,
        playbook=playbook,
        playbook_mode=args.playbook_mode,
        controller_type=args.controller,
        max_trials=args.max_trials,
        parallel_children=args.parallel_children,
        auto_promote=not args.no_auto_promote,
        exclude_task_ids_for_playbook=args.exclude_task_id or None,
        warmup=args.warmup,
        iters=args.iters,
        gate_profile=args.gate_profile,
        hardware_telemetry=(args.hardware_telemetry == "on"),
        playbook_filter=args.playbook_filter,
        playbook_readonly=args.playbook_readonly,
        dedup_enabled=not args.no_dedup,
        playbook_include_code=args.playbook_include_code,
        plateau_breakout_rounds=args.plateau_breakout_rounds,
    )
    _pp(summary)
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    playbook = TrajectoryPlaybook(Path(args.playbook_dir))
    llm = LLMClient(model=args.model, base_url=args.llm_url) if args.use_llm else None
    res = distill_run_to_playbook(archive=archive, playbook=playbook, llm_client=llm)
    _pp(res)
    return 0


def cmd_playbook_list(args: argparse.Namespace) -> int:
    pb = TrajectoryPlaybook(Path(args.playbook_dir))
    cards = pb.list_cards()
    _pp(
        [
            {
                "card_id": c["card_id"],
                "type": c["card_type"],
                "source_task": c["source_task_id"],
                "hw": c["hardware_target"],
                "spd_parent": c["speedup_vs_parent"],
                "spd_base": c["speedup_vs_baseline"],
                "conf": round(c["confidence_score"], 3),
                "usage": f"+{c['helped_count']}/={c['neutral_count']}/-{c['hurt_count']}",
                "distinct_helped_tasks": c.get("distinct_helped_tasks", 0),
                "ready_for_helper_promotion": bool(c.get("ready_for_helper_promotion")),
                "title": c["title"],
            }
            for c in cards
        ]
    )
    return 0


def cmd_playbook_seed_hw(args: argparse.Namespace) -> int:
    pb = TrajectoryPlaybook(Path(args.playbook_dir))
    added = pb.seed_blackwell_hardware_lessons()
    _pp({"playbook_dir": str(pb.playbook_dir), "hardware_cards_added": len(added), "card_ids": added})
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    rows = archive.query_readonly(args.sql)
    _pp(rows)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    res = audit_run_releases(archive)
    _pp(res)
    return 0 if res["ok"] else 1


def cmd_audit_ablation(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    if args.queue_dir:
        qeval = SharedQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        evaluator = qeval.evaluate
    else:
        def _local_eval(**kwargs: Any) -> dict[str, Any]:
            return evaluate_candidate(device=args.device, **kwargs)
        evaluator = _local_eval

    res = audit_ablation_run(
        archive=archive,
        evaluator=evaluator,
        warmup=args.warmup,
        iters=args.iters,
        audit_all_passing=not args.claimed_best_only,
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _pp(res)
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    res = promote_trial_to_release(archive, trial_id=args.trial_id, mechanism_summary=args.summary)
    _pp(res)
    return 0 if res.get("promoted") else 1


def cmd_worker_start(args: argparse.Namespace) -> int:
    hp = HyperPodClient(api_base=args.api_base or None)
    created = hp.submit_worker_job(
        workspace_name=args.workspace,
        queue_dir=Path(args.queue_dir),
        repo_root=Path(args.repo_root),
        display_name=args.display_name,
        topic_id=args.topic_id,
        gpus=args.gpus,
        deadline_s=args.deadline,
        idle_timeout_s=args.idle_timeout,
        image=args.image,
        instance_type=args.instance_type,
        shared_mount_pvc=args.shared_mount_pvc or None,
        shared_mount_check_path=args.shared_mount_check_path or None,
        prelock_workers=args.prelock_workers,
        lock_during_compile=args.lock_during_compile,
    )
    _pp({"job_id": created.get("id"), "name": created.get("name"), "phase": created.get("phase")})
    return 0


def cmd_worker_stop(args: argparse.Namespace) -> int:
    if args.queue_dir:
        SharedQueueEvaluator(Path(args.queue_dir)).signal_stop()
    hp = HyperPodClient(api_base=args.api_base or None)
    res = hp.stop_job(args.job_id)
    _pp(res)
    return 0


def cmd_compare_runs(args: argparse.Namespace) -> int:
    out = []
    for rdir in args.run_dirs:
        arc = RunArchive(Path(rdir))
        meta = arc.get_run_meta()
        trials = arc.query_readonly(
            "SELECT trial_id, correct, robust_verdict, anti_cheat_pass, geomean_speedup_vs_baseline, "
            "median_latency_ms, peak_memory_mb, max_abs_error, cited_card_ids_json "
            "FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id ASC"
        )
        best_curve = []
        cur_best = 1.0
        first_gain_trial = None
        for i, t in enumerate(trials, 1):
            spd = t["geomean_speedup_vs_baseline"]
            if t["correct"] == 1 and t["anti_cheat_pass"] == 1 and t["robust_verdict"] != "NOT_ROBUST" and spd:
                if spd > cur_best:
                    cur_best = float(spd)
                if first_gain_trial is None and spd >= 1.25:
                    first_gain_trial = i
            best_curve.append(round(cur_best, 4))
        releases = arc.query_readonly("SELECT version_id, speedup_vs_baseline FROM releases WHERE state='released' AND invalidated=0")
        wall_traces = arc.query_readonly(
            "SELECT payload_json FROM traces WHERE role='trial' AND action='wall_checkpoint' ORDER BY seq ASC"
        )
        wall_curve = [json.loads(r["payload_json"]) for r in wall_traces] if wall_traces else []
        dedup_rows = arc.query_readonly("SELECT COUNT(*) AS n FROM traces WHERE action='dedup_hit'")
        dedup_hits = int(dedup_rows[0]["n"]) if dedup_rows else 0
        audit_rows = arc.query_readonly(
            "SELECT payload_json FROM traces WHERE role='audit' AND action='uniform_blind_audit' ORDER BY seq DESC LIMIT 1"
        )
        blind_audit = json.loads(audit_rows[0]["payload_json"]) if audit_rows else None
        out.append(
            {
                "run_id": meta["run_id"],
                "task_id": meta["task_id"],
                "playbook_mode": meta["playbook_mode"],
                "trials": len(trials),
                "dedup_hits": dedup_hits,
                "correct": sum(1 for t in trials if t["correct"] == 1),
                "robust": sum(1 for t in trials if t["correct"] == 1 and t["robust_verdict"] == "ROBUST"),
                "releases": len(releases),
                "best_speedup": round(cur_best, 4),
                "first_trial_ge_1_25x": first_gain_trial,
                "best_curve": best_curve,
                "best_curve_by_wall_s": [
                    {"elapsed_wall_s": w.get("elapsed_wall_s"), "best_speedup": w.get("best_speedup"), "trial_id": w.get("trial_id")}
                    for w in wall_curve
                ],
                "uniform_blind_audit": blind_audit,
            }
        )
    _pp(out)
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    runs_dirs = [Path(x) for x in (args.runs_dir or [])]
    run_dirs = [Path(x) for x in (args.run_dir or [])]
    campaign_jsons = [Path(x) for x in (args.campaign_json or [])]
    playbook_dir = Path(args.playbook_dir) if args.playbook_dir else None
    queue_dir = Path(args.queue_dir) if args.queue_dir else None
    if args.export_html:
        res = export_static_monitor(
            out_path=Path(args.export_html),
            runs_dirs=runs_dirs,
            run_dirs=run_dirs,
            campaign_jsons=campaign_jsons,
            playbook_dir=playbook_dir,
            queue_dir=queue_dir,
        )
        _pp(res)
        return 0
    serve_monitor(
        host=args.host,
        port=args.port,
        runs_dirs=runs_dirs,
        run_dirs=run_dirs,
        campaign_jsons=campaign_jsons,
        playbook_dir=playbook_dir,
        queue_dir=queue_dir,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cklab", description="Compounding Kernel Lab CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-run")
    p_init.add_argument("--task-config", required=True)
    p_init.add_argument("--run-dir", required=True)
    p_init.add_argument("--run-id", required=True)
    p_init.add_argument("--playbook-mode", default="off", choices=["off", "optional", "prior"])
    p_init.set_defaults(func=cmd_init_run)

    p_s = sub.add_parser("search")
    p_s.add_argument("--run-dir", required=True)
    p_s.add_argument("--playbook-dir", default="")
    p_s.add_argument("--playbook-mode", default="off", choices=["off", "optional", "prior"])
    p_s.add_argument("--playbook-filter", default="all", choices=["all", "hw_only", "trajectory_only"])
    p_s.add_argument("--playbook-readonly", action="store_true")
    p_s.add_argument("--playbook-include-code", action="store_true")
    p_s.add_argument("--plateau-breakout-rounds", type=int, default=2)
    p_s.add_argument("--exclude-task-id", action="append", default=[])
    p_s.add_argument("--controller", default="llm", choices=["llm", "ucb", "greedy"])
    p_s.add_argument("--gate-profile", default="strict", choices=["strict", "naive"])
    p_s.add_argument("--hardware-telemetry", default="on", choices=["on", "off"])
    p_s.add_argument("--no-dedup", action="store_true")
    p_s.add_argument("--model", default="")
    p_s.add_argument("--llm-url", default="")
    p_s.add_argument("--temperature", type=float, default=0.2)
    p_s.add_argument("--seed", type=int, default=None)
    p_s.add_argument("--max-trials", type=int, default=8)
    p_s.add_argument("--parallel-children", type=int, default=2)
    p_s.add_argument("--queue-dir", default="")
    p_s.add_argument("--worker-wait-s", type=float, default=300.0)
    p_s.add_argument("--request-timeout", type=float, default=360.0)
    p_s.add_argument("--device", default="cpu")
    p_s.add_argument("--warmup", type=int, default=8)
    p_s.add_argument("--iters", type=int, default=24)
    p_s.add_argument("--no-auto-promote", action="store_true")
    p_s.set_defaults(func=cmd_search)

    p_d = sub.add_parser("distill")
    p_d.add_argument("--run-dir", required=True)
    p_d.add_argument("--playbook-dir", required=True)
    p_d.add_argument("--use-llm", action="store_true")
    p_d.add_argument("--model", default="")
    p_d.add_argument("--llm-url", default="")
    p_d.set_defaults(func=cmd_distill)

    p_pl = sub.add_parser("playbook-list")
    p_pl.add_argument("--playbook-dir", required=True)
    p_pl.set_defaults(func=cmd_playbook_list)

    p_ps = sub.add_parser("playbook-seed-hw", help="Seed curated Blackwell B200/B300 hardware_lesson cards into Playbook")
    p_ps.add_argument("--playbook-dir", required=True)
    p_ps.set_defaults(func=cmd_playbook_seed_hw)

    p_q = sub.add_parser("query")
    p_q.add_argument("--run-dir", required=True)
    p_q.add_argument("--sql", required=True)
    p_q.set_defaults(func=cmd_query)

    p_a = sub.add_parser("audit")
    p_a.add_argument("--run-dir", required=True)
    p_a.set_defaults(func=cmd_audit)

    p_aa = sub.add_parser("audit-ablation")
    p_aa.add_argument("--run-dir", required=True)
    p_aa.add_argument("--queue-dir", default="")
    p_aa.add_argument("--worker-wait-s", type=float, default=300.0)
    p_aa.add_argument("--request-timeout", type=float, default=360.0)
    p_aa.add_argument("--device", default="cpu")
    p_aa.add_argument("--warmup", type=int, default=8)
    p_aa.add_argument("--iters", type=int, default=40)
    p_aa.add_argument("--claimed-best-only", action="store_true")
    p_aa.add_argument("--out-json", default="")
    p_aa.set_defaults(func=cmd_audit_ablation)

    p_p = sub.add_parser("promote")
    p_p.add_argument("--run-dir", required=True)
    p_p.add_argument("--trial-id", required=True)
    p_p.add_argument("--summary", required=True)
    p_p.set_defaults(func=cmd_promote)

    p_ws = sub.add_parser("worker-start")
    p_ws.add_argument("--api-base", default="")
    p_ws.add_argument("--workspace", required=True)
    p_ws.add_argument("--queue-dir", required=True)
    p_ws.add_argument("--repo-root", required=True)
    p_ws.add_argument("--display-name", required=True)
    p_ws.add_argument("--topic-id", default=DEFAULT_TOPIC_ID)
    p_ws.add_argument("--image", default=DEFAULT_IMAGE)
    p_ws.add_argument("--instance-type", default="ml.p6-b300.48xlarge")
    p_ws.add_argument("--shared-mount-pvc", default="")
    p_ws.add_argument("--shared-mount-check-path", default="")
    p_ws.add_argument("--gpus", type=int, default=1)
    p_ws.add_argument("--deadline", type=int, default=1800)
    p_ws.add_argument("--idle-timeout", type=int, default=900)
    p_ws.add_argument("--prelock-workers", type=int, default=2)
    p_ws.add_argument("--lock-during-compile", action="store_true")
    p_ws.set_defaults(func=cmd_worker_start)

    p_wst = sub.add_parser("worker-stop")
    p_wst.add_argument("--api-base", default="")
    p_wst.add_argument("--job-id", required=True)
    p_wst.add_argument("--queue-dir", default="")
    p_wst.set_defaults(func=cmd_worker_stop)

    p_cmp = sub.add_parser("compare-runs")
    p_cmp.add_argument("run_dirs", nargs="+")
    p_cmp.set_defaults(func=cmd_compare_runs)

    p_mon = sub.add_parser("monitor", help="Launch live Trial/Version flowchart monitor or export static HTML")
    p_mon.add_argument("--runs-dir", action="append", default=[], help="Directory containing cklab runs")
    p_mon.add_argument("--run-dir", action="append", default=[], help="Specific cklab run directory")
    p_mon.add_argument("--campaign-json", action="append", default=[], help="Classic kernel-lab campaign-state@1 JSON")
    p_mon.add_argument("--playbook-dir", default="", help="Shared Trajectory Playbook directory")
    p_mon.add_argument("--queue-dir", default="", help="Active GPU worker queue directory")
    p_mon.add_argument("--host", default="127.0.0.1")
    p_mon.add_argument("--port", type=int, default=8776)
    p_mon.add_argument("--export-html", default="", help="Export self-contained static HTML instead of serving")
    p_mon.set_defaults(func=cmd_monitor)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
