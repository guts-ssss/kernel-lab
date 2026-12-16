"""Unified CLI for Compounding Kernel Lab (cklab)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .archive import RunArchive
from .hyperpod import DEFAULT_IMAGE, DEFAULT_TOPIC_ID, FSxPoolEvaluator, FSxQueueEvaluator, HyperPodClient
from .llm import LLMClient
from .models import TaskContract, load_json
from .monitor import LiveMonitorSession, export_static_monitor, serve_monitor
from .playbook import TrajectoryPlaybook, distill_run_to_playbook
from .release_checker import audit_run_releases, promote_trial_to_release
from .scaffold import DEFAULT_PROD_PLAYBOOK_DIR, DEFAULT_WORKSPACE, VALID_TEMPLATES, init_task_scaffold, load_task_config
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

    entry_probe = None
    if args.queue_dir:
        qeval = FSxQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        evaluator = qeval.evaluate
        entry_probe = qeval.probe_entry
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
        compile_self_repair=not args.no_compile_repair,
        strict_dtype_match=not args.no_strict_dtype,
        suppress_high_hurt=not args.no_suppress_high_hurt,
        entry_probe=entry_probe,
        streaming_slots=not args.no_streaming_slots,
        child_max_inner_turns=args.child_inner_turns,
        fast_screen_enabled=not args.no_fast_screen,
        robustness_on_best_only=args.robustness_on_best_only,
    )
    _pp(summary)
    return 0


def cmd_init_task(args: argparse.Namespace) -> int:
    res = init_task_scaffold(
        dest_dir=Path(args.dest_dir),
        template=args.template,
        name=args.name or None,
        dtype=args.dtype or None,
        family=args.family or None,
        hardware=args.hardware,
        workspace=args.workspace,
        gpus=args.gpus,
        trials=args.trials,
        playbook_dir=args.playbook_dir,
        overwrite=args.overwrite,
    )
    _pp(res)
    return 0


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def cmd_run(args: argparse.Namespace) -> int:
    """One-command production lifecycle: init/resume -> GPU pool/local -> search+monitor -> audit -> distill -> guaranteed cleanup."""
    contract, defaults, cfg_path = load_task_config(Path(args.task))
    workspace = args.workspace or defaults["workspace"]
    gpus = args.gpus if args.gpus is not None else int(defaults["gpus"])
    trials = args.trials if args.trials is not None else int(defaults["trials"])
    parallel = args.parallel if args.parallel is not None else int(defaults["parallel"])
    playbook_dir_str = args.playbook if args.playbook is not None else defaults["playbook_dir"]
    playbook_mode = args.playbook_mode or (defaults["playbook_mode"] if playbook_dir_str else "off")
    model = args.model or defaults["model"]
    llm_url = args.llm_url or defaults["llm_url"]
    temperature = args.temperature if args.temperature is not None else float(defaults["temperature"])
    seed = args.seed if args.seed is not None else defaults["seed"]
    warmup = args.warmup if args.warmup is not None else int(defaults["warmup"])
    iters = args.iters if args.iters is not None else int(defaults["iters"])
    run_id = args.run_id or f"{contract.task_id}_run"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (Path(defaults["runs_dir"]) / run_id).resolve()
    monitor_html = run_dir / "monitor.html"

    device_mode = (args.device or "hyperpod").lower()
    use_hyperpod = device_mode == "hyperpod" and not args.queue_dir
    plan = {
        "config_path": str(cfg_path),
        "task_id": contract.task_id,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device_mode": device_mode,
        "workspace": workspace if use_hyperpod else None,
        "gpus": gpus if use_hyperpod else 0,
        "trials": trials,
        "parallel": parallel,
        "playbook_dir": playbook_dir_str or None,
        "playbook_mode": playbook_mode,
        "distill": not args.no_distill,
        "monitor_html": str(monitor_html),
        "model": model,
    }
    if args.dry_run:
        _pp({"dry_run": True, "plan": plan})
        return 0

    # Auto-init or warm-resume run archive
    if (run_dir / "ledger.jsonl").exists():
        archive = RunArchive(run_dir)
    else:
        base_code = Path(contract.baseline_source_path).read_text(encoding="utf-8")
        archive = RunArchive.init_run(
            run_dir=run_dir,
            run_id=run_id,
            contract=contract,
            baseline_code=base_code,
            playbook_mode=playbook_mode,
        )

    playbook: TrajectoryPlaybook | None = None
    if playbook_dir_str and playbook_mode != "off":
        pb_path = Path(playbook_dir_str)
        playbook = TrajectoryPlaybook(pb_path)
        if not (pb_path / "cards.jsonl").exists():
            playbook.seed_blackwell_hardware_lessons()
        playbook.rebuild_db()

    spawned_jobs: list[tuple[str, Path]] = []
    pool_eval: FSxPoolEvaluator | None = None
    hp: HyperPodClient | None = None
    active_queue_dir: Path | None = None
    live_mon: LiveMonitorSession | None = None
    monitor_info: dict[str, Any] = {"monitor_html": str(monitor_html)}

    try:
        entry_probe = None
        if args.queue_dir:
            qdirs = [Path(x.strip()) for x in str(args.queue_dir).split(",") if x.strip()]
            active_queue_dir = qdirs[0]
            if len(qdirs) == 1:
                qeval = FSxQueueEvaluator(qdirs[0], timeout_s=defaults["request_timeout"])
                qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
                evaluator = qeval.evaluate
                entry_probe = qeval.probe_entry
            else:
                pool_eval = FSxPoolEvaluator(qdirs, timeout_s=defaults["request_timeout"])
                pool_eval.wait_for_any_ready(timeout_s=args.worker_wait_s)
                evaluator = pool_eval.evaluate
                entry_probe = pool_eval.probe_entry
        elif use_hyperpod:
            hp = HyperPodClient(api_base=args.api_base or None)
            n_workers = max(1, int(gpus))
            repo_root = Path(args.repo_root).resolve() if args.repo_root else _default_repo_root()
            qdirs = []
            ts_tag = int(time.time()) % 100000
            for idx in range(n_workers):
                qd = run_dir / "queues" / f"worker_{idx + 1}"
                qdirs.append(qd)
                dname = f"cklab-{contract.task_id[:12]}-{ts_tag}-w{idx + 1}"[:29]
                created = hp.submit_worker_job(
                    workspace_name=workspace,
                    queue_dir=qd,
                    repo_root=repo_root,
                    display_name=dname,
                    topic_id=args.topic_id,
                    gpus=1,
                    deadline_s=int(defaults["deadline"]),
                    idle_timeout_s=int(defaults["idle_timeout"]),
                    image=args.image,
                    shared_mount_pvc=args.shared_mount_pvc or None,
                    shared_mount_check_path=args.shared_mount_check_path or None,
                    extra_pythonpath=defaults["extra_pythonpath"],
                    per_request_timeout_s=float(defaults["request_timeout"]),
                    bootstrap_cmd=defaults["bootstrap_cmd"],
                    prelock_workers=max(1, min(2, parallel)),
                )
                jid = str(created.get("id") or "")
                if jid:
                    spawned_jobs.append((jid, qd))
            active_queue_dir = qdirs[0]
            pool_eval = FSxPoolEvaluator(qdirs, timeout_s=float(defaults["request_timeout"]))
            pool_eval.wait_for_any_ready(timeout_s=args.worker_wait_s)
            evaluator = pool_eval.evaluate
            entry_probe = pool_eval.probe_entry
        else:
            local_dev = "cuda" if device_mode == "cuda" else "cpu"

            def _local_eval(**kwargs: Any) -> dict[str, Any]:
                return evaluate_candidate(device=local_dev, **kwargs)

            evaluator = _local_eval

        if not args.no_live_monitor:
            live_mon = LiveMonitorSession(
                run_dir=run_dir,
                playbook_dir=playbook.playbook_dir if playbook is not None else None,
                queue_dir=active_queue_dir,
                port=args.monitor_port,
                enable_http=True,
                enable_share=not args.no_share_monitor,
                open_browser=not args.no_open_browser,
                title=f"cklab Live · {contract.name} ({run_id})",
            )
            monitor_info = live_mon.start()
            print(
                f"[cklab:{run_id}] Live monitor ready: "
                + (f"share={monitor_info['share_url']} " if monitor_info.get("share_url") else "")
                + (f"local={monitor_info['local_url']} " if monitor_info.get("local_url") else "")
                + f"html={monitor_info['monitor_html']}",
                flush=True,
            )

        def _refresh_monitor(_round_idx: int, _info: dict[str, Any]) -> None:
            nonlocal monitor_info
            if live_mon is not None:
                monitor_info = live_mon.sync(final=False)
            else:
                export_static_monitor(
                    out_path=monitor_html,
                    run_dirs=[run_dir],
                    playbook_dir=playbook.playbook_dir if playbook is not None else None,
                    queue_dir=active_queue_dir,
                )

        llm = LLMClient(model=model or None, base_url=llm_url or None, temperature=temperature, seed=seed)
        search_summary = run_search_campaign(
            archive=archive,
            evaluator=evaluator,
            llm=llm,
            playbook=playbook,
            playbook_mode=playbook_mode,
            controller_type=args.controller,
            max_trials=trials,
            parallel_children=parallel,
            auto_promote=not args.no_auto_promote,
            warmup=warmup,
            iters=iters,
            compile_self_repair=not args.no_compile_repair,
            on_round_complete=_refresh_monitor,
            entry_probe=entry_probe,
            streaming_slots=not args.no_streaming_slots,
            child_max_inner_turns=args.child_inner_turns,
            fast_screen_enabled=not args.no_fast_screen,
            robustness_on_best_only=args.robustness_on_best_only,
        )
        _refresh_monitor(0, {})
        audit_res = audit_run_releases(archive, entry_probe=entry_probe)
        distill_res = None
        if (not args.no_distill) and playbook is not None:
            distill_res = distill_run_to_playbook(archive=archive, playbook=playbook, llm_client=None)
        if live_mon is not None:
            monitor_info = live_mon.sync(final=True)
        else:
            _refresh_monitor(0, {})

        result = {
            "plan": plan,
            "search": search_summary,
            "audit": audit_res,
            "distill": distill_res,
            "monitor": monitor_info,
            "monitor_html": str(monitor_html),
        }
        _pp(result)
        return 0
    finally:
        if live_mon is not None:
            live_mon.stop()
        if pool_eval is not None:
            pool_eval.close(signal_workers_stop=bool(spawned_jobs))
        if hp is not None and spawned_jobs:
            for jid, qd in spawned_jobs:
                try:
                    FSxQueueEvaluator(qd).signal_stop()
                except Exception:
                    pass
                try:
                    hp.stop_job(jid)
                except Exception:
                    pass


def cmd_status(args: argparse.Namespace) -> int:
    """One-screen terminal dashboard for a cklab run (plus optional GPU worker queue heartbeats)."""
    run_dir = Path(args.run_dir).resolve()
    archive = RunArchive(run_dir)
    meta = archive.get_run_meta()
    trials = archive.query_readonly(
        "SELECT trial_id, source_parent_id, state, correct, robust_verdict, "
        "geomean_speedup_vs_baseline, median_latency_ms, failure_category, direction "
        "FROM v_scored_trials WHERE is_baseline = 0 ORDER BY trial_id ASC"
    )
    base_rows = archive.query_readonly(
        "SELECT median_latency_ms, peak_memory_mb FROM v_scored_trials WHERE trial_id = 'baseline' LIMIT 1"
    )
    best_rows = archive.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
    releases = archive.query_readonly(
        "SELECT version_id, trial_id, speedup_vs_baseline FROM releases WHERE state='released' AND invalidated=0 ORDER BY version_id ASC"
    )
    repairs = archive.query_readonly("SELECT payload_json FROM traces WHERE action = 'compile_self_repair'")
    repairs_used = len(repairs)
    repairs_ok = sum(1 for r in repairs if json.loads(r["payload_json"]).get("succeeded"))

    # Discover worker heartbeats from explicit --queue-dir or run_dir/queues/*
    qdirs: list[Path] = []
    if args.queue_dir:
        qdirs.extend(Path(x.strip()) for x in str(args.queue_dir).split(",") if x.strip())
    elif (run_dir / "queues").is_dir():
        qdirs.extend(sorted(p for p in (run_dir / "queues").iterdir() if p.is_dir()))

    workers: list[dict[str, Any]] = []
    now = time.time()
    for qd in qdirs:
        hb_p = qd / "worker_heartbeat.json"
        if hb_p.exists():
            try:
                hb = load_json(hb_p)
                age_s = round(max(0.0, now - float(hb.get("epoch", 0))), 1)
                workers.append(
                    {
                        "queue": qd.name,
                        "state": hb.get("state"),
                        "host": hb.get("host"),
                        "age_s": age_s,
                        "alive": hb.get("state") in ("ready", "idle", "busy") and age_s < 90.0,
                        "active_requests": hb.get("active_requests") or [],
                        "processed": hb.get("processed_requests", 0),
                    }
                )
            except Exception:
                workers.append({"queue": qd.name, "state": "unreadable", "alive": False})
        else:
            workers.append({"queue": qd.name, "state": "no_heartbeat", "alive": False})

    passed = sum(1 for t in trials if t["correct"] == 1)
    robust = sum(1 for t in trials if t["correct"] == 1 and t["robust_verdict"] == "ROBUST")
    best = best_rows[0] if best_rows else None
    summary = {
        "run_id": meta["run_id"],
        "task_id": meta["task_id"],
        "family": meta["operator_family"],
        "dtype": meta["dtype"],
        "hardware": meta["hardware_target"],
        "playbook_mode": meta["playbook_mode"],
        "trials_total": len(trials),
        "trials_passed": passed,
        "trials_robust": robust,
        "compile_repairs": {"used": repairs_used, "succeeded": repairs_ok},
        "baseline_median_ms": base_rows[0]["median_latency_ms"] if base_rows else None,
        "best_trial_id": best["trial_id"] if best else None,
        "best_speedup": round(float(best["geomean_speedup_vs_baseline"]), 4) if (best and best["geomean_speedup_vs_baseline"]) else 1.0,
        "best_median_ms": best["median_latency_ms"] if best else None,
        "releases": releases,
        "workers": workers,
        "recent_trials": [
            {
                "trial_id": t["trial_id"],
                "parent": t["source_parent_id"],
                "state": t["state"],
                "ok": bool(t["correct"]),
                "robust": t["robust_verdict"],
                "speedup": round(float(t["geomean_speedup_vs_baseline"]), 4) if t["geomean_speedup_vs_baseline"] else None,
                "direction": str(t["direction"] or "")[:72],
            }
            for t in trials[-3:]
        ],
    }
    if args.json:
        _pp(summary)
        return 0

    best_str = (
        f"{summary['best_trial_id']} ({summary['best_speedup']:.3f}x, {summary['best_median_ms']:.4f} ms)"
        if summary["best_trial_id"] and summary["best_median_ms"] is not None
        else f"{summary['best_trial_id'] or 'baseline'} ({summary['best_speedup']:.3f}x)"
    )
    lines = [
        f"cklab status | run={summary['run_id']} task={summary['task_id']} ({summary['family']} / {summary['dtype']} / {summary['hardware']})",
        f"  Trials   : {summary['trials_total']} done | {passed} passed | {robust} ROBUST | compile repairs {repairs_ok}/{repairs_used}",
        f"  Best     : {best_str} | Releases: {len(releases)}",
    ]
    if workers:
        w_parts = [
            f"{w['queue']}={w['state']}(age={w.get('age_s', '?')}s, active={len(w.get('active_requests', []))})"
            for w in workers
        ]
        lines.append("  Workers  : " + ", ".join(w_parts))
    if summary["recent_trials"]:
        lines.append("  Recent   :")
        for rt in summary["recent_trials"]:
            sp = f"{rt['speedup']:.3f}x" if rt["speedup"] is not None else "FAIL"
            lines.append(
                f"    - {rt['trial_id']} (from {rt['parent'] or '-'}) [{rt['state']}] {sp} | {rt['direction']}"
            )
    print("\n".join(lines))
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    hp = HyperPodClient(api_base=args.api_base or None)
    res = hp.cleanup_cklab_jobs(
        workspace_name=args.workspace,
        name_prefix=args.prefix,
        dry_run=args.dry_run,
    )
    _pp(res)
    return 0 if res.get("zero_remaining") or args.dry_run else 1


def cmd_playbook_doctor(args: argparse.Namespace) -> int:
    pb = TrajectoryPlaybook(Path(args.playbook_dir))
    res = pb.doctor(prune_high_hurt=args.prune)
    _pp(res)
    return 0


def cmd_playbook_merge(args: argparse.Namespace) -> int:
    pb = TrajectoryPlaybook(Path(args.playbook_dir))
    results = []
    for src in args.sources:
        results.append(
            pb.merge_from(
                Path(src),
                min_win_sol=args.min_win_sol,
                skip_high_hurt=not args.include_high_hurt,
            )
        )
    _pp({"playbook_dir": str(pb.playbook_dir), "merges": results, "total_cards": len(pb.list_cards())})
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    playbook = TrajectoryPlaybook(Path(args.playbook_dir))
    llm = LLMClient(model=args.model or None, base_url=args.llm_url or None) if args.use_llm else None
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
    entry_probe = None
    if getattr(args, "queue_dir", ""):
        qeval = FSxQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        entry_probe = qeval.probe_entry
    res = audit_run_releases(archive, entry_probe=entry_probe)
    _pp(res)
    return 0 if res["ok"] else 1


def cmd_audit_ablation(args: argparse.Namespace) -> int:
    archive = RunArchive(Path(args.run_dir))
    if args.queue_dir:
        qeval = FSxQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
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
    entry_probe = None
    if getattr(args, "queue_dir", ""):
        qeval = FSxQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        entry_probe = qeval.probe_entry
    res = promote_trial_to_release(
        archive,
        trial_id=args.trial_id,
        mechanism_summary=args.summary,
        entry_probe=entry_probe,
    )
    _pp(res)
    return 0 if res.get("promoted") else 1


def cmd_record_trial(args: argparse.Namespace) -> int:
    """Register, evaluate (GPU worker or local), optionally record Playbook usage & promote a candidate file."""
    from .playbook import infer_mechanism_tags

    archive = RunArchive(Path(args.run_dir))
    contract = archive.load_contract()
    spec_path = Path(contract.problem_spec_path)
    baseline_src = Path(
        archive.query_readonly("SELECT source_path FROM trials WHERE trial_id = 'baseline'")[0]["source_path"]
    )

    entry_probe = None
    if args.queue_dir:
        qeval = FSxQueueEvaluator(Path(args.queue_dir), timeout_s=args.request_timeout)
        qeval.wait_for_worker_ready(timeout_s=args.worker_wait_s)
        evaluator = qeval.evaluate
        entry_probe = qeval.probe_entry
    else:
        def _local_eval(**kwargs: Any) -> dict[str, Any]:
            return evaluate_candidate(device=args.device, **kwargs)
        evaluator = _local_eval

    # Ensure fixed starting baseline has been evaluated first
    base_evals = archive.query_readonly("SELECT exec_id FROM executions WHERE trial_id = 'baseline' LIMIT 1")
    if not base_evals:
        base_res = evaluator(
            task_spec_path=spec_path,
            baseline_source_path=baseline_src,
            candidate_source_path=baseline_src,
            public_entry_symbol=contract.public_entry_symbol,
            budget=contract.budget,
            warmup=args.warmup,
            iters=args.iters,
            run_robustness=True,
            is_baseline_self=True,
        )
        archive.record_execution("baseline", base_res, stage="baseline")

    code = Path(args.source_file).read_text(encoding="utf-8")
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    cited_cards = [c.strip() for c in (args.cited_cards or "").split(",") if c.strip()]
    donors = [d.strip() for d in (args.donors or "").split(",") if d.strip()]
    mtags = infer_mechanism_tags(code, tags)
    trec = archive.register_trial(
        code=code,
        source_parent_id=args.parent_id,
        direction=args.direction,
        hypothesis=args.hypothesis,
        mechanism_tags=mtags,
        cited_card_ids=cited_cards,
        donor_ids=donors,
    )
    tid = trec["trial_id"]
    rel_parent_id = trec["release_comparison_parent_id"]
    if rel_parent_id == "baseline":
        rel_src = baseline_src
    else:
        rrow = archive.query_readonly("SELECT sealed_source_path FROM releases WHERE version_id = ?", (rel_parent_id,))
        rel_src = Path(rrow[0]["sealed_source_path"]) if rrow else baseline_src

    eval_res = evaluator(
        task_spec_path=spec_path,
        baseline_source_path=baseline_src,
        candidate_source_path=Path(trec["source_path"]),
        public_entry_symbol=contract.public_entry_symbol,
        budget=contract.budget,
        warmup=args.warmup,
        iters=args.iters,
        run_robustness=not args.skip_robustness,
        is_baseline_self=False,
        release_parent_source_path=rel_src,
    )
    p_rows = archive.query_readonly(
        "SELECT geomean_speedup_vs_baseline FROM v_scored_trials WHERE trial_id = ?",
        (args.parent_id,),
    )
    p_spd = float(p_rows[0]["geomean_speedup_vs_baseline"]) if (p_rows and p_rows[0]["geomean_speedup_vs_baseline"]) else 1.0
    c_spd = eval_res.get("geomean_speedup_vs_baseline")
    if c_spd is not None and p_spd > 0:
        eval_res["geomean_speedup_vs_source_parent"] = float(c_spd) / p_spd

    stage = "qualification" if (eval_res.get("correct") and eval_res.get("robust_verdict") == "ROBUST") else "screen"
    ev = archive.record_execution(tid, eval_res, stage=stage)

    if args.playbook_dir and cited_cards:
        pb = TrajectoryPlaybook(Path(args.playbook_dir))
        meta = archive.get_run_meta()
        spd_vs_p = eval_res.get("geomean_speedup_vs_source_parent")
        if ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] != "NOT_ROBUST" and spd_vs_p and spd_vs_p >= 1.03:
            outcome = "helped"
        elif (not ev["correct"]) or (not ev["anti_cheat_pass"]) or ev["robust_verdict"] == "NOT_ROBUST" or (spd_vs_p is not None and spd_vs_p < 0.97):
            outcome = "hurt"
        else:
            outcome = "neutral"
        for cid in cited_cards:
            pb.record_usage(
                card_id=cid,
                target_run_id=meta["run_id"],
                target_task_id=contract.task_id,
                target_trial_id=tid,
                outcome=outcome,
                measured_speedup_vs_parent=spd_vs_p,
                measured_speedup_vs_baseline=c_spd,
                notes=args.direction[:140],
            )

    promo = None
    if args.auto_promote and ev["correct"] and ev["anti_cheat_pass"] and ev["robust_verdict"] == "ROBUST":
        promo = promote_trial_to_release(
            archive=archive,
            trial_id=tid,
            mechanism_summary=f"{args.direction} | {args.hypothesis}",
            exec_id=ev["exec_id"],
            entry_probe=entry_probe,
        )
    _pp(
        {
            "trial_id": tid,
            "exec_id": ev["exec_id"],
            "status": ev["status"],
            "correct": ev["correct"],
            "robust_verdict": ev["robust_verdict"],
            "geomean_speedup_vs_baseline": eval_res.get("geomean_speedup_vs_baseline"),
            "geomean_speedup_vs_release_parent": eval_res.get("geomean_speedup_vs_release_parent"),
            "geomean_speedup_vs_source_parent": eval_res.get("geomean_speedup_vs_source_parent"),
            "median_latency_ms": eval_res.get("median_latency_ms"),
            "baseline_median_latency_ms": eval_res.get("baseline_median_latency_ms"),
            "peak_memory_mb": eval_res.get("peak_memory_mb"),
            "baseline_peak_memory_mb": eval_res.get("baseline_peak_memory_mb"),
            "failure_summary": ev.get("failure_summary"),
            "promoted": promo,
        }
    )
    return 0


def cmd_worker_start(args: argparse.Namespace) -> int:
    hp = HyperPodClient(api_base=args.api_base or None)
    extra_env: dict[str, str] = {}
    for item in (args.env or []):
        if "=" in item:
            k, v = item.split("=", 1)
            extra_env[k.strip()] = v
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
        shared_mount_pvc=args.shared_mount_pvc or None,
        shared_mount_check_path=args.shared_mount_check_path or None,
        extra_pythonpath=args.extra_pythonpath,
        per_request_timeout_s=args.request_timeout,
        bootstrap_cmd=args.bootstrap_cmd,
        extra_env=extra_env or None,
        prelock_workers=args.prelock_workers,
        lock_during_compile=args.lock_during_compile,
    )
    _pp({"job_id": created.get("id"), "name": created.get("name"), "phase": created.get("phase")})
    return 0


def cmd_worker_stop(args: argparse.Namespace) -> int:
    if args.queue_dir:
        FSxQueueEvaluator(Path(args.queue_dir)).signal_stop()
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
    p_s.add_argument("--playbook-readonly", action="store_true", help="Do not mutate Playbook usage/confidence during ablation replicates")
    p_s.add_argument("--playbook-include-code", action="store_true", help="Include raw code snippets in Playbook cards (disabled by default to avoid backend anchoring)")
    p_s.add_argument("--plateau-breakout-rounds", type=int, default=2, help="After N rounds without >=1%% gain, release Playbook anchoring and encourage paradigm shifts (0 disables)")
    p_s.add_argument("--exclude-task-id", action="append", default=[], help="Extra task_id(s) to exclude from Playbook retrieval")
    p_s.add_argument("--controller", default="llm", choices=["llm", "ucb", "greedy"])
    p_s.add_argument("--gate-profile", default="strict", choices=["strict", "naive"])
    p_s.add_argument("--hardware-telemetry", default="on", choices=["on", "off"], help="Inject B300 specs, roofline, and regs/spills/smem into prompts")
    p_s.add_argument("--no-dedup", action="store_true", help="Disable code deduplication")
    p_s.add_argument("--no-compile-repair", action="store_true", help="Disable 1x automatic compile/JIT self-repair")
    p_s.add_argument("--no-strict-dtype", action="store_true", help="Allow cross-dtype trajectory card retrieval")
    p_s.add_argument("--no-suppress-high-hurt", action="store_true", help="Do not auto-retire high-hurt Playbook cards")
    p_s.add_argument("--child-inner-turns", type=int, default=3, help="Max inner fast-screen + repair turns per child (default 3)")
    p_s.add_argument("--no-streaming-slots", action="store_true", help="Use synchronous round barrier instead of async streaming slot refill")
    p_s.add_argument("--no-fast-screen", action="store_true", help="Disable 1st-workload fast screen before full multi-workload timing")
    p_s.add_argument("--robustness-on-best-only", action="store_true", help="Defer full robustness checks until a candidate rivals/beats current best")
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

    p_pd = sub.add_parser("playbook-doctor", help="Inspect Playbook health, Rule-of-3 promotions, and optionally prune toxic high-hurt cards")
    p_pd.add_argument("--playbook-dir", required=True)
    p_pd.add_argument("--prune", action="store_true", help="Prune cards with hurt>=5 and help_rate<20%%")
    p_pd.set_defaults(func=cmd_playbook_doctor)

    p_pm = sub.add_parser("playbook-merge", help="Import high-quality non-toxic cards from one or more source Playbook directories")
    p_pm.add_argument("--playbook-dir", required=True)
    p_pm.add_argument("--from", dest="sources", action="append", required=True, help="Source Playbook directory (repeatable)")
    p_pm.add_argument("--min-win-sol", type=float, default=0.70)
    p_pm.add_argument("--include-high-hurt", action="store_true")
    p_pm.set_defaults(func=cmd_playbook_merge)

    p_it = sub.add_parser("init-task", help="Scaffold a ready-to-run task directory (cklab.yaml + spec.py + baseline.py)")
    p_it.add_argument("dest_dir", help="Target directory for the new task")
    p_it.add_argument("--template", default="forward", choices=list(VALID_TEMPLATES))
    p_it.add_argument("--name", default="")
    p_it.add_argument("--dtype", default="")
    p_it.add_argument("--family", default="")
    p_it.add_argument("--hardware", default="B300_sm103")
    p_it.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    p_it.add_argument("--gpus", type=int, default=1)
    p_it.add_argument("--trials", type=int, default=16)
    p_it.add_argument("--playbook-dir", default=DEFAULT_PROD_PLAYBOOK_DIR)
    p_it.add_argument("--overwrite", action="store_true")
    p_it.set_defaults(func=cmd_init_task)

    p_run = sub.add_parser("run", help="One-command lifecycle: init/resume -> GPU pool/local -> search+monitor -> audit -> distill -> cleanup")
    p_run.add_argument("task", help="Task directory, cklab.yaml, or contract.json")
    p_run.add_argument("--run-id", default="")
    p_run.add_argument("--run-dir", default="")
    p_run.add_argument("--workspace", default="")
    p_run.add_argument("--gpus", type=int, default=None)
    p_run.add_argument("--trials", type=int, default=None)
    p_run.add_argument("--parallel", type=int, default=None)
    p_run.add_argument("--playbook", default=None, help="Shared Playbook directory (pass '' to disable)")
    p_run.add_argument("--playbook-mode", default="", choices=["", "off", "optional", "prior"])
    p_run.add_argument("--device", default="hyperpod", choices=["hyperpod", "cuda", "cpu"])
    p_run.add_argument("--queue-dir", default="", help="Use existing worker queue dir(s), comma-separated")
    p_run.add_argument("--api-base", default="")
    p_run.add_argument("--shared-mount-pvc", default="")
    p_run.add_argument("--shared-mount-check-path", default="")
    p_run.add_argument("--repo-root", default="")
    p_run.add_argument("--topic-id", default=DEFAULT_TOPIC_ID)
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--controller", default="llm", choices=["llm", "ucb", "greedy"])
    p_run.add_argument("--model", default="")
    p_run.add_argument("--llm-url", default="")
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--warmup", type=int, default=None)
    p_run.add_argument("--iters", type=int, default=None)
    p_run.add_argument("--worker-wait-s", type=float, default=600.0)
    p_run.add_argument("--no-auto-promote", action="store_true")
    p_run.add_argument("--no-compile-repair", action="store_true")
    p_run.add_argument("--child-inner-turns", type=int, default=3, help="Max inner fast-screen + repair turns per child (default 3)")
    p_run.add_argument("--no-streaming-slots", action="store_true", help="Use synchronous round barrier instead of async streaming slot refill")
    p_run.add_argument("--no-fast-screen", action="store_true", help="Disable 1st-workload fast screen before full multi-workload timing")
    p_run.add_argument("--robustness-on-best-only", action="store_true", help="Defer full robustness checks until a candidate rivals/beats current best")
    p_run.add_argument("--no-distill", action="store_true")
    p_run.add_argument("--monitor-port", type=int, default=8776, help="Preferred localhost port for auto-opened live monitor")
    p_run.add_argument("--no-live-monitor", action="store_true", help="Disable auto-opened live HTTP/Share monitor during run")
    p_run.add_argument("--no-share-monitor", action="store_true", help="Keep localhost live monitor but skip remote Share live sync")
    p_run.add_argument("--no-open-browser", action="store_true", help="Do not invoke desktop webbrowser.open()")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="One-screen terminal dashboard for a cklab run and its worker queues")
    p_st.add_argument("run_dir", help="Path to the cklab run directory")
    p_st.add_argument("--queue-dir", default="", help="Optional comma-separated worker queue dir(s)")
    p_st.add_argument("--json", action="store_true", help="Output structured JSON instead of formatted summary")
    p_st.set_defaults(func=cmd_status)

    p_cl = sub.add_parser("cleanup", help="Stop all active cklab HyperPod jobs in a workspace and verify zero remain")
    p_cl.add_argument("--api-base", default="")
    p_cl.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    p_cl.add_argument("--prefix", default="cklab")
    p_cl.add_argument("--dry-run", action="store_true")
    p_cl.set_defaults(func=cmd_cleanup)

    p_q = sub.add_parser("query")
    p_q.add_argument("--run-dir", required=True)
    p_q.add_argument("--sql", required=True)
    p_q.set_defaults(func=cmd_query)

    p_a = sub.add_parser("audit")
    p_a.add_argument("--run-dir", required=True)
    p_a.add_argument("--queue-dir", default="")
    p_a.add_argument("--worker-wait-s", type=float, default=300.0)
    p_a.add_argument("--request-timeout", type=float, default=360.0)
    p_a.set_defaults(func=cmd_audit)

    p_aa = sub.add_parser("audit-ablation", help="Run uniform strict blind audit on a completed run (claimed-best & oracle-filtered best)")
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
    p_p.add_argument("--queue-dir", default="")
    p_p.add_argument("--worker-wait-s", type=float, default=300.0)
    p_p.add_argument("--request-timeout", type=float, default=360.0)
    p_p.set_defaults(func=cmd_promote)

    p_rt = sub.add_parser("record-trial", help="Register, evaluate, and optionally promote a candidate Python file")
    p_rt.add_argument("--run-dir", required=True)
    p_rt.add_argument("--source-file", required=True)
    p_rt.add_argument("--parent-id", default="baseline")
    p_rt.add_argument("--direction", required=True)
    p_rt.add_argument("--hypothesis", required=True)
    p_rt.add_argument("--tags", default="")
    p_rt.add_argument("--cited-cards", default="")
    p_rt.add_argument("--donors", default="")
    p_rt.add_argument("--playbook-dir", default="")
    p_rt.add_argument("--queue-dir", default="")
    p_rt.add_argument("--worker-wait-s", type=float, default=300.0)
    p_rt.add_argument("--request-timeout", type=float, default=360.0)
    p_rt.add_argument("--device", default="cpu")
    p_rt.add_argument("--warmup", type=int, default=8)
    p_rt.add_argument("--iters", type=int, default=24)
    p_rt.add_argument("--skip-robustness", action="store_true")
    p_rt.add_argument("--auto-promote", action="store_true")
    p_rt.set_defaults(func=cmd_record_trial)

    p_ws = sub.add_parser("worker-start")
    p_ws.add_argument("--api-base", default="")
    p_ws.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    p_ws.add_argument("--queue-dir", required=True)
    p_ws.add_argument("--repo-root", required=True)
    p_ws.add_argument("--display-name", required=True)
    p_ws.add_argument("--topic-id", default=DEFAULT_TOPIC_ID)
    p_ws.add_argument("--image", default=DEFAULT_IMAGE)
    p_ws.add_argument("--shared-mount-pvc", default="")
    p_ws.add_argument("--shared-mount-check-path", default="")
    p_ws.add_argument("--extra-pythonpath", default="")
    p_ws.add_argument("--request-timeout", type=float, default=360.0)
    p_ws.add_argument("--bootstrap-cmd", default="")
    p_ws.add_argument("--env", action="append", default=[])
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
