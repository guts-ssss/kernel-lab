---
name: cklab
description: Zero-command autonomous GPU kernel optimization skill (Compounding Kernel Lab, cklab v0.2). Give only a target kernel (file path, symbol, PyTorch/Triton/CUDA op, or repo function) and optional hardware/budget; the agent automatically inspects the target, builds the frozen baseline + FP64 golden spec + task workspace, starts an auto-updating real-time visual flowchart dashboard (and immediately surfaces its clickable link), runs compounding Playbook-guided GPU optimization with strict release gates, distills new lessons back to the shared Playbook, and guarantees zero leaked GPUs on exit. Works identically across Codex, Claude Code, Cursor, OpenHands, and any shell-capable coding agent.
---

# Compounding Kernel Lab (`cklab`)

When the user invokes `$cklab` (or loads this `SKILL.md` in any agent framework) and names a target kernel, **do not ask the user to run CLI commands manually**. You are the autonomous operator: inspect the target kernel, wire the task contract yourself, launch the auto-updating live visual monitor immediately, run the full optimization + strict verification + Playbook distillation lifecycle, and deliver the verified winner plus links.

## Locate the bundled runtime (portable across agent frameworks)

- Resolve `REPO_ROOT` as the root of this `kernel-lab` repository (or the directory containing `cklab/`).
- Internal CLI invocation (executed by you, never handed to the user as homework): `PYTHONPATH="$REPO_ROOT" python3 -m cklab.cli`.
- Default shared Playbook: `${CKLAB_PLAYBOOK_DIR:-./playbook}`. If missing, `cklab run` auto-creates and seeds Blackwell hardware lessons.
- Full CLI & spec-hook reference: [cklab-tooling.md](cklab-tooling.md).
- Cross-framework reusable prompt templates: [agent-prompts.md](agent-prompts.md).

## Autonomous Execution Protocol (follow in exact order)

### Step 1 — Inspect the target kernel & build the task directory automatically
1. Read the user's target kernel source (file path, function/module symbol, or operator description), input shapes/dtypes, and any existing test or benchmark in the repo.
2. Create a clean task folder (e.g., `<work_root>/cklab_tasks/<op_slug>/`) containing:
   - `baseline.py`: frozen unmodified copy/wrapper of the target kernel exposing `kernel_forward(...)` (never mutate the user's original repo file until a verified release is ready and approved/requested).
   - `spec.py`: deterministic `get_workloads()`, `get_robustness_workloads()` (including unaligned/non-power-of-two/edge shapes), `make_inputs(case, seed, device)`, and an independent FP64 `golden_reference(...)`. For standard PyTorch ops, wrap in ~10 lines via `cklab.scaffold.from_torch_module(...)`; for forward+backward ops, set `NEEDS_GRAD = True` and use `eval_case_outputs` / `compare_outputs` (see `references/workflow.md`).
   - `cklab.yaml`: compact config setting `name`, `family`, `dtype`, `hardware` (default `B300_sm103`), `workspace` (default `infra-flex`), `gpus` (default `1` or user-requested), `trials` (default `16`), `parallel: 2`, `playbook_dir`, and numerical tolerances (`atol`/`rtol`).
3. Smoke-verify `spec.py` + `baseline.py` quickly before spending GPU budget (or run `"$SKILL_DIR/scripts/cklab" run <task_dir> --dry-run`).

### Step 2 — Auto-open & continuously update the live visualization (mandatory)
`cklab run` launches `LiveMonitorSession` **automatically by default** (no extra flags needed):
- Immediately upon startup, it starts a read-only localhost live dashboard (`http://127.0.0.1:<port>`, 5s `/api/snapshot` auto-poll), attempts to open the desktop browser if a GUI session exists, AND (when Apodex Share is configured) publishes an internal live URL (`https://s.apodex.site/<id>`) whose page automatically fetches new snapshots every 15s without losing pan/zoom or selected node state.
- On every completed search round, `cklab run` re-exports `<run_dir>/monitor.html` and pushes the updated snapshot to the **same** live URL; on completion, it writes the final `COMPLETED SNAPSHOT` (`auto_reload_s=0`) so polling stops cleanly.
- **Required UX rule**: As soon as `[cklab:<run_id>] Live monitor ready: ...` (or `<run_dir>/monitor_session.json`) appears, **immediately send the clickable live URL (`share_url` and/or `local_url`) to the user in your progress update** so they can watch the Trial/Version DAG evolve in real time — never wait until the end of the run to reveal the dashboard.
- If running a manual/hybrid optimization loop (`init-run` + `record-trial` instead of `cklab run`), instantiate `cklab.monitor.LiveMonitorSession(run_dir, playbook_dir=..., queue_dir=...).start()` before trial 1 and call `.sync()` after every trial, `.stop()` in `finally`.

### Step 3 — Execute optimization with guaranteed GPU cleanup
- Launch `"$SKILL_DIR/scripts/cklab" run <task_dir>` (pass `--device cuda` when running directly on a local GPU box, `--device cpu` only for dry CPU smoke tests, or leave default `--device hyperpod` on CPU dev hosts to auto-manage elastic HyperPod B300 workers via `FSxPoolEvaluator`).
- `cklab run` automatically handles: warm-resume from `ledger.jsonl`, Playbook retrieval with strict anti-negative-transfer gates (`strict_dtype_match=True`, `suppress_high_hurt=True`, `min_score=1.5`, `diversify_source_tasks=True`, top-5 compact budget), Top-4 elite parent pinning, Blackwell/CUTLASS 4.4 SM100 API contract injection, 1x compile/JIT self-repair with ledger hash sync, strict `release_checker` 4-stage promotion, final `audit`, `distill` back into the shared Playbook, and `try/finally` worker shutdown.
- After completion (or on any interruption/error), verify zero leaked cluster GPUs with `"$SKILL_DIR/scripts/cklab" cleanup --workspace <workspace> --dry-run` (and stop any stragglers if `zero_remaining` is false).

### Step 4 — Deliver concrete verified results
Report to the user in plain language:
1. Clickable live/final visualization link (`share_url` / `local_url` / `monitor.html`).
2. Verified best release (`version_xxx` / `trial_xxx`), geomean & per-shape speedup vs fixed baseline, peak memory delta, FP64 error + drift + `ROBUST` audit status (`audit ok: true`).
3. What optimization mechanism won (Triton / CUDA C++ / CUTLASS / CuTe) and which Playbook cards were reused or newly distilled.
4. Path to the sealed winning kernel source (`<run_dir>/releases/<version_id>/source.py`), plus offer (or apply if already requested) clean integration back into the user's target repo with unit-test verification.

## Non-negotiable engineering rules

1. **External append-only lineage (no hidden in-context state):** Write candidate source files first, append to `ledger.jsonl`, and atomically rebuild read-only `archive.sqlite` (protected by SQLite authorizer). Warm restarts resume from `ledger.jsonl`.
2. **Separate canonical identities:** Keep `trial_001`…, `exec_001`…, and `version_001`… strictly separate. Failed or exploratory trials never advance release progress; the fixed starting `baseline` never counts as a release.
3. **Three comparison roles + independent reference:** Track `source_parent_id` (exact ancestor, including stepping stones), `release_comparison_parent_id` (previous qualified release), and immutable `fixed_starting_baseline`, plus an independent high-precision `golden_reference`.
4. **External verification gates:**
   - Pre-GPU static AST anti-cheat (blocks runtime timers, hidden `triton.autotune`, forbidden imports/I/O).
   - Runtime anti-cheat (input immutability + distinct outputs across distinct inputs).
   - Multi-replicate correctness + numerical dual-gate (error vs Golden + signed directional drift).
   - Robustness gate on edge/unaligned/stress shapes (`ROBUST` required for release).
   - Alternating paired A/B timing with L2 cache flush, rotating input/output slots (when footprint permits), SM clock throttling telemetry, compiled Triton resource introspection (`n_regs`/`n_spills`/`shared_bytes`), and separate incremental peak memory measurement.
5. **Mechanical release checker & 4-stage activation:** Never count a release unless `promote` / `release_checker` verifies source SHA-256, non-duplicate effective AST change, full case inventory, raw-sample recomputed budgets against BOTH comparators, and fresh-process public-entry loading (`qualified -> sealed -> activation-pending -> released`). Confirm completion with `audit` (`ok: true`).
6. **Compounding Trajectory Playbook:** Seed Blackwell hardware lessons (`playbook-seed-hw`), retrieve cross-task cards with contamination isolation (`exclude_task_ids`, `exclude_run_ids`), record per-trial empirical feedback (`helped`/`neutral`/`hurt`), and distill finished runs (`distill --use-llm`) into reusable `winning_transition`, `stepping_stone`, and `anti_pattern` cards.
7. **Always release GPU workers:** Call `worker-stop` / `cleanup` after evaluation/campaigns and confirm zero GPUs remain occupied.

## Internal CLI Reference (for the agent, not end-user homework)

```bash
# Scaffold starting files if bootstrapping from scratch
python3 -m cklab.cli init-task <task_dir> --template forward|fwd_bwd|quant_gemm|attention --name <op_name> --dtype bf16

# Run full autonomous lifecycle + auto-opened live monitor (localhost + Apodex Share auto-refresh)
python3 -m cklab.cli run <task_dir> --gpus 1 --trials 16 --workspace infra-flex
#   Local GPU host: add `--device cuda` | Dry run: `--dry-run` | Disable Share sync: `--no-share-monitor`

# Monitor / health / guaranteed zero-leak cleanup
python3 -m cklab.cli status <run_dir>
python3 -m cklab.cli playbook-doctor --playbook-dir "${CKLAB_PLAYBOOK_DIR:-./playbook}"
python3 -m cklab.cli cleanup --workspace infra-flex
```

## Production Defaults & Safeguards (v0.2)

- **Shared curated Playbook**: `${CKLAB_PLAYBOOK_DIR:-./playbook}` (seeded with Blackwell hardware lessons + high-SOL non-toxic trajectories).
- **Anti-negative-transfer retrieval gates**: `strict_dtype_match=True` (prevents NVFP4/FP8/BF16 cross-dtype contamination), `suppress_high_hurt=True` (auto-retires high-hurt cards), `min_score=1.5`, `diversify_source_tasks=True`, compact top-5 budget (`2 winning + 1 stepping + 1 anti + 1 hw`), and `min_win_speedup=1.10` distillation gate.
- **Search reliability**: Top-4 elite parent pinning + `baseline` anchor on long runs, lowest-speedup workload bottleneck sorting, Blackwell/CUTLASS 4.4 SM100 C++ API contract (`sm_100f`/`sm_100a`, no `using Tensor = at::Tensor`), and 1x automatic compile/JIT self-repair with atomic ledger hash sync.
- **Elastic HyperPod pool**: `FSxPoolEvaluator` starts as soon as `>=1` worker is ready, dispatches to the least-loaded live worker, relays requests across flex preemptions, rescues orphaned `running/` files after checking heartbeat `active_requests`, and stops all spawned workers in `try/finally`.

## Granular Low-Level Campaign Workflow (Ablations / Manual Hybrid Trials)

```bash
# 1. Seed hardware lessons into the shared Playbook
python3 -m cklab.cli playbook-seed-hw --playbook-dir <playbook_dir>
python3 -m cklab.cli playbook-list --playbook-dir <playbook_dir>

# 2. Start persistent B300 GPU evaluation worker on HyperPod
python3 -m cklab.cli worker-start \
  --workspace infra-flex --gpus 1 \
  --queue-dir <shared_queue_dir> --repo-root <repo_root> \
  --display-name cklab-b300 --topic-id <topic_id> \
  --image <ecr_image> --extra-pythonpath <optional_repo_paths>

# 3. Initialize a run with frozen baseline and task contract
python3 -m cklab.cli init-run \
  --task-config <contract.json> \
  --run-dir <run_dir> --run-id <run_id> \
  --playbook-mode prior

# 4. Optimize via autonomous LLM search and/or targeted engineering trials
python3 -m cklab.cli search \
  --run-dir <run_dir> --queue-dir <shared_queue_dir> \
  --playbook-dir <playbook_dir> --playbook-mode prior \
  --controller llm --max-trials 8 --parallel-children 2

python3 -m cklab.cli record-trial \
  --run-dir <run_dir> --source-file <candidate.py> \
  --parent-id <trial_or_baseline> --direction "..." --hypothesis "..." \
  --playbook-dir <playbook_dir> --queue-dir <shared_queue_dir> --auto-promote

# 5. Query lineage, audit releases, distill reusable trajectories, and visualize
python3 -m cklab.cli query --run-dir <run_dir> --sql "SELECT trial_id, state, geomean_speedup_vs_baseline FROM v_scored_trials"
python3 -m cklab.cli audit --run-dir <run_dir>
python3 -m cklab.cli distill --run-dir <run_dir> --playbook-dir <playbook_dir> --use-llm
python3 -m cklab.cli monitor --run-dir <run_dir> --playbook-dir <playbook_dir> --queue-dir <shared_queue_dir> --export-html <out.html>

# 6. Stop GPU worker when finished
python3 -m cklab.cli worker-stop --job-id <job_id> --queue-dir <shared_queue_dir>
```
