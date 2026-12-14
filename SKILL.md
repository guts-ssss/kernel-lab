---
name: kernel-lab
description: Zero-command autonomous GPU kernel optimization skill (Kernel Lab, powered by the Compounding Kernel Lab `cklab` v0.2 engine). Specify a target kernel (file path, symbol, PyTorch/Triton/CUDA op, or repo function) and optional hardware/budget; the agent automatically inspects the target, builds a frozen baseline + FP64 golden spec + isolated task workspace, auto-opens a continuously updating real-time Trial/Version flowchart monitor (and immediately surfaces its clickable link), runs compounding Playbook-guided GPU optimization with strict release gates, distills verified lessons back to the shared Playbook, and guarantees zero leaked GPUs on exit. Works across Codex, Claude Code, Cursor, OpenHands, and any shell-capable agent.
---

# Kernel Lab (`$kernel-lab`)

When the user invokes `$kernel-lab` (or loads this `SKILL.md` in any agent framework) and names a target kernel, **do not ask the user to run CLI commands manually**. You are the autonomous operator: inspect the target kernel, wire the task contract yourself, launch the auto-updating live visual monitor immediately, run the full optimization + strict verification + Playbook distillation lifecycle, and deliver the verified winner plus links.

For read-only analysis requests, adapt the workflow without launching GPU optimization jobs. For full measurement, qualification, and campaign record specifications, consult [references/evaluation.md](references/evaluation.md), [references/records.md](references/records.md), and the full legacy discipline in [references/legacy-kernel-lab-protocol.md](references/legacy-kernel-lab-protocol.md).

## Bundled runtime and references (portable across agent frameworks)

- Resolve `SKILL_DIR` as the directory containing this `SKILL.md`.
- Internal CLI wrapper (executed by the agent, never handed to the user as homework): `"$SKILL_DIR/scripts/kernel-lab"` (alias `"$SKILL_DIR/scripts/cklab"`, or `PYTHONPATH="$SKILL_DIR" python3 -m cklab.cli`).
- Default shared Playbook: `${CKLAB_PLAYBOOK_DIR:-./playbook}`. If absent, `run` auto-creates it and seeds Blackwell hardware lessons.
- Spec hooks & CLI reference: [references/cklab-tooling.md](references/cklab-tooling.md).
- Cross-framework reusable prompt templates: [references/agent-prompts.md](references/agent-prompts.md).
- Measurement, verification & release rules: [references/evaluation.md](references/evaluation.md) and [references/records.md](references/records.md).

## Autonomous Execution Protocol (follow in exact order)

### Step 1 — Inspect the target kernel & build the isolated task workspace automatically
1. Read the user's target kernel source (file path, function/module symbol, or operator description), input shapes/dtypes, and any existing tests or benchmarks in the repository.
2. Create a clean isolated task folder (e.g., `<work_root>/kernel_lab_tasks/<op_slug>/`) containing:
   - `baseline.py`: frozen unmodified copy/wrapper of the target kernel exposing `kernel_forward(...)` (never mutate the user's original repo file until a verified release is ready and approved/requested).
   - `spec.py`: deterministic `get_workloads()`, `get_robustness_workloads()` (including unaligned/non-power-of-two/edge shapes), `make_inputs(case, seed, device)`, and an independent FP64 `golden_reference(...)`. For standard PyTorch ops, wrap in ~10 lines via `cklab.scaffold.from_torch_module(...)`; for forward+backward ops, set `NEEDS_GRAD = True` and use `eval_case_outputs` / `compare_outputs` (see [references/cklab-tooling.md](references/cklab-tooling.md)).
   - `cklab.yaml`: compact config setting `name`, `family`, `dtype`, `hardware` (default `B300_sm103`), `workspace` (default `infra-flex`), `gpus` (default `1` or user-requested), `trials` (default `16`), `parallel: 2`, `playbook_dir`, and numerical tolerances (`atol`/`rtol`).
3. Smoke-verify `spec.py` + `baseline.py` before spending GPU budget (or run `"$SKILL_DIR/scripts/kernel-lab" run <task_dir> --dry-run`).

### Step 2 — Auto-open & continuously update the live visualization (mandatory)
Running `scripts/kernel-lab run <task_dir>` starts `LiveMonitorSession` **automatically by default** (no extra flags needed):
- Immediately upon startup, it launches a read-only localhost live dashboard (`http://127.0.0.1:<port>`, 5s `/api/snapshot` auto-poll), attempts to open the desktop browser if a GUI session exists, AND (when Apodex Share is configured) publishes an internal live URL (`https://s.apodex.site/<id>`) whose page automatically fetches new snapshots every 15s without losing pan/zoom or the selected node.
- On every completed search round, it re-exports `<run_dir>/monitor.html` and pushes the updated snapshot to the **same** live URL; on completion, it writes the final `COMPLETED SNAPSHOT` (`auto_reload_s=0`) so polling stops cleanly.
- **Required UX rule**: As soon as `[cklab:<run_id>] Live monitor ready: ...` (or `<run_dir>/monitor_session.json`) appears, **immediately send the clickable live URL (`share_url` and/or `local_url`) to the user in your progress update** so they can watch the Trial/Version DAG evolve in real time — never wait until the end of the run to reveal the dashboard.
- If running a manual/hybrid optimization loop (`init-run` + `record-trial` instead of `run`), instantiate `cklab.monitor.LiveMonitorSession(run_dir, playbook_dir=..., queue_dir=...).start()` before trial 1, call `.sync()` after every trial, and `.stop()` in `finally`.

### Step 3 — Execute optimization with strict gates & guaranteed GPU cleanup
- Launch `"$SKILL_DIR/scripts/kernel-lab" run <task_dir>` (pass `--device cuda` on a local GPU box, `--device cpu` only for dry CPU smoke tests, or leave default `--device hyperpod` on CPU dev hosts to auto-manage elastic HyperPod B300 workers via `FSxPoolEvaluator`).
- `run` automatically handles: warm-resume from `ledger.jsonl`, Playbook retrieval with strict anti-negative-transfer gates (`strict_dtype_match=True`, `suppress_high_hurt=True`, `min_score=1.5`, `diversify_source_tasks=True`, top-5 compact budget), Top-4 elite parent pinning, Blackwell/CUTLASS 4.4 SM100 API contract injection, 1x compile/JIT self-repair with atomic ledger hash sync, strict `release_checker` 4-stage promotion, final `audit`, `distill` back into the shared Playbook, and `try/finally` worker shutdown.
- After completion (or on any interruption/error), verify zero leaked cluster GPUs with `"$SKILL_DIR/scripts/kernel-lab" cleanup --workspace <workspace> --dry-run` (and stop any stragglers if `zero_remaining` is false).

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
"$SKILL_DIR/scripts/kernel-lab" init-task <task_dir> --template forward|fwd_bwd|quant_gemm|attention --name <op_name> --dtype bf16

# Run full autonomous lifecycle + auto-opened live monitor (localhost + optional Share auto-refresh)
"$SKILL_DIR/scripts/kernel-lab" run <task_dir> --gpus 1 --trials 16 --workspace infra-flex
#   Local GPU host: add `--device cuda` | Dry run: `--dry-run` | Disable Share sync: `--no-share-monitor`

# Monitor / health / guaranteed zero-leak cleanup
"$SKILL_DIR/scripts/kernel-lab" status <run_dir>
"$SKILL_DIR/scripts/kernel-lab" playbook-doctor --playbook-dir "${CKLAB_PLAYBOOK_DIR:-./playbook}"
"$SKILL_DIR/scripts/kernel-lab" cleanup --workspace infra-flex
```
