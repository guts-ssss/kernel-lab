# `cklab` Companion Toolchain: Trajectory Playbook & Lineage Monitor

`cklab` is an optional, zero-dependency Python toolchain accompanying `kernel-lab`. It implements the skill's evidence-binding and release-gating contracts together with external append-only lineage archives, LLM controller + parallel child search, cross-task trajectory distillation (`TrajectoryPlaybook`), and a real-time Trial & Version flowchart monitor.

## Modules

| Module | Purpose |
|---|---|
| `cklab/archive.py` | Immutable source snapshots, append-only `ledger.jsonl`, atomic read-only `archive.sqlite` (enforced via `set_authorizer`), canonical `trial_001` / `exec_001` / `version_001` IDs, three comparison roles, atomic `update_trial_source()` for compile self-repair, `CONTINUATION.md`. |
| `cklab/hardware_model.py` | Reference GPU throughput profiles (B300/B200/H200/H100), low-latency vs high-throughput regime classification, HBM roofline floor estimation, and curated Blackwell `hardware_lesson` seed cards. |
| `cklab/verifier.py` | External checks outside the LLM: static AST & runtime anti-cheat, independent high-precision golden correctness, elementwise magnitude + directional-drift dual gate, robustness stress workloads (plus automatic `M=0`, `M=1`, non-contiguous stride probes), rotating adaptive (`>=2x` hardware L2) paired timing with SM clock throttling check, Triton / CUDA C++ (`cuobjdump`) register-spill-shared-memory inspection, timing metadata, and separate incremental peak memory. |
| `cklab/release_checker.py` | Mechanical release auditor & 4-stage transition (`qualified -> sealed -> activation-pending -> released`) with fresh-process public entry verification (local or routed to the target GPU worker), conservative parallel-round release-parent recomputation, and raw-sample budget recomputation. |
| `cklab/playbook.py` | Distills completed runs into structured `TrajectoryCard` items (`winning_transition` gated by `min_win_speedup=1.10`, `stepping_stone`, `anti_pattern`, demand-gated `hardware_lesson`), enforces anti-negative-transfer retrieval (`strict_dtype_match=True`, `suppress_high_hurt=True`, `min_score`, `diversify_source_tasks=True`, contamination isolation), tracks closed-loop empirical feedback (`usage.jsonl`), and exposes `doctor()` & `merge_from()` ops helpers. |
| `cklab/search.py` | Stateless LLM Controller (`Query` RO SQL + hardware cost-model/roofline awareness + top-4 elite pinning + slowest-workload sorting + parallel `Expand`), UCB & greedy baselines, Blackwell/CUTLASS 4.4 SM100 C++ contract injection, 1x automatic compile/JIT self-repair, code-hash dedup, `on_round_complete` live-monitor hook, and Warm Restart from ledger. |
| `cklab/gpu_worker.py` & `cklab/hyperpod.py` | Lock-decoupled persistent GPU evaluation worker over shared FSx queues, per-request subprocess `PYTHONPATH` propagation, remote `probe_entry` support, HyperPod job lifecycle (`list_training_jobs`, `cleanup_cklab_jobs`), and elastic multi-worker `FSxPoolEvaluator` (starts on `>=1` ready worker, preemption relay, and `active_requests`-checked stale-orphan rescue). |
| `cklab/scaffold.py` & `cklab/adapters/sol_execbench.py` | 10-line `cklab.yaml` config loader, `init-task` project scaffolder (`forward`, `fwd_bwd`, `quant_gemm`, `attention`), `from_torch_module()` PyTorch onboarding helper, and thin SOL-ExecBench B200 (`sm_100a`) submission sanitizer. |
| `cklab/monitor.py` & `cklab/monitor_ui.html` | Real-time localhost monitoring dashboard (5s polling) and self-contained static HTML exporter rendering the Trial/Version relationship flowchart (`derives`, `sealed_as`, `release_chain`, `informs`, `rolled_back`), three-role inspector, per-workload table, and source diffs. Supports both `cklab` runs and classic `kernel-lab/campaign-state@1` JSON files. |

## 3-Command Production Quickstart (v0.2)

```bash
# 1. Scaffold a task directory (cklab.yaml + spec.py + baseline.py)
python3 -m cklab.cli init-task ./my_op --template forward --name my_fused_op --dtype bf16

# 2. Run full lifecycle: init/resume -> elastic GPU pool -> search + per-round monitor.html
#    -> strict audit -> distill into Playbook -> guaranteed GPU stop in try/finally
python3 -m cklab.cli run ./my_op --gpus 2 --trials 16 --workspace infra-flex
#    (Dry-run plan: `--dry-run`; local CPU smoke test: `--device cpu`)

# 3. Inspect progress, Playbook health, and guarantee zero leaked GPUs
python3 -m cklab.cli status ./my_op/runs/my_fused_op_run
python3 -m cklab.cli playbook-doctor --playbook-dir ./playbook
python3 -m cklab.cli cleanup --workspace infra-flex
```

## Low-Level / Ablation Workflow

```bash
# 1. Initialize a run from a task contract
python3 -m cklab.cli init-run \
  --task-config examples/tasks/fused_residual_rmsnorm_swiglu/contract.json \
  --run-dir runs/exp1_source --run-id exp1_source --playbook-mode off

# 2. Run search (local GPU or persistent shared-queue GPU worker via --queue-dir)
OPENAI_API_KEY=... python3 -m cklab.cli search \
  --run-dir runs/exp1_source --device cuda \
  --playbook-dir playbook --playbook-mode off \
  --controller llm --max-trials 8 --parallel-children 2

# 3. Distill verified trajectories into the shared cross-task Playbook
python3 -m cklab.cli distill --run-dir runs/exp1_source --playbook-dir playbook --use-llm

# Optional: seed demand-gated Blackwell B200/B300 hardware_lesson cards
python3 -m cklab.cli playbook-seed-hw --playbook-dir playbook

# 4. Reuse distilled cards on a DIFFERENT operator with strict contamination isolation
python3 -m cklab.cli init-run \
  --task-config examples/tasks/fused_layernorm_geglu_affine/contract.json \
  --run-dir runs/exp2_warm --run-id exp2_warm --playbook-mode prior
OPENAI_API_KEY=... python3 -m cklab.cli search \
  --run-dir runs/exp2_warm --device cuda \
  --playbook-dir playbook --playbook-mode prior \
  --controller llm --max-trials 6 --parallel-children 2

# 5. Monitor optimization live with Trial & Version flowchart (or export static HTML)
python3 -m cklab.cli monitor \
  --runs-dir runs --playbook-dir playbook --port 8776

python3 -m cklab.cli monitor \
  --runs-dir runs --playbook-dir playbook --campaign-json path/to/campaign.json \
  --export-html monitor.html

# 6. Audit releases and compare cold vs playbook runs
python3 -m cklab.cli audit --run-dir runs/exp2_warm
# Route fresh-process public-entry verification to the target GPU worker:
python3 -m cklab.cli audit --run-dir runs/exp2_warm --queue-dir path/to/worker_queue
python3 -m cklab.cli promote --run-dir runs/exp2_warm --trial-id trial_001 \
  --summary "verified entry" --queue-dir path/to/worker_queue
python3 -m cklab.cli compare-runs runs/exp2_cold runs/exp2_warm
```
