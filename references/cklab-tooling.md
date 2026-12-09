# `cklab` Companion Toolchain: Trajectory Playbook & Lineage Monitor

`cklab` is an optional, zero-dependency Python toolchain accompanying `kernel-lab`. It implements the skill's evidence-binding and release-gating contracts together with external append-only lineage archives, LLM controller + parallel child search, cross-task trajectory distillation (`TrajectoryPlaybook`), and a real-time Trial & Version flowchart monitor.

## Modules

| Module | Purpose |
|---|---|
| `cklab/archive.py` | Immutable source snapshots, append-only `ledger.jsonl`, atomic read-only `archive.sqlite` (enforced via `set_authorizer`), canonical `trial_001` / `exec_001` / `version_001` IDs, three comparison roles, `CONTINUATION.md`. |
| `cklab/hardware_model.py` | Reference GPU throughput profiles (B300/B200/H200/H100), low-latency vs high-throughput regime classification, HBM roofline floor estimation, and curated Blackwell `hardware_lesson` seed cards. |
| `cklab/verifier.py` | External checks outside the LLM: static AST & runtime anti-cheat, independent high-precision golden correctness, elementwise magnitude + directional-drift dual gate, robustness stress workloads (plus automatic `M=0`, `M=1`, non-contiguous stride probes), rotating cold-L2 paired timing with SM clock throttling check, compiled register/spill/shared-memory inspection, and separate incremental peak memory. |
| `cklab/release_checker.py` | Mechanical release auditor & 4-stage transition (`qualified -> sealed -> activation-pending -> released`) with fresh-process public entry verification and raw-sample budget recomputation. |
| `cklab/playbook.py` | Distills completed runs into structured `TrajectoryCard` items (`winning_transition`, `stepping_stone`, `anti_pattern`, demand-gated `hardware_lesson`), supports contamination-isolated cross-task retrieval (`exclude_task_ids` / `exclude_run_ids`), tracks closed-loop empirical feedback (`usage.jsonl`), and flags cards verified across ≥3 distinct tasks as `ready_for_helper_promotion`. |
| `cklab/search.py` | Stateless LLM Controller (`Query` RO SQL + hardware cost-model/roofline awareness + parallel `Expand`) & UCB baseline, parallel child code generation with pre-GPU static self-repair, code-hash dedup, and Warm Restart from ledger. |
| `cklab/gpu_worker.py` & `cklab/hyperpod.py` | Persistent GPU evaluation worker over a shared filesystem queue (decoupling compilation/import from exclusive GPU lock) plus optional remote cluster launcher. |
| `cklab/monitor.py` & `cklab/monitor_ui.html` | Real-time localhost monitoring dashboard (5s polling) and self-contained static HTML exporter rendering the Trial/Version relationship flowchart (`derives`, `sealed_as`, `release_chain`, `informs`, `rolled_back`), three-role inspector, per-workload table, and source diffs. Supports both `cklab` runs and classic `kernel-lab/campaign-state@1` JSON files. |

## Typical workflow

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
python3 -m cklab.cli compare-runs runs/exp2_cold runs/exp2_warm
```
