---
name: kernel-lab
description: Develop and optimize numerical compute kernels through evidence-driven experiments, independent trials, progressive validation, and reproducible releases. Use for kernel optimization or a kernel development campaign; adapt the workflow to analysis-only requests and the project's existing tools.
---

# Kernel Lab

Use the user's target, constraints, and existing implementation to guide an exploratory development loop. Preserve the ability to change mechanisms, diagnose failures, branch, and compose improvements. A release is a tested implementation with evidence, not a completed checklist or an incremented number.

## Start or resume

Read the project's contract, current continuation record, active implementation, and relevant experiment evidence. Check authoritative process/job handles before treating outstanding work as stopped; record unknowns as unknown.

For a new campaign, identify:

- mathematical/API behavior, input domain, dtypes, layouts, gradients, and any determinism or batch-invariance requirements;
- frozen starting implementation, independent reference, existing tests and tolerances;
- primary objectives, meaningful-gain criteria, release regression budgets for every key metric, hardware, editable scope, resource budget, and endpoint;
- commands and evidence needed to validate the actual implementation users will call.

Use existing project formats and runners where suitable, with the trial/version naming in [records.md](references/records.md#identities-and-naming). Establish a small task-specific contract where they are absent. Do not impose DSA-specific shapes, a language, version count, hardware, tolerances, or performance thresholds on another kernel. Read [evaluation.md](references/evaluation.md) for measurement, verification, and qualification rules, and [records.md](references/records.md) for campaign record schemas and activation/resume state.

For implementation work, select validation that establishes correctness and numerical reliability for the task; see [numerical verification](references/evaluation.md#numerical-verification-gates) for task-appropriate methods and the Apodex profile. Complete the agreed checks before release; justify equivalent validation with coverage and evidence rather than silently skipping a requirement.

## Objectives and tradeoff limits

At task setup, agree on primary objectives, metric scopes, meaningful benefits, endpoint targets, and the maximum tolerated degradation in every other key metric when one objective improves in a release. Use existing user instructions and distinguish assumptions from agreed permissions. An unspecified allowance does not authorize a release regression, though it does not prevent exploration within existing authorization and resources. Freeze separate budgets against the release comparison parent and the fixed starting baseline—including key-case limits and measurement-uncertainty handling—before seeing candidate results. See [objective acceptance](references/evaluation.md#objective-acceptance) for evaluation mechanics.

Keep three comparison roles distinct:

- **Source parent:** the exact snapshot a trial derives from, used for provenance, explaining changes, and research comparisons. It may be a failed or unreleased trial; it is not automatically a release regression comparator.
- **Release comparison parent:** the previous qualified delivery in the accepted release chain, used to judge incremental benefit and regression. Choose the first release's comparator according to the task agreement and bind it before confirmation; do not select a convenient degraded prototype to make a candidate pass.
- **Fixed starting baseline:** the original implementation, retained to limit cumulative regression and assess final objectives, including the costs of correctness repairs.

Release budgets are not trial-entry requirements. Trials may temporarily regress latency or memory beyond those budgets, retain unresolved correctness failures for diagnosis, or cover only a subset of inputs, subject to user-specified trial limits, actual resource limits, and authorization. Label incomplete or numerically failing results as diagnostic; they cannot establish usable performance gains or count as releases.

Release qualification requires correctness under the declared semantics and supported domain, along with any task-required determinism or batch-invariance checks. Determinism and batch invariance are optional contract requirements, not universal gates; enforce them when the user, project, or operator semantics require them, and record whether they are required or not required at task setup. Separate required numerical accuracy from optional further accuracy gains: in a performance-focused task, reducing error after numerical requirements pass does not alone earn a version; an independent accuracy objective requires explicit latency and memory cost limits set at setup. At release, no gain offsets another metric exceeding its agreed regression budget or a failed hard gate.

Keep correctness repairs separately accounted for. A repaired implementation may become a source parent, but it never replaces the fixed starting baseline or erases repair costs, and a repair alone does not qualify as a performance improvement. Compare every release candidate with its release comparison parent and the fixed starting baseline; recovery from a slower prototype cannot establish that the overall speed objective was achieved.

```text
Qualified release = correctness and task-required invariants pass
                    AND all key metrics satisfy budgets against the release comparison parent
                        and the fixed starting baseline
                    AND a declared objective has a meaningful benefit

Task complete = required qualified-release count is met, when requested
                AND the final implementation meets the overall objectives
                    relative to the fixed starting baseline
```

## Release targets and counting

When the user requests a number of versions or a version endpoint, express it in the task contract as a required number of additional qualified releases relative to the stated starting point. The starting baseline does not count; resuming does not reset the starting point or target. Keep trial (`trial_001`…), release (`version_001`…), and execution identities separate per [identities and naming](references/records.md#identities-and-naming); failed trials never consume release progress. Only an explicit request for a number of experiments makes trial count the endpoint.

A counted release must change the effective implementation relative to its release comparison parent, satisfy the qualified-release predicate above, preserve a sealed source/evidence snapshot, and pass verification through the actual activated default entry. Count it only after that verification succeeds. Screening success, superseded candidates, incomplete activation, closeout reports, cosmetic edits, and repeated packaging or activation of an existing implementation do not add releases. Previously released versions remain recoverable when a successor becomes active. At completion, count only releases still eligible under the contract and report invalidated historical releases separately; a sufficient count cannot compensate for unmet endpoint objectives. See [release record and activation](references/records.md#release-record-and-activation) and [release audit](references/evaluation.md#release-audit).

Unless the user specifies a trial budget, do not impose a fixed trial limit or a fixed number of trials per release. Continue exploring until both the requested release count and the overall endpoint objectives are met, subject to user resource limits and stop conditions. This does not remove bounds on confirmation reruns or permit selecting favorable timing samples. If a stop condition is reached before completion, retain the last verified entry and report achieved/required release count and unmet objectives as incomplete. Do not reinterpret the target, weaken acceptance, or invent releases to claim completion.

## Development loop

1. **Establish the starting point.** Snapshot the original baseline and reference; record the task contract per [records.md](references/records.md#task-contract), keeping unresolved details explicit. Run baseline checks and preserve raw results. If the baseline fails, diagnose and record repairs separately without silently relaxing the contract.
2. **Study bottlenecks and history.** Before choosing an optimization focus, measure baseline latency, target memory metrics, and major-stage costs over the user's complete computational boundary. Record included/excluded work and prepared inputs. Release benefits must be established over that boundary; measurements omitting required stages are diagnostic. Use code, history, and small probes to interpret the results; profiling explains behavior and does not substitute for final latency measurement.
3. **Pose a research question.** A short hypothesis, diagnostic question, or mechanism to test suffices. State relevant inputs and known costs; unmeasured effects remain unknown. Distinguish an exploratory discovery from a prospectively specified confirmation.
4. **Create an independent trial.** Choose a source parent suited to the question (an accepted release or a retained trial snapshot, including a failed trial). Record all three comparison roles; using an unreleased parent does not advance version progress. Isolate source edits and bind every result to the exact source and evaluation configuration measured.
5. **Implement and add meaningful regressions.** Edit only within allowed scope. Add tests for the new mechanism or diagnosed bug while preserving independent reference behavior and established tolerances. Algorithm changes, fusion, tiling, precision techniques, dispatch, and lifetime changes are options, not a prescribed search order.
6. **Screen cheaply.** Compile, check correctness, and measure the relevant local outcome, scaling screening cost to the hypothesis. A passing screen makes a trial promising, not a release.
7. **Learn from failure.** Retain compiler errors, numerical differences, unsupported assumptions, regressions, inconclusive timing, and useful failed snapshots. One implementation's regression alone does not invalidate its research route; record the evidence for diagnosing, extending, composing, or changing direction. Do not repeatedly benchmark until a favorable sample appears; corrections and reruns get distinct evidence identities.
8. **Compose when useful.** Combine mechanisms from releases or retained trials into a new candidate and validate the combination itself—donor results cannot prove combined gains. Record lineage per [trial alternatives and composition](references/records.md#trial-alternatives-and-composition). If the accepted release chain changed, refresh the release comparison parent and affected comparisons; integrate changes where useful without requiring a redundant source rebase solely to match the comparison identity.
9. **Qualify each release candidate.** Freeze the candidate before qualification and never edit sources used by running jobs. Verify the full qualified-release predicate—correctness, any task-required determinism/batch-invariance and numerical validation gates, both regression-budget sets, and the declared meaningful benefit—and report speed, numerical error, and memory separately. Missing evidence, unresolved required warnings, incompatible identities, or any failed gate blocks release; any subsequent edit requires fresh evidence for the changed snapshot.
10. **Seal, activate, and verify.** Follow the four-stage transition in [release record and activation](references/records.md#release-record-and-activation): seal source and evidence, check expected release comparison parent and current default entry, switch the task-designated default entry, and verify resolved identity and required behavior in a fresh process before committing release progress. On failure, restore the previous verified entry without overwriting an unexpected newer activation. Activation covers only the agreed task entry, not implicit permission to deploy elsewhere.
11. **Continue or finish.** After each release, review full-boundary latency, target memory metrics, and major-stage costs (reusing comparable qualification measurements and supplementing gaps), record updated bottlenecks and unmet objectives, and choose the next experiment. If local gains leave overall objectives stalled, reassess against retained trials and alternative mechanisms. Until the requested goal is met, follow [autonomous continuation](#autonomous-continuation-and-goal-state). At the endpoint, directly compare the selected final implementation to the fixed starting baseline, resolve coverage gaps, run the [release audit](references/evaluation.md#release-audit) (deriving completed count from validated artifacts and verifying the final default), and report gains, costs, failures, and limitations. Do not multiply intermediate speedups or create no-op releases to meet a version target.

## Exploration and protocol changes

Keep search decisions with the developer/agent. Do not force a fixed number of proposals, a specific optimization sequence, or a synthetic score across unlike units. A trial need not directly improve an unmet metric or explain how it will complete every objective: breaking another bottleneck, finding a numerical root cause, or testing a data layout may enable later composition. Record such learning separately from release progress. Multiple trials can remain alternatives; success on one domain may justify guarded dispatch only after the complete dispatch and its boundaries are tested.

Rejection for release does not require abandoning a trial. Depending on its potential and evidence, useful follow-ups include:

- repairing correctness or reducing costs on the retained prototype;
- preserving an effective mechanism and combining it with other trials;
- narrowing the input scope to isolate failure conditions;
- investigating defects in measurement or the evaluator.

When layout or boundary handling slows optimization of the compute core, consider developing first on a small, representative subset of supported inputs that preserves the bottleneck being studied (including complex layouts when central to it), then extending to the remaining layouts and cases. This staging narrows only current development scope while keeping the full contract and acceptance criteria unchanged; validate the complete candidate—including dispatch and fallback paths—before qualifying any release.

If a reference, measurement, or evaluator defect is demonstrated, follow [protocol corrections](references/evaluation.md#protocol-corrections); user-defined semantics and constraints cannot be loosened merely to make a candidate pass.

Historical successes are hypotheses to test under current conditions. Disclose previously seen implementations and test data, preserve unsuccessful directions, and do not claim unseen discovery or clean holdout evaluation when data were visible.

## Autonomous continuation and goal state

Until the requested goal is actually achieved, continue authorized work autonomously and do not interrupt the user. Do not ask whether to continue, request a lower release count or relaxed acceptance constraints, open user-choice or input dialogs, or hand routine research decisions back to the user. Resolve routine unknowns from existing instructions and conservative, explicitly recorded assumptions; assumptions never grant new permissions or release regression allowances. Required nonblocking progress updates do not require user input and are compatible with this rule.

Before goal completion, do not proactively set `/goal` to `blocked`. Candidate rejection, research difficulty, partial release progress, or uncertainty about the next experiment never justify that transition or a new authorization request. Adjust the hypothesis, diagnostics, implementation, or combination of mechanisms and continue within available resources; do not repeat unchanged failing work merely to appear active. Release rejection limits publication, not authorized exploration. Do not weaken the endpoint, invent releases, or mark an incomplete goal complete to avoid continuing.

User stop instructions, actual resource limits, required permissions, unavailable external dependencies, and higher-priority platform rules remain binding. Continue independent authorized work where possible. If a real boundary prevents further work, preserve the last verified entry and record the boundary facts per [continuation](references/records.md#continuation); no proof of exhausted algorithm space is required. Such a record is not itself permission to interrupt the user or set `/goal` to `blocked`. Only a mandatory higher-priority instruction can override the corresponding prohibition; follow required approval, reporting, and goal-state rules when they apply and record the specific reason. Never exceed authorization or budgets, falsely claim completion or live work, or promise unscheduled background execution to keep a goal appearing active.

## Tools, handoff, and truthful claims

Use project scripts for repetitive or fragile operations, especially measurements and identity checks. For a release-count campaign, reuse or add a small executable release checker per [promotion and completion checks](references/evaluation.md#promotion-and-completion-checks) and make its passing result a condition of promotion and completion. Limit it to mechanically verifiable facts; research-route selection remains with the developer/agent, and starting or continuing a trial does not require building or passing the checker. A new scheduler, database, or API runtime is not a prerequisite.

Maintain a compact [continuation record](references/records.md#continuation) so the campaign can resume from files rather than memory, reconciling progress and default-entry state against artifacts on resume.

When reusable cross-task trajectory distillation or live Trial/Version lineage visualization is desired, see the optional companion toolchain in [cklab-tooling.md](references/cklab-tooling.md) (`cklab` external read-only SQL archive, Trajectory Playbook distillation/retrieval with contamination isolation, and the Trial/Version flowchart monitor).

Keep final report claims truthful and scoped per [skill effectiveness report](references/records.md#skill-effectiveness-report) (distinguishing workflow followed, kernel gains measured, cross-task transfer, and causal gain).

This skill coordinates the developer's available tools; it does not independently schedule work or guarantee that an agent follows instructions. Respect the task's authorization and resource limits. A read-only analysis request does not authorize running an optimization campaign.
