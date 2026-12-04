# Minimal campaign records

Prefer the project's existing record formats, with the required trial/version identities below. Plain Markdown, JSON, diffs, and logs are sufficient; no database or prescribed enclosing directory layout is required.

## Task contract

Record the requested endpoint, fixed starting baseline and reference identities, public semantics, supported domain, implementation constraints, primary objectives, hard gates, benchmark/confirmation method, available resources, and stop conditions. Distinguish initial assumptions and unresolved limits from agreed permissions and verified facts, and record any subsequent protocol change with its reason and impact (see [protocol corrections](evaluation.md#protocol-corrections)).

For each key metric in release acceptance, record:

- unit, direction of improvement, measurement phase, and required cases;
- meaningful-gain threshold, maximum tolerated regression against the release comparison parent, maximum cumulative regression against the fixed starting baseline, and final endpoint target;
- uncertainty handling and any aggregate weights/per-case limits;
- allowed cost in every other key metric whenever one objective can justify a release tradeoff (an unspecified cost allowance is not unlimited), plus explicit latency/memory budgets if accuracy is an independent objective;
- actual resource limits and any user-specified trial limits, kept distinct from release regression budgets.

Record correctness checks and whether determinism or batch invariance is required by the contract; when required, record their checks and observable scope. Keep correctness repairs in a separate ledger identifying the original defect, repair trial, validation, costs versus the fixed starting baseline, and whether the full release predicate permits counting it, while preserving the original baseline identity and measurements throughout the campaign.

Before confirmation, record the chosen numerical validation and affected output/gradient coverage, including applicability of project-specific profiles; any inapplicability or equivalent validation requires its rationale and evidence (an omitted decision is not an exemption).

For a version target, record the following in the project's existing format:

| Field | Meaning |
|---|---|
| Starting point and `target_release_count` | Required additional qualified releases, excluding the starting baseline; map any endpoint label to this count explicitly. |
| Comparison identities | Source ancestry, release comparison chain (previous qualified delivery or first-release agreed comparator), and fixed starting baseline. Count separate release branches only if requested; retain donor trials. |
| Acceptance rules | Declared meaningful benefits, required evidence, numerical and any task-required invariant gates, both regression-budget sets per key metric, and separate repair accounting. |
| Overall objectives | Explicit final targets against the fixed starting baseline. |
| Default entry and final selection | Authorized import/call path to activate and requested final version (normally the final accepted successor unless specified otherwise). |
| Resource limits and stop conditions | Limits independent of trial count; do not invent a trial cap from the release target. |

## Identities and naming

Use `trial_001`, `trial_002`, and so on for trials, and `version_001`, `version_002`, and so on for releases. These are the only forms for new trial/release directory basenames, metadata IDs, report labels, and continuation records. Use independently increasing positive integers, zero-padded to three digits below 1000 and written in full thereafter. Do not use abbreviations, suffix variants, or alternative names. The starting baseline is not a counted version.

Keep execution identities distinct: a rerun of unchanged source gets a new execution identity associated with its existing trial, never another trial/version count. Changes to a frozen implementation require a new trial ID. Never reuse an identity for different sealed content. A reserved version ID in pending or failed activation state does not advance qualified-release progress; derive that count from verified releases, not the largest numeric suffix. Display release progress separately from trials attempted and executions performed.

When resuming historical campaigns, retain existing immutable source/evidence paths and their recorded identities. Apply this convention to all newly allocated trial/version identities; do not rename sealed historical artifacts to satisfy the new naming convention.

## Trial record

Keep the `trial_001`-style identifier, source parent, current release comparison parent, fixed starting baseline, short research question, changed files/patch or snapshot, and any donor mechanisms used. Trials need not predict benefits for every objective or populate full release evidence; unknown effects remain unknown. Each execution records source identity, exact command, environment, actual input/seed scope, start/end or live handle, log/result paths, and observations. Identify comparison roles wherever measurements are available so source-parent diagnostics stay separate from release and endpoint verdicts.

Use clear state labels that distinguish `untested`, `screen-passed`, `qualified`, `sealed`, `activation-pending`, and `released`, and keep infrastructure failures, implementation failures, and inconclusive measurements distinguishable. Record a failure's scope without treating release rejection as abandonment of its source or mechanisms. A repair or rerun adds evidence instead of replacing an earlier failure; edits to a frozen failed prototype get a new trial ID with that prototype as source parent.

## Release record and activation

Bind each `version_001`-style release to its source parent, release comparison parent, fixed starting baseline, contributing trial IDs, effective implementation diff and mechanism, declared meaningful benefit, every release-comparison-parent and fixed-baseline budget verdict, source/build manifest, protocol/reference/evaluator identities, required raw evidence, and actual-entry verification receipt. Attribute repairs and extra accuracy separately from performance gains. Keep the qualification snapshot and its evidence immutable; append activation or invalidation records referencing that snapshot rather than editing sealed implementation or replacing prior results. Field names and enclosing storage layout may vary.

Record full numerical qualification evidence here, linking earlier diagnostic executions rather than requiring every trial to run full qualification. For the [Apodex profile](evaluation.md#apodex-profile), include:

- alignment/accuracy objective; candidate, working-precision reference, and golden identities plus golden-validation evidence;
- evaluator version/configuration, input distribution and seed scope, comparison dtype, and bucket definition;
- effect-size/rounding floors, thresholds, sampling budget, and stopping rule;
- actual replicate count, stop reason, separate magnitude and drift results, and fit/fallback status.

Whenever these gates run, preserve raw per-replicate measurements in immutable execution evidence, even if the evaluator overwrites a latest-results summary. Link validation controls and any WARN exception to its diagnosed cause, acceptance rationale, applicable scope, and the other gate's passing evidence; an exception cannot waive a hard constraint or carry over without candidate-specific revalidation.

Use these state transitions (or equivalent project states):

1. **Qualified to sealed:** verify the conjunctive release predicate and required evidence against the frozen candidate, then preserve the source and evidence manifest under a unique pending `version_001`-style identity. A pending attempt does not advance qualified-release progress.
2. **Sealed to activation-pending:** record the previous verified entry and expected release comparison parent, verify both are still current, and switch the task's default entry atomically or via the project's recoverable equivalent. Serialize promotions or check accepted-release and current-entry identities at the switch to avoid overwriting a newer release.
3. **Activation-pending to released:** in a fresh process, load the normal public entry, record its resolved implementation/build identity, and run the contract's entry checks. Verify the entry still selects this snapshot before recording the activation receipt and committing release progress.
4. **Failed or interrupted activation:** retain logs and pending state. On failure, restore the prior verified entry only if the default still points to this pending candidate. On resume, inspect the actual pointer, receipts, and job state before finishing or rolling back; never infer release success from a switched pointer or a completed candidate test alone.

Once released, a version retains its historical activation receipt when a successor becomes current; it need not remain the active default to count. Rollback or reactivation of an existing release is an activation event, not a new release. Keep historical releases and currently eligible deliverables distinguishable. If a later finding invalidates a release's hard gates, append the finding, exclude it from a target requiring usable versions, and report the shortfall without erasing history or reusing its identity.

## Trial alternatives and composition

Retain alternatives and useful mechanisms from failed trials with their known tradeoffs and limitations. When composing, record the source parent, donors, application order, conflict decisions, and final tested snapshot. If the accepted release chain changes before activation, record the refreshed release comparison parent and updated qualification comparisons, and verify that activation does not overwrite an unexpected newer release.

## Continuation

Record the following to allow file-based resumption:

- requested endpoint, achieved/required eligible release count (plus historical count if different), all three comparison identities, actual default entry, canonical trial/version IDs, and any pending qualification/sealing/activation stage;
- latest release-comparison-parent and fixed-baseline metric results, remaining release regression budgets, separately accounted repair costs, and unmet final objectives (used to prioritize without requiring every next trial to improve them directly);
- launched task handles with their source snapshots, resource ownership, unresolved errors, and the next useful research action.

Recompute progress from release artifacts on resume and reconcile it with the actual entry; counters are summaries, not authority. A continuation record does not schedule work, and a status file, stale lock, or old log line is not a live-process check; never restart an uncertain job solely because a monitoring call timed out.

Continue authorized research per the [autonomous continuation rule](../SKILL.md#autonomous-continuation-and-goal-state). When a real resource, permission, external-dependency, user, or platform boundary prevents further work, record the observed condition and evidence, its impact, independent work still possible, what would allow resumption, and the achieved/required count plus unmet objectives without altering the endpoint. If a mandatory higher-priority rule requires an override (such as user approval, reporting, or a goal-state change), record that requirement and the action taken.

## Skill effectiveness report

Link real actions and artifacts to the workflow's phases. Preserve whether the skill was read before the work and any changes made to the skill during the campaign, noting departures and why they were appropriate. Reading a skill or passing its metadata validator does not demonstrate behavioral adoption.

Distinguish four claim levels in the final report: **workflow followed**, **kernel gains measured** (from direct endpoint measurements), **skill transferred** (tested on a separate kernel/task using the same general instructions), and **causal gain** (requires a controlled comparison, not an uncontrolled before/after run). Keep task-specific constants and DSA history outside the general skill, and disclose prior exposure rather than calling a historically informed replay blind discovery.
