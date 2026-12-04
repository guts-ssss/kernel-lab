# Evidence and measurement

Apply only requirements relevant to the operator and requested claim. Reuse existing validated evaluators and document their coverage; do not infer coverage from a green exit code alone.

## Objective acceptance

These checks govern release qualification and task completion; exploratory trial rules, the three comparison roles, and the accuracy/repair principles are defined in [SKILL.md](../SKILL.md#objectives-and-tradeoff-limits).

Evaluate the conjunctive release predicate across all required workloads, including cases outside the one selected to demonstrate a gain:

- **Budgets and aggregates:** freeze both release-comparison-parent and fixed-baseline limits per key metric before confirmation. An aggregate may be used only with frozen weights and required per-case limits; improvement in one case or metric never cancels an over-budget regression in another. A tradeoff is eligible only within its pre-agreed limits.
- **Uncertainty:** freeze the treatment of measurement uncertainty separately from permitted tradeoffs; uncertainty cannot make an unverified budget pass.
- **Fixed metric definitions:** keep each declared metric and measurement phase fixed—for example, lower forward-retained storage cannot stand in for a required F+B peak reduction. Report auxiliary measurements alongside the declared objective rather than switching which metric determines success.
- **Correctness repairs vs. budgets:** record a repair's error, latency, and memory effects against the fixed starting baseline. A repair qualifies as a counted release only if the full release predicate (including the declared meaningful benefit) holds. If correctness and agreed cost budgets cannot both be satisfied, retain the repair evidence and report the optimization goal as incomplete; do not weaken correctness or silently accept the costs.
- **Lineage and endpoint checks:** retain source-bound comparisons against both the release comparison parent (incremental usefulness) and the fixed starting baseline (cumulative limits); source-parent comparisons explain the experiment and are not release budget checks unless explicitly required. Refresh affected comparisons if the accepted release chain changes. Comparable unchanged-path evidence may be reused only with justified source and workload identity. At completion, directly measure the final implementation against the fixed baseline across all endpoint targets and budgets; neither recovery from a degraded prototype nor merely collecting endpoint measurements establishes task success.

## Correctness

Separate the independent mathematical reference from the source parent and release comparison parent; matching a parent does not prove mathematical correctness. Include all requested outputs, auxiliary outputs, and gradients. Specify loss/upstream gradients, masked and empty behavior, aliasing, layout, boundary cases, and dispatch boundaries where relevant.

Use error measures appropriate to the numerical domain. Relative error is unstable near zero; preserve absolute error and rounding-floor evidence when relevant. Match nonfinite patterns according to the contract rather than dropping them. Distinguish approximate correctness, determinism on repeated identical inputs, and bitwise equivalence to another implementation; no universal bitwise requirement applies to every optimization.

Repeated-input determinism and batch invariance are optional contract requirements rather than universal release gates; require them only when specified by the user, project, or operator semantics. When required, define them under the operator's actual semantics: compare sample-local observables under reordered, duplicated, and mixed batches with matching per-sample inputs and upstream gradients. Batch-aggregated outputs and parameter gradients require their own semantic and repeated-identical-batch checks; they are not expected to match across different batches. Any invariant gate enabled by the contract must pass before a performance or optional accuracy benefit can qualify a release. When not required, do not fabricate a gate or claim those properties without evidence.

Preserve existing tests and tolerances. Additional tests must assert observable behavior or a meaningful invariant. Validate native public dtypes; report the scope of any higher-precision intermediate calculation. Use a bounded reference for large inputs only after validating its equivalence on tractable inputs. Code sanitizers are additional evidence, not a complete proof of memory safety or mathematical correctness.

### Numerical verification gates

Choose validation for the task's semantics and numerical risks, including affected outputs and gradients. Justify the method's coverage and reliability; an equivalent method needs evidence that it supports the required claims. Exact/invariant checks may suit integer or data-movement kernels, while changed floating-point behavior needs appropriate error and bias evidence. Retain applicable project requirements; lack of a tool or a favorable result is not justification for omitting a required check.

#### Apodex profile

When the project requires Apodex-style validation or the task selects this profile, use [Apodex verification](https://github.com/ApodexAI/apodex-core/tree/427959f2a4bd7cb072e369b74b8dc22160dbe6c6/apodex_core/verification): separate error-magnitude and directional-drift gates. Prefer its evaluator when compatible; a validated project equivalent is acceptable. Pin the evaluator version and configuration, but do not treat this profile's two-gate form, upstream thresholds, dtypes, or sampling budgets as universal requirements for other tasks.

Before confirmation, record applicability and coverage. Changes that may alter floating-point behavior, including fusion, accumulation/reduction order, casts, precision, or approximations, must pass both gates on affected outputs and gradients before release, subject only to the scoped WARN policy below. Exact/integer, data-movement-only, or demonstrably numerically unchanged paths may instead use justified exact/invariant checks; document why the statistical gates do not apply and retain the alternative evidence. Missing tools or budget alone cannot justify inapplicability; unmet required checks remain unverified.

Evaluate the candidate, a trusted working-precision reference, and an independently validated higher-precision mathematical reference (golden) on identical inputs and weights. Check golden's actual forward/backward computation; widening input dtypes alone does not establish its precision or independence.

Assess error magnitude against golden separately from signed candidate-reference drift. Decide in the task contract whether reference alignment or improved mathematical accuracy governs acceptance: a more accurate candidate can have systematic differences from the reference. Resolve directional alarms using that objective and the existing hard gates.

Use independent input replicates as statistical samples and task-relevant buckets such as channels or heads; correlated tensor elements are not independent samples. Include legal probe distributions that can expose drift hidden by symmetric inputs or global averaging. Combine statistical significance with effect size and rounding floors calibrated to the actual comparison precision. Freeze task-specific thresholds, sampling budgets, and stopping rules before confirmation. Use known faulty and known acceptable implementations to check a new or materially changed gate's detection and false alarms.

For tail estimates, state the model assumptions and distinguish fitted bounds from empirical maxima. If fitting fails or the budget ends before required confidence is established, retain the observations and mark that claim unverified. These gates supplement the task's direct correctness, coverage, and runtime checks; passing them does not prove algebraic equivalence or end-to-end training behavior.

FAIL, unresolved WARN, missing required evidence, or unestablished required confidence blocks release. A WARN exception must identify its cause, gate, operator/input scope, and evidence; satisfy the predefined alignment/accuracy objective and all hard constraints; and show the other gate passes. Revalidate the exception for the candidate instead of inheriting a blanket allowlist. When using Apodex, its default `testcases` run exercises method fixtures, not production acceptance: use `--source operations` or a task-specific adapter bound to the real candidate, and inspect per-case verdicts and coverage rather than trusting the exit code alone.

## Timing

Use matching inputs and runtime settings, synchronize appropriately, exclude compilation and warmup from steady-state latency, and preserve raw samples. Prefer paired baseline/candidate measurements on an uncontended device with alternated order. Record hardware, software, timing scope, execution mode, warmup, sample count, and variation.

Separate forward, backward, forward+backward, eager/graph, and kernel/end-to-end claims. Freeze the confirmation matrix, weights, thresholds, and comparison before measuring formal gains. Treat tiny/noisy changes as inconclusive when evidence does not separate them from variation. Bound extra confirmation attempts in advance; keep all attempts.

An aggregate must not conceal a forbidden per-case regression. For qualification, apply the frozen latency budgets against the release comparison parent and fixed starting baseline, and distinguish a statistically resolved change from the task's minimum useful gain. A speedup is baseline latency divided by candidate latency. A 1.05x speedup is not a 5% latency reduction. Compare endpoints directly rather than multiplying ratios from different runs or case sets.

## Memory, precision, and costs

Define memory phase, allocator metric, live-before-call subtraction, included outputs/gradients, and excluded cache. Repeat measurements separately from timing; do not mix reserved memory, incremental allocated peak, and total process memory.

Keep precision, latency, memory, compilation, and implementation complexity as separate dimensions. Apply task-specific hard constraints before accepting a release benefit. Disclose added scratch space or restricted domains. Unknown costs remain unknown; subprocess wall time is not pure GPU execution time.

## Identity and coverage

Bind evidence to source/configuration, reference, test/evaluator, workload/seed, and environment identities. Source includes build options and non-Python files when relevant. Modified candidates require fresh evidence for the modified snapshot. Record each retry separately and retain its failure.

For qualification, compare expected and observed case identities, not only counts. Reject missing required cases, duplicates, unapproved skips, nonfinite metrics, truncated results, and mismatched identities. Derive summaries from raw data. A deliberately limited diagnostic screen records its actual scope without claiming complete qualification.

Repeatedly observed seeds are regression seeds. Keep a genuinely untouched confirmation set when feasible; otherwise disclose that no unseen holdout was used.

### Protocol corrections

When evidence demonstrates a reference, measurement, or evaluator defect, record the defect, version the corrected protocol, and state which comparisons are affected. Preserve old results and source identities; rerun affected comparisons for the fixed baseline, release comparison parent, and candidates using the corrected method. Reassess affected release eligibility rather than carrying forward an invalid verdict. Repairing evaluation does not authorize lowering user requirements or choosing thresholds to pass an observed candidate.

## Release audit

Before claiming completion, verify each task requirement against actual files and measurements. Confirm release source, runtime import/entry path, complete relevant test inventory, fixed baseline/reference integrity, raw results, numerical-gate applicability and outcomes (or justified alternatives), scoped WARN exceptions, both regression-budget checks, meaningful benefits, and final overall objectives. Missing or indirect evidence means that requirement remains unverified.

### Effective implementation change

For a counted release, compare the candidate with its release comparison parent across the effective implementation: kernels, dispatch, memory/lifetime handling, and relevant build configuration, including non-Python sources. Require a meaningful change exercised through the public entry on supported inputs, and record the changed mechanism and its evidence. A different hash alone is insufficient: comments, formatting, renaming, reports, tests, metadata, and unreachable code cannot supply the required change. Exact repackaging or reverting to an already delivered implementation does not produce another distinct release; a mechanism already incorporated in a delivery cannot be counted again merely by citing its donor trial.

For an optimization target, require a demonstrated meaningful benefit in a contract-designated objective under the task's prospective usefulness criteria, without imposing a universal minimum patch size or gain threshold. Every metric need not improve in every release, provided none exceeds its permitted regression. Splitting a change into unqualified fragments cannot create releases.

### Promotion and completion checks

For a release-count campaign, integrate a small executable checker with promotion and final acceptance. Reuse project formats with the required `trial_001` / `version_001` naming convention (no universal schema required). The checker must exit nonzero for missing, malformed, stale, or inconsistent required evidence, exceeded regression budgets, missing meaningful benefits, or unmet endpoint objectives at the stage where they are required. Derive progress from inspected artifacts rather than a supplied count, and separate pre-activation, post-entry, and completion checks (only completion requires the full target count and all final endpoint objectives). Verify:

- **Lineage and distinct change:** baseline exclusion, unique release identities, separate source ancestry and release comparison lineage, and effective source/build differences against the release comparison parent and previously delivered implementations. Validate documented effective-change and benefit evidence; hashes alone cannot prove semantic usefulness.
- **Contract integrity:** required `trial_001` / `version_001` naming for new records, unchanged fixed original baseline, and frozen objective/budget definitions. Reject undeclared tradeoffs, baseline replacement by a repair, and benefits claimed from an unauthorized objective.
- **Recomputed budgets:** every key metric against both the release comparison parent and fixed starting baseline across the full workload inventory. Recompute from raw measurements, reject out-of-budget cases even if another case or metric improves, do not substitute source-parent diagnostics for budget checks, and keep repair costs and optional accuracy gains separately attributed.
- **Evidence binding and hard gates:** source, reference, protocol, evaluator, environment, case inventory, and raw-result identities for every qualification claim, checking case identities and hard-gate outcomes rather than process exit codes or summary flags alone.
- **Sealing and activation:** sealed source/evidence integrity and a successful actual-entry activation receipt for every counted release; keep pending candidates out of completed progress until the post-entry check passes.
- **Fresh-process public entry:** resolved public-entry identity and required behavior in a fresh process (direct-path testing does not prove the default import works), and at completion that the active default matches the requested final selection.
- **Eligible count and final objectives:** distinct eligible release count against the target (explicitly reporting incomplete, failed, duplicate, and invalidated deliverables, keeping historical activations separate where usable versions are required), and at completion all final objectives and cost limits against the fixed baseline from direct endpoint measurements.

Exercise a new or changed checker with passing and failing fixtures:

- **Structural and activation fixtures:** more trials than releases; missing qualification evidence; unchanged or cosmetic-only candidates; alternate trial/version names for new records; a stale default entry; a changed sealed source; failed/pending entry verification; and repeated activation of one release. Confirm failed activation does not advance progress and recovery retains a verified entry. Mechanism usefulness still needs evidence-based review; do not claim a hash checker proves it.
- **Objective and lineage fixtures:** a precision gain exceeding the latency budget; lower forward-live memory with an over-budget F+B peak; an improvement over the release comparison parent that breaches the fixed-baseline limit; a correctness-only repair offered as a performance version; and enough otherwise qualified versions with a failing final objective (each must fail). Include passing fixtures for a useful change within all agreed budgets, and for a candidate that regresses against a failed source parent while improving its release comparison parent within fixed-baseline budgets.
- **Workflow validation:** continuing an over-budget or numerically failing prototype, composing retained mechanisms, and recording useful diagnostics without a new version remain research decisions, not extra promotion requirements.

A failed check blocks promotion or completion, not further authorized exploration. Retain the specific failure and diagnose or continue within the authorized budget. A final report, directory named after the target, or metadata validator cannot override failed release acceptance.
