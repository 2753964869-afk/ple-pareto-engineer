# Feasibility first for long-horizon physical engineering

**Stage 1 draft** · PLE Pareto Engineer · Author and repository commit [TO FILL AFTER REAL DEV RUN]

## 1. Insight & Failure Analysis [25]

An attractive objective can hide a design that fails one binding check. For
constraint-and-objective items the [benchmark scoring rule](https://github.com/google-research/ple/blob/main/docs/rules.md)
is `s = 0.4 p + 0.6 G O'`. A hard violation sets `G = 0`. No amount of
objective improvement can recover that term until feasibility is restored.
Other failure modes include an unreadable export, a wrong directory and an
unsupported conclusion in the final message. These are hypotheses to test.

The [public dev manifest](https://github.com/google-research/ple/blob/main/eval/dev_set.yaml)
contains 29 tasks across mechanical (7), civil (9), electrical (9) and structural
(4) engineering. There are 12 checks, 14 rubric and 3 checks-judge tasks.
We separate unmeasured trials from measured zero scores and partial credit.
Unmeasured trials contribute zero to the overall mean.

**Figure 3. Outcomes by discipline and grader** — [TO FILL AFTER REAL DEV RUN]

For each reviewed failure, record the first wrong decision or missing artifact,
the observed grader evidence, the plausible cause, and a controlled rerun that
could distinguish it from competing explanations. Report how many failures were
reviewed and how many remain ambiguous.

| Evidence from a real trial | Root-cause hypothesis | Paired intervention | Outcome |
|---|---|---|---|
| [TO FILL AFTER REAL DEV RUN] | [TO FILL AFTER REAL DEV RUN] | [TO FILL AFTER REAL DEV RUN] | [TO FILL AFTER REAL DEV RUN] |

## 2. Engineering Reasoning [25]

Recon records each hard limit with a source, expression and unit. A parameter
without a source is tracked as an assumption. The worker computes in task-side
Python and checks dimensions before comparing values. Domain prompts call out
load combinations, electrical line versus phase quantities, thermal balances,
geometry transforms and lifecycle cash flows when relevant.

The first target is an auditable feasible export. The worker keeps a restorable
incumbent and measures the objective with the task's own direction. Under the
[objective normalization](https://github.com/google-research/ple/blob/main/docs/rules.md),
`O' = clip((O - O_naive) / (1 - O_naive), 0, 1)`. Improving beyond the
baseline matters only while hard constraints remain satisfied.

A fresh reviewer receives the original task, constraints, file paths and handover.
It checks saved values, recalculates governing quantities, and identifies hard,
major and minor findings. A subsequent review checks repairs. This is a second
context with the same model, so correlated errors remain possible. File syntax
and ledger status alone cannot prove compliance.

**Worked example** — [TO FILL AFTER REAL DEV RUN]. Include the source clause,
parameter units, independent numerical check, exported precision, safety margin,
before/after objective and exact deliverable reference. Explain any discrepancy
between the internal reviewer and the external grader.

## 3. Efficiency & Scaling [20]

The inventory uses one container command. Large MCP catalogs expose a compact
directory and ranked schema lookup. The policy reserves time for review and
delivery, spends less effort on routine reads, and escalates difficult planning
and verification. A persistent ledger survives context compression. A repeated
tool failure triggers a targeted prompt to change methods.

**Figure 2. Mean dev score versus estimated agent USD per task** — [TO FILL AFTER REAL DEV RUN]

Report per-task medians and tails for elapsed time and input, cached and output
tokens. State the rate card, missing usage, retries, compactions and billed-cost
differences. Pair each change with its reference run. Describe the effect of
disabling effort routing and forcing lazy catalog access. Include regressions
and cases where the feature never activated.

**Measured efficiency and limitations** — [TO FILL AFTER REAL DEV RUN]

## 4. Cross-Model Generalizability [15]

The same tool interface and phase policy run on Gemini 4 Neon, Gemini Helium and
Claude Opus 5.5. The adapter clamps reasoning levels, preserves Gemini signatures
and replays signed Claude thinking with explicit cache breakpoints. Model
selection is fixed per run. Compare identical tasks and dataset revisions under
one judge and concurrency setting.

**Cross-model comparison table** — [TO FILL AFTER REAL DEV RUN]

Report measured counts and normalized means, relative cost, per-task paired
differences and uncertainty. Discuss where direction or magnitude changes across
model families. A published reference harness cannot serve as this system's
baseline.

## 5. Clarity & Visuals [15]

**Figure 1. Harness architecture** — [TO FILL AFTER REAL DEV RUN]

The top path shows discovery, planning, execution and independent audit. The
return path shows targeted repair or one optional improvement. The persistent
ledger preserves project facts while the model context changes.

Reproduction should name the public commit, model setting, dataset and kit
revisions, judge, run commands and ablation identifiers. Link the exported
manifest, table and three legible figures. Give one limitation per figure and
remove all drafting instructions before publication.

**Reproduction links and conclusion** — [TO FILL AFTER REAL DEV RUN]

This writeup is licensed under [Creative Commons Attribution 4.0 International
(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The harness code
uses Apache 2.0. Third-party material retains its own terms.
