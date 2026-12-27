# Controlled model and harness experiments

**Question.** Which changes preserve feasibility and improve the mean score for a
given agent cost? This is a preregistered comparison plan. Results remain
[TO FILL AFTER REAL DEV RUN].

## Experiment grid

Each cell is a distinct run label. Use the following one-line `model_api`
substitution for every label in that column.

| Prefix | `model_api` |
|---|---|
| N | `google-cloud/gemini-4-neon` |
| H | `google-cloud/gemini-helium` |
| O | `google-cloud/claude-opus-5-5` |

In the grid, L = `ENABLE_LEDGER`, V = `ENABLE_VERIFIER`, E =
`ENABLE_EFFORT_ROUTING`, S = `ENABLE_DOMAIN_SKILLS`, P =
`ENABLE_OPTIMIZER_PASS`, and C = `DIRECT_MCP_CHARS`. Write `"true"` for 1,
`"false"` for 0, and quote the numeric C value. Change only `submission.yaml`
in independent copies of the same audited source tree.

| Condition | Neon | Helium | Opus | L | V | E | S | P | C | Paired reference |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Full policy | N-F | H-F | O-F | 1 | 1 | 1 | 1 | 1 | 32000 | Same row across models |
| No improvement pass | N-P | H-P | O-P | 1 | 1 | 1 | 1 | 0 | 32000 | F |
| No ledger | N-L | H-L | O-L | 0 | 1 | 1 | 1 | 0 | 32000 | P |
| No independent review | N-V | H-V | O-V | 1 | 0 | 1 | 1 | 0 | 32000 | P |
| Fixed profile effort | N-E | H-E | O-E | 1 | 1 | 0 | 1 | 1 | 32000 | F |
| No discipline hints | N-S | H-S | O-S | 1 | 1 | 1 | 0 | 1 | 32000 | F |
| Always lazy MCP | N-C | H-C | O-C | 1 | 1 | 1 | 1 | 1 | 0 | F |

The improvement pass needs both an objective in the ledger and an independent
pass. Using P as the control for L and V removes that dependency. Disabling V
also removes its repair loop and releases reserved time to execution. Interpret
that contrast as the net value of the review policy. C can change only a catalog
that would fit direct mode. The 96-tool ceiling stays in force. Report the actual
number of changed dispatch decisions even when it is zero.

Hold `REASONING_EFFORT: "dynamic"`, `ENABLE_FAST_PATH: "true"`,
`ENABLE_STALL_GUARD: "true"`, `MAX_DIRECT_TOOLS: "96"`,
`MAX_FIX_ROUNDS: "2"` and `COST_BUDGET_USD: "0"` fixed. E uses the profile
default with time safeguards. Use profile output and compaction defaults in
every row. Record them to disclose cross-model differences.

## Run order and controls

1. Validate each configuration. Confirm model availability and agree spending
   limits before paid calls. A whole grid is expensive. Prioritize the three F
   runs and then paired P, L and V conditions. Disclose any unrun cells.
2. Use a fixed dataset revision, kit revision, judge, host capacity, timeout,
   task list and parallelism. Use the [kit manifest](https://github.com/google-research/ple/blob/main/eval/dev_set.yaml)
   to verify the same 29 dev IDs. Reject a cross-run comparison when the recorded
   revision changes. For a pilot, preselect a stratified subset once and keep
   its results separate from full-set runs.
3. Rotate model order across conditions to reduce service-load effects. Keep
   all trials, including unsuccessful ones. Repeat paired conditions under
   identical settings when the approved budget allows. Never select a trial
   separately per task.
4. In the kit directory, set `ENTRY` to the audited variant path, `LABEL` to
   the cell and `REPEAT` to the repetition number. Leave credentials in the
   shell environment. Run one cell at a time.

```sh
uv run python -m kit validate "$ENTRY"
uv run python eval/run.py "$ENTRY" --trials 1 --no-export --out "runs/$LABEL-$REPEAT"
```

5. Preserve each `results.json`, the matching variant, the `ple_summary`
   records in the trial transcript and a log of infrastructure retries. Exclude
   developer logs and unreviewed trajectories from the public entry. Use the
   [delivery checklist](github-delivery-checklist.md) for the final export.

## Analysis and selection

Report the normalized all-task mean with unmeasured rows contributing zero,
plus measured coverage and the paired measured-only sensitivity. Separate
mechanical, civil, electrical and structural outcomes by grader. Review failure
evidence before assigning root causes. Record agreement between the internal
review and external grades. Ledger pass counts describe only registered checks.

For each matched task compute score and cost differences. Estimate uncertainty
with a paired bootstrap over task IDs, retaining all model observations for a
sampled ID. Average repetitions per ID first. Report the resampling seed,
confidence level, sample size and excluded data. Do not extrapolate a pilot to
hidden-test performance.

Use reported agent charges if available consistently. Otherwise apply one dated
[public token rate card](https://cloud.google.com/model-garden/pricing) to
`(input − cache) × input_rate + cache × cache_rate + output × output_rate`,
divided by one million. Report missing usage and distinguish agent fees from
judge and setup costs. Never treat an unknown price as zero.

Compare non-dominated complete configurations within a matched cohort. The
Stage 2 reference line on Figure 2 is a decision aid specified for this project.
Check current qualification rules on [Kaggle](https://www.kaggle.com/competitions/physical-engineerings-last-exam)
before selecting a submission. A local dev mean cannot establish qualification.

**Selected configuration, confidence interval and trade-off** — [TO FILL AFTER REAL DEV RUN]
