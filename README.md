# PLE Pareto Engineer

A Python 3.12 agent harness for [Physical-Engineering’s Last Exam](https://ple-bench.com/competition/guide).
The server uses the evaluator's model endpoint and the supplied `taskbridge.py`.
Engineering calculations, source reads and deliverable writes take place inside
the task container. The serve environment needs only the two packages pinned in
[requirements.txt](requirements.txt).

**Submission status** — Source and offline tests. A real dev run, exported
`artifacts/`, Docker checks and Kaggle submission still require the release steps
below. No score or cost for this harness has been measured.

## Why feasibility comes first

For objective-graded items, the [kit scoring rules](https://github.com/google-research/ple/blob/main/docs/rules.md)
use `s = 0.4 p + 0.6 G O'` and `O' = clip((O - O_naive) / (1 - O_naive), 0, 1)`.
Here `p` is the satisfied fraction. One failed hard constraint sets `G` to zero
and caps the item at 0.40. The worker therefore saves a feasible design before
searching for an improvement. Rubric and hybrid tasks also require evidence a
reviewer can extract from the requested files and closing response.

1. **Discover** files, packages and CLI tools in one read-only Python probe. List MCP
   tools through task-local HTTP. Small catalogs get direct function schemas. Large
   catalogs get a directory, ranked `mcp_find` lookup and `mcp_call`.
2. **Recon and plan** read the brief and sources. The ledger keeps units, limits,
   evidence, parameters, decisions, risks, paths and best objective values. Recon
   and plan have caps of 8% and 6% of the task clock.
3. **Execute** with task-side Python or shell, write actual deliverables and check
   the exports. Tiny, explicit text transfers can use a single loop instead.
4. **Verify and repair** from fresh context. The reviewer sees the task,
   requirements, paths and worker handover. A restricted calculator lets it
   recompute from files. A bounded optional improvement gets another review.
5. **Deliver** a quantitative final answer. Milestones continuously refresh a
   fallback for timeout. File checks, worker claims and independent review have
   separate meanings. A passing format audit cannot establish physical adequacy.

The full ledger lives outside the conversation. Long stale tool results are
shortened first, then older complete turns can be summarized. A ledger snapshot
follows the original task. `read_ledger` pages through records beyond that snapshot.
Recent provider signatures stay attached to their tool calls.

## Model presets

Change just the `model_api` line in [submission.yaml](submission.yaml).
These reference scores come from the [PLE private-set leaderboard](https://ple-bench.com/leaderboard)
and [benchmark overview](https://ple-bench.com/) for other harnesses.

| One-line setting | Published reference | Use in the sweep |
|---|---|---|
| `model_api: google-cloud/gemini-4-neon` | agy, 0.507 ± 0.003 | Default, highest published native score among the kit's sponsored choices |
| `model_api: google-cloud/gemini-helium` | agy, 0.462 ± 0.036, about $3.45/task | Lower-cost Pareto candidate |
| `model_api: google-cloud/claude-opus-5-5` | claude-code, 0.483 ± 0.014 | Cross-family check with explicit cache marks |

Use the same declared model throughout a task. Effort routing changes only the
reasoning level. The [kit model contract](https://github.com/google-research/ple/blob/main/docs/models.md)
lists the twelve sponsored IDs. The compatible endpoint streams Chat Completions.
Local GPT-6 names and explicit endpoint redirects use stateless Responses with
encrypted reasoning replay. Only local function tools are exposed.

## Run offline checks

From the repository root with an existing Python 3.12 environment, install the
runtime pins and test-only dependencies if needed. Keep these development
packages out of `requirements.txt`.

```sh
python -m pip install -r requirements.txt pytest pytest-asyncio PyYAML matplotlib
python -m pytest -q
python -m compileall -q serve.py harness scripts tests
python scripts/analyze_run.py --demo-dry-run
```

On the prepared Windows machine use `..\.venv\Scripts\python.exe` for `python`.
The tests bind loopback sockets, generate disposable fixtures under `.work/`,
and use the sibling kit's pure validators when present. The mock Harbor uses
a small set of commands and real Python subprocesses. Use it only with trusted
fixtures. It cannot certify Docker isolation, live endpoints or benchmark quality.

For evaluation the kit runs `serve.py` on `0.0.0.0:$PORT`. The server reads
`MODEL_NAME`, `MODEL_BASE_URL` and `MODEL_API_KEY` at runtime, with the OpenAI URL
and key variables as fallbacks. Never put credentials or evaluator-owned variables
in the entry. There is no free-standing model discovery or external tool service.

## Controls and measurements

Values under `env` must be quoted strings. Absent numeric overrides use the
profile in [config.py](harness/config.py).

| Control | Default | Effect |
|---|---|---|
| `REASONING_EFFORT` | `dynamic` | Route by phase, complexity and retries, or request a fixed supported level |
| `MAX_OUTPUT_TOKENS` | profile | Upper bound per generation |
| `COMPACT_AT_TOKENS` | profile | Trigger compaction before the effective context limit |
| `MAX_FIX_ROUNDS` | `2` | Repair attempts following the initial review |
| `DIRECT_MCP_CHARS` / `MAX_DIRECT_TOOLS` | `32000` / `96` | Require both bounds, counting built-in tools toward the total |
| `COST_BUDGET_USD` | `0` | Zero disables the soft budget. Positive targets lower effort and limit discretionary search |
| `ENABLE_FAST_PATH` / `ENABLE_LEDGER` | `true` | Tiny transfers / persistent structured state |
| `ENABLE_VERIFIER` / `ENABLE_OPTIMIZER_PASS` | `true` | Independent review / one post-pass improvement if feasible and affordable |
| `ENABLE_DOMAIN_SKILLS` / `ENABLE_STALL_GUARD` | `true` | Discipline checklist / repeated-call warnings |
| `ENABLE_EFFORT_ROUTING` | `true` | Use profile default instead of dynamic levels when disabled |
| `TRACE_PATH` | unset | Optional local `.jsonl` or `.ple_trace*` metadata file in a writable directory |

The shared request limit is six. Every attempt reports usage, with zero counts
and a missing-usage counter when the endpoint omits it. The `ple_summary` log
includes timing, effort counts, estimated cost, recorded checks, retries,
compactions, interventions and review rounds. Inspect missing usage before
interpreting costs. The soft budget cannot cap charges.

[Approximate public rates](https://cloud.google.com/model-garden/pricing) in USD per
million uncached input / output tokens include Neon $3 / $15, Helium $1.50 / $7.50
and Carbon $4 / $20. Estimates charge cache reads separately and exclude cache-write
premiums, promotions, tiering and grader charges. Unknown pricing stays unavailable.
The [Claude list rate](https://platform.claude.com/docs/en/about-claude/pricing)
for Opus 5.5 is $4 / $20 with $0.20 per million cache-hit tokens.
For the four open-model profiles we use illustrative host rates from
[Groq for GPT OSS](https://console.groq.com/docs/models) with no assumed cache discount,
[Z.AI for GLM](https://docs.z.ai/guides/overview/pricing),
[CoreWeave via OpenRouter for Gemma](https://openrouter.ai/google/gemma-4-26b-a4b-it)
and [OpenRouter for Llama](https://openrouter.ai/meta-llama/llama-4-maverick).
These are proxies for local experiments. Confirm rates against the actual gateway.

## Release materials

- [Environment prerequisites](docs/env-setup-checklist.md)
- [Controlled experiments](docs/pareto-ablation-plan.md)
- [Stage 1 writeup draft](docs/writeup-draft.md)
- [Docker, artifacts and submission checklist](docs/github-delivery-checklist.md)

[Apache License 2.0](LICENSE) covers the code. The writeup carries its own
CC BY 4.0 notice. The supplied Google bridge retains its original attribution.
