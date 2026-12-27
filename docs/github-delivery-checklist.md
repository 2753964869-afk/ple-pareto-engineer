# From audited source to a public Kaggle submission

Use **2027-01-05 23:59 UTC** as the project cutoff. Check the current
[Kaggle timeline and rules](https://www.kaggle.com/competitions/physical-engineerings-last-exam/rules)
before committing time or money. Allow time for image builds, failed trials,
judge replays, review and publication. The commands below are for a later
authorized release. They are separate from offline development.

## 1. Prepare Linux and an audited working copy

- [ ] Complete [external prerequisites](env-setup-checklist.md). In an authorized
  Windows PowerShell session check `wsl --status` and `wsl --list --verbose`.
  If necessary install Ubuntu with `wsl --install -d Ubuntu`, restart when
  approved, and verify version 2. Enable Docker Desktop's WSL 2 engine, Linux
  containers and integration with that distribution.
- [ ] Follow the [kit evaluation guide](https://github.com/google-research/ple/blob/main/eval/README.md).
  Allocate at least 6 CPUs and 16.25 GB memory for one full-size slot. Allow
  space for base images, large world images, datasets, workspaces and retained runs.
  Use a local Docker daemon and Linux filesystems under `$HOME`. Verify `git`,
  [uv](https://docs.astral.sh/uv/), Docker and Harbor from the same WSL shell.
- [ ] After source review, place the audited entry in its own Linux Git repository
  at `~/ple/harness-repo` and the official kit at `~/ple/ple-kit`. Record both
  revisions. Start with a clean source commit and confirm line endings and
  symlink checkout settings. Use the kit's compatible Harbor version.

```sh
cd ~/ple/ple-kit
export ENTRY="$HOME/ple/harness-repo"
git rev-parse HEAD
git -C "$ENTRY" rev-parse HEAD
git -C "$ENTRY" status --short
git -C "$ENTRY" config --get core.symlinks
docker version
docker info
uv --version
uv tool install harbor==0.20.0 --with websockets
harbor --version
uv run python -m kit validate "$ENTRY"
uv run python -m kit models
```

If `core.symlinks` is unset, Linux Git normally uses the filesystem default.
A value of `false` needs correction and a proper Linux checkout. Stop if the
source differs from the audited tree.

## 2. Authorize the dataset and model

- [ ] Review and accept the [gated dataset terms](https://huggingface.co/datasets/google/physical-engineerings-last-exam).
  Inject `HF_TOKEN` from an approved secret manager into the evaluation shell.
  Avoid shell tracing and echoed values.
- [ ] For the [Vertex proxy](https://github.com/google-research/ple/blob/main/docs/models.md),
  authenticate with `gcloud auth application-default login`. Set
  `VERTEXAI_PROJECT`, `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` in the operator's
  environment. Run `kit/model_proxy/start.sh` in a separate terminal with the
  same project and proxy credential. The usual local URL is `http://localhost:4000`.
  Keep the proxy restricted to trusted clients. Confirm container reachability.
- [ ] Use the same judge across experiments. A separate judge endpoint needs both
  `JUDGE_BASE_URL` and `JUDGE_API_KEY`. Verify the proxy has the judge route
  when using the default. Approve both model and judge spend before continuing.

```sh
cd ~/ple/ple-kit
export JUDGE_MODEL=claude-opus-5-5
uv run python -m kit check "$ENTRY" --cancel-test
```

Review build, server listen, egress, model connectivity, smoke, MCP and cancel
stages. A missing dev export at this point is expected. Resolve any failures of
the runtime checks before running the dev set. A source-only check cannot
establish final submission readiness.

## 3. Run controlled comparisons

- [ ] Make three clean, independent copies of the same audited commit. In each,
  set only the declared model line as shown in the [preset table](../README.md).
  Use `N-F` for Neon, `H-F` for Helium and `O-F` for Opus. Confirm each
  `submission.yaml` with `kit validate`. Use a fresh output directory each time.
- [ ] Record judge, dataset revision, concurrency, kit revision, entry digest and
  any retries. Follow the [ablation matrix](pareto-ablation-plan.md) for paired
  conditions. The kit's `--no-export` protects the entry's selected outputs.

```sh
cd ~/ple/ple-kit
for label in N-F H-F O-F
do
  variant="$HOME/ple/$label"
  uv run python -m kit validate "$variant" || break
  uv run python eval/run.py "$variant" --trials 1 --no-export --out "runs/$label" || break
done
```

If grading failed, investigate `GRADER_FAILED.txt` and use
`uv run python eval/run.py --regrade runs/N-F` for the affected run. Resolve
infrastructure failures separately from model errors. Confirm the expected
task IDs, `complete`, `unmeasured`, usage coverage and preserved exports.

- [ ] Render the writeup materials outside the source tree. The analysis uses
  the manifest for discipline and grading labels. Each input gets a breakdown.
  The first has the base filename. Use the same rate card for all comparisons.

```sh
uv run --no-project --with matplotlib --with PyYAML python "$ENTRY/scripts/analyze_run.py" \
  runs/N-F/results.json runs/H-F/results.json runs/O-F/results.json \
  --labels N-F H-F O-F --models gemini-4-neon gemini-helium claude-opus-5-5 \
  --manifest eval/dev_set.yaml --out runs/writeup
```

Review `architecture`, `pareto_score_vs_cost` and `dev_failure_breakdown` in
both PNG and SVG, plus `comparison_table.md`. Keep the completed Kaggle writeup
and figures outside the frozen entry. Changing tracked documentation after the
run can change the recorded harness digest.

## 4. Freeze and verify the selected export

- [ ] Freeze the chosen source and settings in `$ENTRY`. Run the complete
  [29-task dev set](https://github.com/google-research/ple/blob/main/eval/dev_set.yaml).
  If an existing full run was produced from exactly that tree, the kit also
  supports `uv run python -m kit artifacts "$ENTRY" --from runs/N-F` with the
  corresponding selected run. Never combine best per-task trials by hand.

```sh
uv run python eval/run.py "$ENTRY" --trials 1 --out runs/selected
uv run python -m kit artifacts "$ENTRY"
uv run python eval/run.py --artifacts "$ENTRY" --trials 1 --out runs/replay
```

- [ ] Review [artifact rules](https://github.com/google-research/ple/blob/main/docs/artifacts.md).
  Verify all task exports and compare replay with the original grader results.
  Inspect every skipped file, fallback, case collision and truncation. Review
  license rights and sensitive material. Never edit the generated manifest,
  outputs, deletions or final messages by hand.
- [ ] Verify at most 512 MiB and 10,000 files in `artifacts/`, at most 256 MiB
  and 2,000 deliverable files per task, and at most 95 MiB per deliverable.
  Check for symlinks, submodules, LFS pointers and secrets. Preserve the kit's
  generated attributes. Check the 1 GiB limit including Git history.
- [ ] If anything fails, fix the source or environment and regenerate. Inspect
  all files to be staged, including hidden files and generated exports.

## 5. Release only after sign-off

- [ ] With explicit approval for publication, stage the reviewed source and
  genuine export together. Inspect the complete staged list. Confirm the final
  `kit check` ends with `ready to submit`. Keep the full SHA.

```sh
git -C "$ENTRY" status --short --untracked-files=all
git -C "$ENTRY" add -A
git -C "$ENTRY" diff --cached --stat
git -C "$ENTRY" diff --cached --name-status
git -C "$ENTRY" commit -m "Release audited PLE harness and dev artifacts"
git -C "$ENTRY" status --porcelain
uv run python -m kit check "$ENTRY" --cancel-test
git -C "$ENTRY" rev-parse HEAD
```

- [ ] Confirm the approved GitHub destination is public, `origin` points to it,
  and the destination branch is correct. Push the exact checked commit without
  force. Verify anonymous access to the commit, root `submission.yaml` and
  generated `artifacts/manifest.json`.

```sh
git -C "$ENTRY" push origin HEAD:main
git -C "$ENTRY" ls-remote origin refs/heads/main
```

- [ ] Prepare the five-section [Kaggle writeup](writeup-draft.md) with observed
  results, figure captions, references, full SHA and CC BY 4.0 notice. Check the
  2,000-word limit and remove draft markers. Recheck eligibility and the official
  closing time. Submit the public repository, exact commit and writeup using
  Kaggle's required fields before **2027-01-05 23:59 UTC**. Save the receipt and
  verify submission status. Publishing a Git commit alone does not submit an entry.
