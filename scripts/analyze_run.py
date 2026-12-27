"""Render PLE results from eval/run.py. The renderer has no sample benchmark scores."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from harness.config import get_profile

DOMAINS = ("Mechanical", "Civil", "Electrical", "Structural")
GRADERS = ("checks", "rubric", "checks-judge")
FLOOR = 0.138
INK = "#132e45"
MUTED = "#526b7e"
TEAL = "#006f68"
BLUE = "#2459a5"
AMBER = "#ab4e1c"
PALE = "#ecf3f7"
COLORS = [TEAL, BLUE, AMBER, "#74489c", "#9e3d64", "#287eaa", "#737321"]


def number(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a finite nonnegative number")
    return float(value)


def manifest(path: Path | None) -> dict[str, dict]:
    if path is None:
        path = ROOT.parent / "ple-kit" / "eval" / "dev_set.yaml"
        if not path.exists():
            return {}
    import yaml
    return {row["id"]: row for row in yaml.safe_load(path.read_bytes())["tasks"]}


@dataclass(frozen=True)
class Result:
    task: str
    domain: str
    grader: str
    measured: bool
    score: float
    cost: float | None
    cost_basis: str

    @property
    def outcome(self) -> str:
        if not self.measured:
            return "unmeasured"
        return "zero" if self.score == 0 else "full" if self.score == 1 else "partial"


@dataclass
class Run:
    label: str
    model: str
    results: list[Result]
    judge: str
    revision: str
    score: float

    @property
    def measured(self) -> int:
        return sum(r.measured for r in self.results)

    @property
    def cost(self) -> float | None:
        if any(r.cost is None for r in self.results) or self.basis == "mixed":
            return None
        return sum(r.cost for r in self.results) / len(self.results)

    @property
    def basis(self) -> str:
        kinds = {r.cost_basis for r in self.results}
        return next(iter(kinds)) if len(kinds) == 1 else "mixed"

    @property
    def cohort(self) -> tuple:
        return (frozenset(r.task for r in self.results), self.judge, self.revision, self.basis)


def task_cost(row: dict, model: str) -> tuple[float | None, str]:
    for key, basis in (("cost_usd", "reported"), ("estimated_cost_usd", "estimated")):
        if row.get(key) is not None:
            return number(row[key]), basis
    tokens = row.get("tokens") or {}
    if not tokens or not any(key in tokens for key in ("input", "output")):
        return None, "unknown"
    values = [number(tokens.get(k, 0)) for k in ("input", "cache", "output")]
    if not all(value.is_integer() for value in values) or values[1] > values[0]:
        raise ValueError("invalid token counts")
    estimate = get_profile(model).estimate(*(int(value) for value in values))
    return estimate, "estimated" if estimate is not None else "unknown"


def load_run(path: Path, metadata: dict, label: str = "", model: str = "") -> Run:
    raw = json.loads(path.read_bytes())
    model = model or raw.get("model") or "unspecified"
    tasks = raw.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path}: expected nonempty eval/run.py tasks array")
    results, seen = [], set()
    for row in tasks:
        task = row["id"]
        if not isinstance(task, str) or not task or task in seen:
            raise ValueError(f"{path}: invalid or duplicate task ID")
        seen.add(task)
        info = metadata.get(task, {})
        domain = str(row.get("domain") or info.get("domain") or "Unknown").split(" ")[0].title()
        grading = row.get("grading") or info.get("grading") or "unknown"
        measured = row.get("measured", row.get("score") is not None)
        if type(measured) is not bool:
            raise ValueError("measured must be boolean")
        score = number(row["score"]) if measured else 0.0
        if score > 1:
            raise ValueError("score must be normalized to [0, 1]")
        cost, basis = task_cost(row, model)
        results.append(Result(task, domain if domain in DOMAINS else "Unknown",
                              grading if grading in GRADERS else "unknown",
                              measured, score, cost, basis))
    absent = {r.task for r in results if not r.measured}
    if ("complete" in raw and raw["complete"] is not (not absent)
            or "unmeasured" in raw and set(raw["unmeasured"]) != absent):
        raise ValueError(f"{path}: coverage metadata inconsistent with task rows")
    mean = sum(r.score for r in results) / len(results)
    if "score" in raw:
        saved = number(raw["score"])
        if abs(saved - mean) > 1.1e-6:
            raise ValueError(f"{path}: score inconsistent with per-task denominator")
        mean = saved
    return Run(label or path.parent.name or path.stem, model, results,
               str(raw.get("judge_model") or "unspecified"),
               str(raw.get("tasks_revision") or raw.get("tasks_dir") or "unspecified"), mean)


def frontier(runs: list[Run]) -> list[Run]:
    """Non-dominated complete runs within one evaluation cohort."""
    eligible = [r for r in runs if r.cost is not None and r.measured == len(r.results)]
    if len({r.cohort for r in eligible}) > 1:
        raise ValueError("frontier needs matching tasks, judge, source and cost basis")
    best = -1.0
    result = []
    for run in sorted(eligible, key=lambda r: (r.cost, -r.score)):
        if run.score > best:
            result.append(run)
            best = run.score
    return result


def table(runs: list[Run]) -> str:
    def cell(s: str) -> str:
        return " ".join(s.replace("|", r"\|").split())

    lines = ["# Dev comparison", "",
             "| Run | Model | Judge | Measured / total | Mean score | USD / task | Cost basis | "
             "Zero | Partial | Full | Unmeasured |",
             "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in runs:
        counts = Counter(item.outcome for item in r.results)
        usd = f"{r.cost:.5f}" if r.cost is not None else "—"
        lines.append(f"| {cell(r.label)} | {cell(r.model)} | {cell(r.judge)} | "
                     f"{r.measured} / {len(r.results)} | {r.score:.6f} | {usd} | {r.basis} | "
                     f"{counts['zero']} | {counts['partial']} | {counts['full']} | "
                     f"{counts['unmeasured']} |")
    if not runs:
        lines.extend(["", "Rendering check only. No benchmark data supplied."])
    lines.extend(["", "Unmeasured tasks count as zero in the run mean. Partial means strictly "
                  "between zero and one. Unknown costs are excluded from the cost plot.",
                  "", "Estimates use cache-aware model list rates. They omit cache writes, "
                  "tiering, judge fees and discounts. Match task sets, dataset revisions, "
                  "cost basis and judges before comparing runs."])
    if runs:
        lines.extend(["", "## Recorded task sources", ""])
        for run in runs:
            revision = run.revision if len(run.revision) <= 64 and run.revision.isalnum() else "local"
            lines.append(f"- {cell(run.label)} — {revision}")
    return "\n".join(lines) + "\n"


def heading(fig, n: str, title: str, desc: str) -> None:
    fig.text(0.06, 0.92, "PLE   /   " + n, weight="bold", color=TEAL, size=11)
    fig.text(0.06, 0.84, title, weight="bold", color=INK, size=22)
    fig.text(0.06, 0.79, desc, color=MUTED, size=11)


def architecture(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig = plt.figure(figsize=(13, 7.5))
    heading(fig, "01    HARNESS", "Feasibility before optimization",
            "One declared model. Separate working history and independent review.")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, title, body, accent=INK, bg=PALE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor=bg, edgecolor="none"))
        ax.text(x + 0.016, y + h - 0.045, title, color=accent, weight="bold", fontsize=12,
                va="center")
        ax.text(x + 0.016, y + h - 0.078, body, color=MUTED, va="top", fontsize=10.3,
                linespacing=1.5)

    def arrow(start, end, color=INK):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                     color=color, linewidth=1.45))

    cols = (0.065, 0.292, 0.519, 0.746)
    w = 0.188
    box(cols[0], 0.54, w, 0.17, "Discover", "One file inventory\nDirect or indexed MCP")
    box(cols[1], 0.54, w, 0.17, "Recon + plan", "Identify hard limits\nChoose governing tests")
    box(cols[2], 0.54, w, 0.17, "Execute", "Compute in task Python\nWrite and audit files")
    box(cols[3], 0.54, w, 0.17, "Verify", "Fresh read-only review\nRecompute from exports",
        TEAL, "#e0f3ee")
    for x in cols[:3]:
        arrow((x + w + 0.006, 0.625), (x + 0.22, 0.625))
    box(cols[0], 0.266, w, 0.155, "Tiny transfers", "Short, literal text only\nOne low-effort loop")
    box(cols[1], 0.266, w, 0.155, "Deliver", "Exact requested reply\nPartial report on cancel",
        TEAL, "#e0f3ee")
    box(cols[2], 0.266, w, 0.155, "Repair or improve", "Hard gaps first\nOne optional search", AMBER, "#fcf0e5")
    arrow((cols[0] + w / 2, 0.534), (cols[0] + w / 2, 0.427))
    arrow((cols[0] + w + 0.006, 0.34), (cols[1] - 0.006, 0.34))
    ax.plot([0.84, 0.84], [0.534, 0.343], color=AMBER, lw=1.5)
    arrow((0.841, 0.343), (0.715, 0.343), AMBER)
    ax.text(0.854, 0.39, "Revisit", color=AMBER, size=10, weight="bold")
    arrow((0.67, 0.427), (0.67, 0.533), AMBER)
    ax.plot([0.773, 0.773, 0.385], [0.534, 0.482, 0.482], color=TEAL, lw=1.5)
    arrow((0.385, 0.484), (0.385, 0.427), TEAL)
    ax.text(0.4, 0.493, "Pass or stop at budget", size=10, color=TEAL, weight="bold")
    ax.add_patch(FancyBboxPatch((0.065, 0.075), 0.869, 0.112, facecolor=INK, edgecolor="none",
                                boxstyle="round,pad=0.006,rounding_size=0.012"))
    ax.text(0.085, 0.14, "Persistent ledger", color="white", fontsize=12, weight="bold")
    ax.text(0.085, 0.102, "Source · units · hard checks · incumbent · paths", color="white", size=10)
    ax.text(0.55, 0.14, "Shared controls", color="white", fontsize=12, weight="bold")
    ax.text(0.55, 0.102, "Deadline · usage · effort · compaction · stalls", color="white", size=10)
    return fig


def pareto(plt, runs):
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13, max(7.5, 2.5 + len(runs) * 0.4)))
    heading(fig, "02    PERFORMANCE AND COST", "Mean dev score against cost per task",
            "Higher and farther left is better. Lines connect non-dominated, complete runs within each cohort.")
    ax = fig.add_axes([0.10, 0.17, 0.61, 0.54])
    ax.grid(axis="y", color="#dce5ea", lw=0.85)
    ax.set_axisbelow(True)
    for name in ("top", "right", "left"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color("#c7d5df")
    ax.tick_params(colors=MUTED, length=0, pad=8)
    ax.set_xlabel("Mean agent cost (USD / task)", color=INK, labelpad=10)
    ax.set_ylabel("Mean normalized score", color=INK, labelpad=10)
    ax.axhline(FLOOR, color=AMBER, linestyle="--", linewidth=1.3)
    ax.text(0.98, FLOOR + 0.013, f"Stage 2 qualification floor   {FLOOR:.3f}",
            transform=ax.get_yaxis_transform(), ha="right", color=AMBER, fontsize=10)
    groups: dict[tuple, list[Run]] = defaultdict(list)
    models: dict[str, int] = {}
    markers = ["o", "s", "D", "^", "P", "X", "v", "h", "*"]
    points = [run for run in runs if run.cost is not None]
    for idx, run in enumerate(points):
        groups[run.cohort].append(run)
        i = models.setdefault(run.model, len(models))
        color = COLORS[i % len(COLORS)]
        ax.scatter([run.cost], [run.score], marker=markers[i % len(markers)],
                   facecolors=color if run.measured == len(run.results) else "none",
                   edgecolors=color, s=86, linewidths=1.4, zorder=4)
        ax.annotate(str(idx + 1), (run.cost, run.score), xytext=(7, 6), textcoords="offset points",
                    weight="bold", color=color, size=9)
    for group in groups.values():
        curve = frontier(group)
        ax.plot([r.cost for r in curve], [r.score for r in curve], color=MUTED, lw=1.4, zorder=2)
    ax.set_ylim(0, min(1.08, max([0.6] + [r.score * 1.17 for r in points])))
    ax.set_xlim(0, max([0.01] + [r.cost * 1.15 for r in points]) if points else 1)
    if not points:
        ax.text(0.5, 0.59, "No priced runs" if runs else "Rendering check only",
                ha="center", color=MUTED, transform=ax.transAxes, fontsize=14, weight="bold")
    if points:
        fig.text(0.745, 0.687, "RUN   /   MODEL", weight="bold", color=INK, size=10)
    for idx, run in enumerate(points):
        model_index = models[run.model]
        color = COLORS[model_index % len(COLORS)]
        row = 0.64 - idx * min(0.048, 0.53 / len(points))
        marker = markers[model_index % len(markers)]
        fig.add_artist(Line2D([0.748], [row + 0.005], color=color, marker=marker, markersize=6,
                              linestyle="none", transform=fig.transFigure))
        fig.text(0.76, row, f"{idx + 1:02}", size=9, weight="bold", color=color)
        label = run.label if len(run.label) <= 12 else run.label[:11] + "…"
        fig.text(0.785, row, label + " / " + run.model.split("/")[-1][:22], size=9, color=INK)
    fig.text(0.06, 0.044, "Hollow markers denote incomplete runs. Token estimates exclude judge fees. "
             f"Missing cost data for {len(runs) - len(points)} runs.", size=10, color=MUTED)
    return fig


def breakdown(plt, run: Run | None):
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(13, 7.5))
    title = "Dev outcome breakdown"
    if run:
        title += f"    /    {run.label[:34]}"
    heading(fig, "03    FAILURE ANALYSIS", title,
            "Counts by discipline and grader. Each bar spans the tasks in that cell.")
    bins: dict[tuple[str, str], Counter] = defaultdict(Counter)
    if run:
        for result in run.results:
            bins[result.domain, result.grader][result.outcome] += 1
    domains, graders = list(DOMAINS), list(GRADERS)
    if any(k[0] == "Unknown" for k in bins):
        domains.append("Unknown")
    if any(k[1] == "unknown" for k in bins):
        graders.append("unknown")
    cols = [("zero", "#b24b38"), ("partial", "#dc963b"), ("full", TEAL),
            ("unmeasured", "#899eaf")]
    ax = fig.add_axes([0.06, 0.175, 0.88, 0.55], xlim=(-0.8, len(graders)),
                      ylim=(-len(domains), 0.52))
    ax.axis("off")
    for j, grader in enumerate(graders):
        ax.text(j + 0.02, 0.19, grader, color=INK, fontsize=12, weight="bold")
    for i, domain in enumerate(domains):
        ax.text(-0.8, -i - 0.45, domain, va="center", color=INK, size=12, weight="bold")
        ax.axhline(-i, lw=1, color="#dce5ea")
        for j, grader in enumerate(graders):
            counts = bins[domain, grader]
            total = counts.total()
            start = j + 0.02
            if total:
                for name, color in cols:
                    width = 0.88 * counts[name] / total
                    if width:
                        ax.add_patch(Rectangle((start, -i - 0.42), width, 0.18, color=color))
                        start += width
                desc = "  ·  ".join(f"{counts[k]} {k}" for k, _ in cols if counts[k])
                if len(desc) > 30:
                    desc = " / ".join(str(counts[k]) for k, _ in cols) + "   (legend order)"
                ax.text(j + 0.02, -i - 0.74, desc, fontsize=9.3, color=INK)
            else:
                ax.text(start, -i - 0.45, "—", color=MUTED, fontsize=13, va="center")
    for idx, (key, color) in enumerate(cols):
        x = 0.063 + idx * 0.17
        fig.add_artist(Rectangle((x, 0.111), 0.017, 0.02, color=color))
        fig.text(x + 0.026, 0.111, key.title(), color=INK, size=10)
    desc = (f"{run.measured} of {len(run.results)} tasks measured. Partial means 0 < score < 1. "
            "A dash means no tasks in that group." if run else "Rendering check only. No dev scores supplied.")
    fig.text(0.06, 0.046, desc, color=MUTED, size=10)
    return fig


def render(runs: list[Run], out: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "ple-figures", "axes.unicode_minus": False})
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        try:
            fig.savefig(out / f"{name}.png", dpi=160, facecolor="white")
            fig.savefig(out / f"{name}.svg", facecolor="white", metadata={"Date": None})
        finally:
            plt.close(fig)

    save(architecture(plt), "architecture")
    save(pareto(plt, runs), "pareto_score_vs_cost")
    for index, run in enumerate(runs or [None], 1):
        suffix = "" if index == 1 else f"_{index:02d}"
        save(breakdown(plt, run), "dev_failure_breakdown" + suffix)
    (out / "comparison_table.md").write_text(table(runs), encoding="utf-8", newline="\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="*", type=Path, help="One results.json per run")
    parser.add_argument("--labels", "--label", nargs="+", action="extend", default=[])
    parser.add_argument("--models", "--model", nargs="+", action="extend", default=[])
    parser.add_argument("--manifest", type=Path, help="eval/dev_set.yaml for domain and grading")
    parser.add_argument("--out", "--out-dir", type=Path)
    parser.add_argument("--demo-dry-run", action="store_true", help="Render empty figures, no scores")
    args = parser.parse_args(argv)
    if args.demo_dry_run:
        if args.results or args.models or args.labels:
            parser.error("dry runs take no benchmark inputs")
        if args.out:
            path = args.out.resolve()
            if any(path.is_relative_to(ROOT / name) for name in ("docs", "artifacts")):
                parser.error("choose a scratch directory for rendering checks")
            if path.exists() and any(path.iterdir()):
                parser.error("dry-run output directory must be empty")
            render([], path)
            print(f"Rendered empty templates in {path}")
        else:
            base = ROOT / ".work"
            base.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=base) as folder:
                render([], Path(folder))
                print("Rendered and removed empty templates. No benchmark data used.")
        return
    if not args.results:
        parser.error("provide results.json files or --demo-dry-run")
    for group in (args.labels, args.models):
        if group and len(group) != len(args.results):
            parser.error("provide one label and model per input, or omit the option")
    try:
        metadata = manifest(args.manifest)
        runs = [load_run(path, metadata, args.labels[i] if args.labels else "",
                         args.models[i] if args.models else "") for i, path in enumerate(args.results)]
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    out = args.out or ROOT / "runs" / "analysis"
    render(runs, out)
    print(f"Analyzed {len(runs)} runs in {out}")


if __name__ == "__main__":
    main()
