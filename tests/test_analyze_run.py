"""Offline renderer checks. No dev predictions or sample scores in documentation."""

import json
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from scripts.analyze_run import Result, Run, frontier, load_run, main, manifest, task_cost
from tests.conftest import ROOT


def test_demo_dry_run(tmp_path):
    before = set((ROOT / "docs").iterdir())
    out = tmp_path / "render"
    result = subprocess.run([sys.executable, "-B", "scripts/analyze_run.py", "--demo-dry-run",
                             "--out", str(out)], cwd=ROOT, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr.decode()
    for name in ("architecture", "pareto_score_vs_cost", "dev_failure_breakdown"):
        png = (out / f"{name}.png").read_bytes()
        assert png.startswith(b"\x89PNG") and len(png) > 10_000
        svg = out / f"{name}.svg"
        assert svg.stat().st_size > 1500
        assert ET.parse(svg).getroot().tag.endswith("svg")
    assert "No benchmark data supplied" in (out / "comparison_table.md").read_text("utf-8")
    assert set((ROOT / "docs").iterdir()) == before
    with pytest.raises(SystemExit):
        main(["--demo-dry-run", "--out", str(ROOT / "docs")])
    with pytest.raises(SystemExit):
        main(["--demo-dry-run", "--out", str(out)])


def test_result_shape_and_unknown_cost(tmp_path):
    path = tmp_path / "fixture.json"
    # Only mathematical endpoints and a missing measurement. These are schema
    # tests on invented row names, never a PLE dev run.
    raw = {"model": "google-cloud/gemini-4-neon", "tasks": [
        {"id": "unit-a", "score": 1, "measured": True, "tokens": {"input": 10, "cache": 5}},
        {"id": "unit-b", "score": 0, "measured": False, "tokens": None},
    ]}
    path.write_bytes(json.dumps(raw).encode())
    meta = {"unit-a": {"domain": "Civil engineering", "grading": "checks-judge"}}
    run = load_run(path, meta)
    assert run.measured == 1 and run.score == 1 / 2 and run.cost is None
    assert run.results[0].domain == "Civil" and run.results[0].grader == "checks-judge"
    assert run.results[1].outcome == "unmeasured"
    assert run.results[0].cost == pytest.approx((5*3 + 5*0.15) / 1_000_000)
    assert task_cost({"tokens": {"input": 1}}, "unpriced") == (None, "unknown")
    assert task_cost({"cost_usd": 0}, "unpriced") == (0, "reported")
    with pytest.raises(ValueError):
        task_cost({"tokens": {"input": 1, "cache": 3}}, run.model)
    raw["score"] = 1
    path.write_bytes(json.dumps(raw).encode())
    with pytest.raises(ValueError):
        load_run(path, meta)
    raw["tasks"].append(raw["tasks"][0])
    path.write_bytes(json.dumps(raw).encode())
    with pytest.raises(ValueError):
        load_run(path, meta)


def test_frontier_tie_handling_and_incomplete_runs():
    def point(cost, value, measured=True, judge="same"):
        row = Result("unit", "Civil", "checks", measured, value, cost, "reported")
        return Run("boundary", "unit", [row], judge, "fixture", value)

    low, high = point(1, 0), point(2, 1)
    assert frontier([high, low, point(2, 0), point(3, 1), point(0, 0, False)]) == [low, high]
    with pytest.raises(ValueError):
        frontier([low, point(2, 1, judge="different")])


def test_manifest_and_comparison_cli(tmp_path):
    source = tmp_path / "manifest.yaml"
    source.write_bytes(b"tasks:\n- id: unit\n  domain: Mechanical engineering\n  grading: checks\n")
    assert manifest(source)["unit"]["grading"] == "checks"
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(json.dumps({"tasks": [{"id": "unit", "measured": True,
                                               "score": 0, "tokens": {"input": 1}}]}).encode())
    main([str(fixture), str(fixture), "--manifest", str(source), "--out", str(tmp_path),
          "--labels", "unit-left", "unit-right", "--models", "gemini-helium", "gemini-4-neon"])
    table = (tmp_path / "comparison_table.md").read_text("utf-8")
    assert "unit-left" in table and "unit-right" in table and "estimated" in table
    assert (tmp_path / "dev_failure_breakdown_02.svg").stat().st_size > 0
