"""Audit all numerical paper prose against artifact-derived selectors."""

import importlib.util
import json
import re
from pathlib import Path

import nbformat
import pandas as pd
import pytest

pytestmark = pytest.mark.integration


def builder():
    spec = importlib.util.spec_from_file_location("polish_report", Path("scripts/polish_report.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_numerical_markdown_is_artifact_derived():
    module = builder()
    cells, expected_claims = module.render_cells()
    notebook = nbformat.read("notebooks/report.ipynb", as_version=4)
    actual = [c.source for c in notebook.cells if c.cell_type == "markdown"]
    assert actual == [c.source for c in cells if c.cell_type == "markdown"]
    registry = json.loads(Path("results/final/posthoc/claims.json").read_text("utf-8"))
    assert registry["claims"] == expected_claims
    pattern = r"[+-]?\d+(?:\.\d+)?"
    allowed = set()
    for claim in registry["claims"]:
        value = module.resolve(claim["source"], claim["selector"])
        if isinstance(value, (float, int)):
            value *= claim["scale"]
        assert format(value, claim["format"]) == claim["text"]
        allowed.update(re.findall(pattern, claim["text"]))
    # D-022 is an identifier, not a quantitative claim; its explanation is separately checked.
    prose = "\n".join(actual).replace("D-022", "decision").replace("T10", "training run")
    assert set(re.findall(pattern, prose)) <= allowed


def test_seed_identity_and_discussion_claims_against_artifacts():
    weekly = pd.read_csv("results/final/weekly_returns.csv")
    alloc = pd.read_csv("results/final/allocations.csv")
    for model in ("linear", "linear_flat"):
        first = alloc.query("policy == @model + '_seed_0'")[["A", "B", "C"]].reset_index(drop=True)
        for seed in range(1, 10):
            name = f"{model}_seed_{seed}"
            other = alloc.loc[alloc.policy == name, ["A", "B", "C"]].reset_index(drop=True)
            pd.testing.assert_frame_equal(first, other, check_exact=True)
            assert weekly[f"{model}_seed_0"].equals(weekly[name])
    ladder = pd.read_csv("results/final/ladder.csv").set_index("policy")
    static = ladder.loc["static_optimal", "sharpe"]
    assert static < ladder.loc["ew", "sharpe"] and static < ladder.loc["spy", "sharpe"]
    vertices = ladder.loc[ladder.index.str.startswith("transformer_seed_"), "vertex_share"]
    assert round(vertices.min() * 100) == 57 and round(vertices.max() * 100) == 70
    weekdays = pd.read_csv("results/final/weekdays.csv")
    monday = weekdays.query("policy == 'static_optimal' and weekday == 0").sharpe.iloc[0]
    primary = json.loads(Path("results/final/primary.json").read_text("utf-8"))
    assert abs(monday - static) > abs(primary["delta_sharpe"])


def test_export_is_standalone_and_heatmaps_are_unsmoothed():
    source = Path("scripts/polish_report.py").read_text("utf-8")
    assert 'interpolation="nearest"' in source
    exported = Path("notebooks/report.html").read_text("utf-8")
    assert 'src="data:image/png;base64,' in exported
    assert not re.search(r'src=["\']https?://', exported)
    assert (
        "Executive summary" in exported and "Team verification" in exported
    ) or "LLM-use" in exported
