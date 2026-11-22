"""Release packaging and README claims reuse artifact values; no fits or network."""

import importlib.util
from pathlib import Path

import nbformat
import pandas as pd
import pytest

pytestmark = pytest.mark.integration


def test_readme_main_table_matches_artifacts():
    text = Path("README.md").read_text("utf-8")
    table = pd.read_csv("results/final/posthoc/benchmarks.csv")
    for row in table.itertuples():
        assert f"| {row.sharpe:.4f} | {row.ceq * 100:.3f}% | {row.cagr * 100:.3f}% |" in text
    assert "report-only" in text and "--from-snapshot" in text
    assert "Post-hoc exploratory (not pre-registered)" in text


def test_reproduction_verifies_supplemental_inventories_and_no_execution_times():
    spec = importlib.util.spec_from_file_location("reproduce", "scripts/reproduce.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_final()
    notebook = nbformat.read("notebooks/report.ipynb", as_version=4)
    assert all("execution" not in c.metadata for c in notebook.cells)
