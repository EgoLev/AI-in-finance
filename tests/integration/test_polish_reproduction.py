"""Release packaging and README claims reuse artifact values; no fits or network."""

import hashlib
import importlib.util
import json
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


def test_archived_fresh_clone_completed_offline_and_was_removed():
    record = json.loads(Path("results/final/posthoc/fresh_clone.json").read_text("utf-8"))
    assert record["success"] and record["clone_removed"]
    assert not record["raw_runs_present_in_clone"]
    assert all(c["returncode"] == 0 for c in record["commands"])
    assert "--offline" in record["commands"][1]["argv"]
    assert "--offline" in record["commands"][2]["argv"]
    assert not Path(".repro_check").exists()


def test_release_export_inventory():
    inventory = json.loads(Path("docs/release_v1_1.json").read_text("utf-8"))
    for name, expected in inventory["sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
