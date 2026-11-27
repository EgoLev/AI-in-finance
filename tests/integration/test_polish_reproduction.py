"""Release packaging and README claims reuse artifact values; no fits or network."""

import hashlib
import importlib.util
import json
import subprocess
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


# D-098: files of the v1.1 inventory that may differ from their v1.1 hash, with the decision that
# names the file and lists the commits that changed it (docs/course/DECISIONS.md). The lock
# hashes themselves are never edited; they must keep matching the content at tag v1.1.
DOCUMENTED_AFTER_V1_1 = {"README.md": "D-098"}


def _decision_paragraph(decision: str) -> str:
    for path in Path("docs").rglob("DECISIONS.md"):
        text = path.read_text("utf-8")
        start = text.find(f"**{decision} ")
        if start != -1:
            end = text.find("\n\n**D-", start)
            return text[start : end if end != -1 else None]
    raise AssertionError(f"{decision} is not recorded in any DECISIONS.md")


def test_release_export_inventory():
    inventory = json.loads(Path("docs/release_v1_1.json").read_text("utf-8"))
    for name, expected in inventory["sha256"].items():
        at_tag = subprocess.check_output(["git", "show", f"v1.1:{name}"])
        assert hashlib.sha256(at_tag).hexdigest() == expected, f"lock differs from v1.1: {name}"
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected:
            continue
        assert name in DOCUMENTED_AFTER_V1_1, f"{name} changed after v1.1 without a decision"
        assert name in _decision_paragraph(DOCUMENTED_AFTER_V1_1[name]), name
