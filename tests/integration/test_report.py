"""The report consumes final artifacts only, executes, and preserves the registered provenance."""

import ast
import hashlib
import json
from pathlib import Path

import nbformat
import pytest

pytestmark = pytest.mark.integration


def test_report_is_executed_artifact_only():
    notebook = nbformat.read(Path("notebooks/report.ipynb"), as_version=4)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert cells and all(isinstance(cell.execution_count, int) for cell in cells)
    assert all(output.output_type != "error" for cell in cells for output in cell.outputs)
    imported = []
    for cell in cells:
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.Import):
                imported.extend(a.name.split(".")[0] for a in node.names)
            if isinstance(node, ast.ImportFrom):
                imported.append(node.module.split(".")[0])
    assert set(imported) <= {"pathlib", "json", "pandas", "IPython"}
    combined = "\n".join(c.source for c in cells)
    assert 'ROOT / "results/final"' in combined
    assert "results/runs" not in combined and "data/snapshot" not in combined


def test_final_inventory_and_reported_primary_identity():
    final = Path("results/final")
    manifest = json.loads((final / "artifacts.json").read_text("utf-8"))
    expected = {
        p.relative_to(final).as_posix()
        for p in final.rglob("*")
        if p.is_file() and p.name != "artifacts.json" and "posthoc" not in p.parts
    }
    assert set(manifest["sha256"]) == expected
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((final / name).read_bytes()).hexdigest() == digest, name
    # Additions have a separate inventory; the original inventory and every digest stay fixed.
    posthoc = final / "posthoc"
    if posthoc.exists():
        additions = json.loads((posthoc / "artifacts.json").read_text("utf-8"))
        actual = {
            p.relative_to(posthoc).as_posix()
            for p in posthoc.rglob("*")
            if p.is_file() and p.name != "artifacts.json"
        }
        assert set(additions["sha256"]) == actual
        for name, digest in additions["sha256"].items():
            assert hashlib.sha256((posthoc / name).read_bytes()).hexdigest() == digest, name
    primary = json.loads((final / "primary.json").read_text("utf-8"))
    summary = json.loads(Path("results/t10_manifest_summary.json").read_text("utf-8"))
    assert primary["run_id"] == summary["run_id"]
    assert primary["protocol_hash"] == summary["manifest"]["protocol_hash"]
    assert primary["data_hash"] == summary["manifest"]["data_hash"]
    assert primary["periods"] == summary["verified"]["periods"]
