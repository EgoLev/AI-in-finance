"""Check saved report outputs and offline execution from clean-checkout inputs."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
from nbclient import NotebookClient
from nbformat import NotebookNode

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path("02_final_report.ipynb")
IGNORED_RESULTS = (
    Path("results/study5/runs"),
    Path("results/runs"),
    Path("results/cache"),
)
ABSOLUTE_PATH = re.compile(
    r"""(?m)\b[A-Za-z]:[/\\]|(?i:\bfile:/)|^[ \t]*/(?=[\w.~-])"""
    r"""|['"`(=]\s*(?:/+|\\{2,})(?=[\w.~-])"""
)

pytestmark = pytest.mark.integration


class _CurrentInterpreterSpec(KernelSpecManager):
    def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
        assert kernel_name == "python3"
        return KernelSpec(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="Python 3",
            language="python",
        )


def _check_sources(notebook: NotebookNode) -> None:
    for cell in notebook.cells:
        assert ABSOLUTE_PATH.search(cell.source) is None, f"Absolute path in {cell.id}"
        normalized = re.sub(r"[/\\]+", "/", cell.source).casefold()
        for path in IGNORED_RESULTS:
            assert path.as_posix() not in normalized, cell.id


def _check_outputs(notebook: NotebookNode) -> None:
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert cells, "Report has no code cells"
    for count, cell in enumerate(cells, 1):
        assert cell.execution_count == count, f"Missing or out-of-order execution in {cell.id}"
        assert cell.outputs, f"Missing saved outputs in {cell.id}"
        assert all(output.output_type != "error" for output in cell.outputs), cell.id
    assert any("image/png" in output.get("data", {}) for cell in cells for output in cell.outputs)


def test_final_report_has_saved_outputs() -> None:
    notebook = nbformat.read(ROOT / REPORT, as_version=4)
    _check_sources(notebook)
    _check_outputs(notebook)


@pytest.mark.slow
def test_final_report_executes_from_clean_checkout(tmp_path: Path) -> None:
    inventory = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    for filename in filter(None, inventory.split(b"\0")):
        relative = Path(os.fsdecode(filename))
        source = ROOT / relative
        if any(relative.is_relative_to(path) for path in IGNORED_RESULTS) or not source.is_file():
            continue
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    assert all(not (tmp_path / path).exists() for path in IGNORED_RESULTS)
    notebook = nbformat.read(tmp_path / REPORT, as_version=4)
    _check_sources(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    manager = AsyncKernelManager(
        kernel_name="python3",
        kernel_spec_manager=_CurrentInterpreterSpec(),
        connection_file=str(tmp_path / "kernel.json"),
    )
    NotebookClient(notebook, km=manager, timeout=300, record_timing=False).execute(
        cwd=str(tmp_path), cleanup_kc=True
    )
    _check_outputs(notebook)
