"""Execute the artifact-only report with nbclient and workspace-local Jupyter caches."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_report() -> None:
    for variable, suffix in (
        ("JUPYTER_RUNTIME_DIR", "jupyter/runtime"),
        ("JUPYTER_DATA_DIR", "jupyter/data"),
        ("JUPYTER_CONFIG_DIR", "jupyter/config"),
        ("IPYTHONDIR", "ipython"),
        ("MPLCONFIGDIR", "matplotlib"),
    ):
        directory = ROOT / "results/cache" / suffix
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    import nbformat
    from nbclient import NotebookClient

    path = ROOT / "notebooks/report.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        record_timing=False,
    ).execute()
    path.write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    print(f"Executed {path.relative_to(ROOT)} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    run_report()
