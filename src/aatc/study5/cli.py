"""Command line entry point for registered study runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from aatc.study5.runner import RunSpec, execute, request_stop, run_lock, status

RUNS: dict[str, Callable[[], RunSpec]] = {}
RUN_ROOT = Path("results/study5/runs")
app = typer.Typer(no_args_is_help=True)


def register_run(name: str, factory: Callable[[], RunSpec]) -> None:
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError("run name must be a simple identifier")
    if name in RUNS:
        raise ValueError(f"run already registered: {name}")
    RUNS[name] = factory


def _spec(name: str) -> RunSpec:
    if name not in RUNS:
        import aatc.study5.runs  # noqa: F401

    if name not in RUNS:
        typer.echo(f"{name}: not implemented in this build", err=True)
        raise typer.Exit(2)
    return RUNS[name]()


@app.command()
def run(
    name: str,
    workers: Annotated[int | None, typer.Option(min=1)] = None,
    scratch: Path | None = None,
    first_fold_only: bool = False,
) -> None:
    if first_fold_only and name != "pretest":
        typer.echo("--first-fold-only is only valid for pretest", err=True)
        raise typer.Exit(2)
    spec = _spec(name)
    if first_fold_only and spec.units:
        fold = min(unit.fold for unit in spec.units)
        spec = replace(spec, units=[unit for unit in spec.units if unit.fold == fold])
    folder = (scratch if scratch is not None else RUN_ROOT) / name
    with run_lock(folder):
        (folder / "STOP").unlink(missing_ok=True)
        report = execute(spec, folder, workers)
    typer.echo(json.dumps(report.__dict__))
    if report.reason != "completed":
        raise typer.Exit(1)


@app.command(name="pretest-receipt")
def pretest_receipt() -> None:
    from aatc.study5.runs import write_pretest_receipt

    path = write_pretest_receipt()
    typer.echo(str(path))
    if json.loads(path.read_text(encoding="utf-8")).get("passed") is not True:
        raise typer.Exit(1)


@app.command(name="status")
def status_command(name: str) -> None:
    spec = _spec(name)
    typer.echo(json.dumps(status(RUN_ROOT / name, spec.units)))


@app.command(name="stop")
def stop_command(name: str) -> None:
    _spec(name)
    request_stop(RUN_ROOT / name)
