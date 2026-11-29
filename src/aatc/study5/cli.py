"""Command line entry point for registered study runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import typer

from aatc.study5.runner import RunSpec, execute, request_stop, run_lock, status

RUNS: dict[str, Callable[[], RunSpec]] = {}
RUN_ROOT = Path("results/study5/runs")
app = typer.Typer(no_args_is_help=True)


def register_run(name: str, factory: Callable[[], RunSpec]) -> None:
    """Register a named Study 5 run factory for CLI dispatch."""
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError("run name must be a simple identifier")
    if name in RUNS:
        raise ValueError(f"run already registered: {name}")
    RUNS[name] = factory


def _ensure_registered(name: str) -> None:
    if name not in RUNS:
        import aatc.study5.runs  # noqa: F401

    if name not in RUNS:
        typer.echo(f"{name}: not implemented in this build", err=True)
        raise typer.Exit(2)


def _spec(name: str) -> RunSpec:
    _ensure_registered(name)
    return RUNS[name]()


@app.command()
def run(
    name: str,
    workers: Annotated[int | None, typer.Option(min=1)] = None,
    scratch: Path | None = None,
    first_fold_only: bool = False,
) -> None:
    """Execute or resume a registered Study 5 run by name."""
    if first_fold_only and name != "pretest":
        typer.echo("--first-fold-only is only valid for pretest", err=True)
        raise typer.Exit(2)
    if scratch is not None and (scratch / name).resolve() == (RUN_ROOT / name).resolve():
        typer.echo("--scratch must not resolve to the official run directory", err=True)
        raise typer.Exit(2)
    spec = _spec(name)
    spec = replace(spec, allow_dirty=scratch is not None)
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
    """Verify and write the official pre-test gate receipt."""
    from aatc.study5.runs import write_pretest_receipt

    path = write_pretest_receipt()
    typer.echo(str(path))
    if json.loads(path.read_text(encoding="utf-8")).get("passed") is not True:
        raise typer.Exit(1)


@app.command(name="status")
def status_command(name: str) -> None:
    """Print read-only completion status for a named Study 5 run."""
    _ensure_registered(name)
    from aatc.study5.runs import ALL_RUNS, status_units

    units = status_units(name) if name in ALL_RUNS else RUNS[name]().units
    typer.echo(json.dumps(status(RUN_ROOT / name, units)))


@app.command(name="stop")
def stop_command(name: str) -> None:
    """Write a stop sentinel requesting graceful halt of a running Study 5 job."""
    _ensure_registered(name)
    request_stop(RUN_ROOT / name)


@app.command(name="bundle-export")
def bundle_export_command(
    out: Annotated[Path, typer.Option()] = Path("results/study5/bundle"),
) -> None:
    """Export evaluation inputs from the completed official runs."""
    from aatc.study5.bundle import export_bundle

    manifest = export_bundle(out_dir=out)
    typer.echo(f"{out}: {manifest['total_bytes']:,} bytes")


@app.command(name="bundle-verify")
def bundle_verify_command(
    bundle: Annotated[Path, typer.Option()] = Path("results/study5/bundle"),
) -> None:
    """Verify the bundle's files and frozen run provenance."""
    from aatc.study5.bundle import verify_bundle

    manifest = verify_bundle(bundle_dir=bundle)
    typer.echo(f"Verified {bundle}: {manifest['total_bytes']:,} bytes")


@app.command(name="bundle-evaluate")
def bundle_evaluate_command(
    phase: Annotated[Literal["test", "pretest"], typer.Option()],
    out: Annotated[Path, typer.Option()],
    bundle: Annotated[Path, typer.Option()] = Path("results/study5/bundle"),
) -> None:
    """Write registered evaluation tables from a verified bundle."""
    from aatc.study5.bundle import BundleSource
    from aatc.study5.tables import FINAL_DIRS, run_evaluation

    target = out.resolve()
    for directory in (bundle, RUN_ROOT, *FINAL_DIRS.values()):
        protected = directory.resolve()
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise typer.BadParameter(
                "choose an output directory separate from the bundle and results"
            )
    run_evaluation(".", out, phase=phase, source=BundleSource(bundle))
    typer.echo(str(out))
