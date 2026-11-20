"""Command-line entry points; I/O belongs at this boundary."""

from pathlib import Path

import typer

from aatc.config import load_protocol, protocol_sha256

app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
sleeves_app = typer.Typer(no_args_is_help=True)
calibrate_app = typer.Typer(no_args_is_help=True)
protocol_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(sleeves_app, name="sleeves")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(protocol_app, name="protocol")


def _pending(task: str) -> None:
    raise typer.BadParameter(f"not implemented (task {task})")


@data_app.command()
def download(force: bool = False) -> None:
    """Download and commit a verifiable market snapshot."""
    _pending("T01")


@data_app.command()
def verify() -> None:
    """Verify snapshot hashes and accounting conventions."""
    _pending("T01")


@sleeves_app.command()
def report(dev_only: bool = False) -> None:
    """Write development-period sleeve diagnostics."""
    _pending("T04")


@calibrate_app.command(name="lambda")
def calibrate_lambda(dev_only: bool = False) -> None:
    """Calibrate risk aversion on development observations only."""
    _pending("T04")


@calibrate_app.command(name="epochs")
def calibrate_epochs(dev_only: bool = False) -> None:
    """Calibrate training duration on development observations only."""
    _pending("T07")


@protocol_app.command()
def lock(config: Path = Path("configs/protocol.yaml")) -> None:
    """Write a raw-byte SHA256 lock alongside a fully calibrated frozen protocol."""
    protocol = load_protocol(config)
    if not protocol.frozen:
        raise typer.BadParameter("protocol must have frozen: true before locking")
    config.with_suffix(".lock").write_text(protocol_sha256(config) + "\n", encoding="utf-8")


@app.command()
def walkforward(
    fold: int | None = None, resume: str | None = None, synthetic: bool = False
) -> None:
    """Fit annual folds and stitch their out-of-sample allocations."""
    _pending("T09")


@app.command()
def evaluate(run: str = typer.Option(...)) -> None:
    """Evaluate all pre-registered policies and robustness checks."""
    _pending("T11")
