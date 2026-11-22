"""Command-line entry points; I/O belongs at this boundary."""

import json
import logging
from pathlib import Path

import typer

from aatc.config import load_protocol, protocol_sha256
from aatc.data.snapshot import download_snapshot, load_snapshot
from aatc.data.verify import verify_market

app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
sleeves_app = typer.Typer(no_args_is_help=True)
calibrate_app = typer.Typer(no_args_is_help=True)
protocol_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(sleeves_app, name="sleeves")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(protocol_app, name="protocol")


@data_app.command()
def download(force: bool = False) -> None:
    """Download and commit a verifiable market snapshot."""
    try:
        download_snapshot(load_protocol(), force=force)
    except (ValueError, RuntimeError, FileExistsError) as error:
        raise typer.BadParameter(str(error)) from error


@data_app.command()
def verify() -> None:
    """Verify snapshot hashes and accounting conventions."""
    config = load_protocol()
    try:
        verify_market(load_snapshot(config.data.snapshot_dir), config)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error


@sleeves_app.command()
def report(dev_only: bool = False) -> None:
    """Write development-period sleeve diagnostics."""
    if not dev_only:
        raise typer.BadParameter("--dev-only is required")
    from aatc.evaluation.development import write_sleeve_report

    config = load_protocol()
    write_sleeve_report(load_snapshot(config.data.snapshot_dir), config)


@calibrate_app.command(name="lambda")
def calibrate_lambda(dev_only: bool = False) -> None:
    """Calibrate risk aversion on development observations only."""
    if not dev_only:
        raise typer.BadParameter("--dev-only is required")
    from aatc.evaluation.development import write_lambda_calibration

    config = load_protocol()
    write_lambda_calibration(load_snapshot(config.data.snapshot_dir), config)


@calibrate_app.command(name="epochs")
def calibrate_epochs(dev_only: bool = False) -> None:
    """Calibrate training duration on development observations only."""
    if not dev_only:
        raise typer.BadParameter("--dev-only is required")
    from aatc.evaluation.calibration import write_training_calibration

    config = load_protocol()
    calibration = json.loads(Path("results/calibration/lambda.json").read_text(encoding="utf-8"))
    logging.basicConfig(level=logging.INFO)
    write_training_calibration(
        load_snapshot(config.data.snapshot_dir), config, float(calibration["lambda"])
    )


@protocol_app.command()
def lock(config: Path = Path("configs/protocol.yaml")) -> None:
    """Write a raw-byte SHA256 lock alongside a fully calibrated frozen protocol."""
    protocol = load_protocol(config)
    if not protocol.frozen:
        raise typer.BadParameter("protocol must have frozen: true before locking")
    config.with_suffix(".lock").write_text(protocol_sha256(config) + "\n", encoding="utf-8")


@app.command()
def walkforward(
    fold: int | None = None,
    resume: str | None = None,
    synthetic: bool = False,
    workers: int | None = None,
) -> None:
    """Fit annual folds and stitch their out-of-sample allocations."""
    from aatc.walkforward import run_walkforward

    logging.basicConfig(level=logging.INFO)
    try:
        run_id = run_walkforward(fold=fold, resume=resume, synthetic=synthetic, workers=workers)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    logging.getLogger(__name__).info("run_id=%s", run_id)


@app.command()
def t10(preflight: bool = False, status: bool = False) -> None:
    """Start/resume the sole T10 run, or perform a read-only preflight/status check."""
    from aatc.walkforward import start_t10, t10_preflight, t10_status

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if preflight and status:
            raise ValueError("choose either --preflight or --status")
        if preflight or status:
            typer.echo(json.dumps(t10_preflight() if preflight else t10_status()))
        else:
            start_t10()
            typer.echo(json.dumps(t10_status()))
    except (ValueError, OSError, MemoryError) as error:
        raise typer.BadParameter(str(error)) from error


@app.command()
def evaluate(run: str = typer.Option(...), robustness: bool = False) -> None:
    """Evaluate all pre-registered policies and robustness checks."""
    from aatc.evaluation.primary import write_primary

    logging.basicConfig(level=logging.INFO)
    try:
        if robustness:
            from aatc.evaluation.robustness import write_robustness

            write_robustness(run)
        else:
            write_primary(run)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
