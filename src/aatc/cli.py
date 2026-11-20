"""Command tree for the milestone scaffold; no strategy or backtest execution yet."""

import logging
from pathlib import Path
from typing import Annotated, Final, NoReturn

import typer
import yaml
from pydantic import ValidationError

from aatc.config import load_protocol, protocol_sha256

logger = logging.getLogger(__name__)
DEFAULT_PROTOCOL_PATH: Final = Path("configs/protocol.yaml")
app = typer.Typer(help="Adaptive AI Trading Strategy Controller", no_args_is_help=True)
data_app = typer.Typer(help="Offline market snapshot tools.", no_args_is_help=True)
sleeves_app = typer.Typer(help="Development-period sleeve diagnostics.", no_args_is_help=True)
calibrate_app = typer.Typer(help="Development-period calibration.", no_args_is_help=True)
protocol_app = typer.Typer(help="Human-operated protocol freeze tools.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(sleeves_app, name="sleeves")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(protocol_app, name="protocol")


@app.callback()
def configure_logging() -> None:
    """Configure human-readable diagnostics when the CLI is invoked."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def _not_implemented(milestone: str) -> NoReturn:
    logger.error("not implemented (milestone %s)", milestone)
    raise typer.Exit(code=1)


@data_app.command("download")
def data_download() -> None:
    """Download a snapshot (M1); this stub never accesses the network."""
    _not_implemented("M1")


@data_app.command("verify")
def data_verify() -> None:
    """Verify a committed snapshot (M1)."""
    _not_implemented("M1")


@sleeves_app.command("report")
def sleeves_report(dev_only: Annotated[bool, typer.Option("--dev-only")] = False) -> None:
    """Report diagnostics using only the development period (M3); reads no data yet."""
    _not_implemented("M3")


@calibrate_app.command("lambda")
def calibrate_lambda(dev_only: Annotated[bool, typer.Option("--dev-only")] = False) -> None:
    """Calibrate lambda using only development data (M3); reads no data yet."""
    _not_implemented("M3")


@calibrate_app.command("epochs")
def calibrate_epochs(dev_only: Annotated[bool, typer.Option("--dev-only")] = False) -> None:
    """Calibrate epochs using only development data (M4c); reads no data yet."""
    _not_implemented("M4c")


@protocol_app.command("lock")
def protocol_lock(
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, readable=True),
    ] = DEFAULT_PROTOCOL_PATH,
) -> None:
    """Write a sibling .lock hash only when a human has already set frozen: true.

    Does not change protocol parameters, calibration values, dates, or frozen status.
    """
    try:
        protocol = load_protocol(config)
        if not protocol.frozen:
            logger.error("Refusing to lock: a human must set frozen: true first")
            raise typer.Exit(code=1)
        lock = config.with_suffix(".lock")
        lock.write_text(protocol_sha256(config) + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValidationError, yaml.YAMLError) as error:
        logger.error("Cannot lock protocol: %s", error)
        raise typer.Exit(code=1) from error
    logger.info("Protocol locked: %s", lock)


@app.command("walkforward")
def walkforward() -> None:
    """Run the pre-registered walk-forward experiment (M5); reads no data yet."""
    _not_implemented("M5")


@app.command("evaluate")
def evaluate(run: Annotated[str, typer.Option("--run")]) -> None:
    """Evaluate an immutable run (M6a); reads no results yet."""
    _not_implemented("M6a")
