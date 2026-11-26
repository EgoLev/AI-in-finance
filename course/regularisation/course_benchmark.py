"""Measure sequential CPU runtime using pre-test development data only."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from course_monitor import Batch, Execution, fit_monitored
from course_regularisation import candidates, variant_config, write_json
from course_resources import design_fingerprint

from aatc.config import load_protocol
from aatc.data.development import development_market
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.calibration import prepare_calibration
from aatc.walkforward import t10_lock

WARMUP = 2
TIMED_EPOCHS = 10
LATE_FOLD_ROWS = 1029


def repeat_rows(batch: Batch, rows: int) -> Batch:
    """Emulate a larger batch with earlier data without opening a historical evaluation fold."""
    indices = torch.arange(rows) % len(batch[0])
    return batch[0][indices], batch[1][indices], batch[2][indices]


def benchmark(output: Path) -> None:
    config = load_protocol()
    settings = Execution(threads=2, chunk_size=64, save_every=10)
    provenance = {
        **design_fingerprint(config),
        "system": platform.platform(),
        "execution": asdict(settings),
        "warmup_epochs": WARMUP,
        "timed_epochs": TIMED_EPOCHS,
        "late_fold_rows": LATE_FOLD_ROWS,
    }
    if output.exists():
        result = json.loads(output.read_text())
        if result["provenance"] != provenance:
            raise ValueError("Use a new output path for timings on this system or configuration.")
        print(json.dumps(result, indent=2))
        return

    assert config.training.lambda_ is not None
    variant = next(candidate for candidate in candidates(config) if candidate.name == "smaller")
    model_config = variant_config(config, variant)
    base = perf_counter()
    market = development_market(load_snapshot(config.data.snapshot_dir), config)
    snapshot_seconds = perf_counter() - base
    output.parent.mkdir(parents=True, exist_ok=True)
    timings = []
    with TemporaryDirectory(dir=output.parent) as scratch:

        def measure(label: str, train: Batch, validation: Batch | None) -> None:
            checkpoint = Path(scratch) / "timing.pt"
            params = {
                "lambda_": config.training.lambda_,
                "seed": 0,
                "lr": variant.lr,
                "weight_decay": variant.decay,
                "patience": 50 if validation is not None else None,
                "execution": settings,
                "resume_path": checkpoint,
            }
            fit_monitored(
                variant.model,
                inputs.b_star,
                train,
                validation,
                model_config,
                epochs=WARMUP,
                **params,
            )
            started = perf_counter()
            fit_monitored(
                variant.model,
                inputs.b_star,
                train,
                validation,
                model_config,
                epochs=WARMUP + TIMED_EPOCHS,
                **params,
            )
            elapsed = perf_counter() - started
            checkpoint.unlink()
            timings.append(
                {
                    "case": label,
                    "training_rows": len(train[0]),
                    "validation_rows": 0 if validation is None else len(validation[0]),
                    "timed_seconds": elapsed,
                    "seconds_per_epoch": elapsed / TIMED_EPOCHS,
                }
            )

        for year in (2011, 2012):
            split = config.calibration.model_copy(
                update={
                    "dev_train_end": config.calibration.dev_train_end.replace(year=year - 1),
                    "dev_end": config.calibration.dev_end.replace(year=year),
                }
            )
            fold_config = config.model_copy(update={"calibration": split})
            started = perf_counter()
            inputs = prepare_calibration(market, fold_config, config.training.lambda_)
            prep = perf_counter() - started
            measure(f"{year} validation", inputs.train, inputs.validation)
            timings[-1].update(
                {
                    "preparation_seconds": prep,
                    "train_last_exit": inputs.metadata["train_last_exit"],
                    "validation_last_exit": inputs.metadata["validation_last_exit"],
                }
            )
        measure("annual-refit kernel, real development rows", inputs.train, None)
        measure(
            "annual-refit kernel, repeated development rows",
            repeat_rows(inputs.train, LATE_FOLD_ROWS),
            None,
        )

    result = {
        "provenance": provenance,
        "model": asdict(variant),
        "snapshot_seconds": snapshot_seconds,
        "timings": timings,
    }
    write_json(output, result)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cache/course_regularisation/real_fold_benchmark.json"),
    )
    args = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        benchmark(args.output)


if __name__ == "__main__":
    main()
