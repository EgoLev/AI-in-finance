"""Time proposed course candidates on pre-test folds, without exporting selection metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import torch
from course_monitor import Batch, EpochMonitor, Execution, TrainingObjective, fit_monitored
from course_regularisation import PATIENCE, candidates, variant_config, write_json
from course_resources import design_fingerprint
from torch import nn

from aatc.config import IRX_DAYS_PER_YEAR, Protocol, load_protocol
from aatc.data.development import development_market
from aatc.data.snapshot import load_snapshot
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.features.daily import daily_features
from aatc.models.allocation import residual_allocation
from aatc.models.residual import ResidualPolicy, SequenceResidual
from aatc.portfolio.simulator import combine, simulate
from aatc.schedule import build_schedule
from aatc.training.loss import mean_variance
from aatc.walkforward import t10_lock

NEURAL = ("restricted", "turnover_penalty", "negative_sharpe", "reduced_features")
EXECUTION = Execution(threads=2, chunk_size=64, save_every=10)
EPSILON = 0.5
TURNOVER_PENALTY = 0.0001


def holding_rf(market: MarketData, decisions: list[str], config: Protocol) -> torch.Tensor:
    """IRX known at each training decision, compounded over the matched holding horizon."""
    schedule = build_schedule(market.calendar, config.schedule.primary_weekday)
    dates = pd.DatetimeIndex(decisions)
    rows = schedule.set_index("decision").loc[dates]
    yields = align_irx(market, config).loc[dates].to_numpy(copy=True)
    days = (rows["exit"] - rows["execution"]).dt.days.to_numpy(copy=True)
    return torch.tensor((1 + yields / 100) ** (days / IRX_DAYS_PER_YEAR) - 1, dtype=torch.float64)


def objective(config: Protocol, name: str, rf: torch.Tensor) -> TrainingObjective:
    """Train on a changed objective while the monitor keeps its common validation score."""
    assert config.training.lambda_ is not None
    risk_penalty = config.training.lambda_

    def loss(alloc: torch.Tensor, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        result = simulate(
            combine(alloc, q),
            r,
            config.costs.kappa_bps_primary / 10000,
            smooth_eps=config.training.smooth_abs_eps,
        )
        if name == "turnover_penalty":
            return mean_variance(result, risk_penalty, TURNOVER_PENALTY)
        excess = result.net_returns - rf
        return (
            -math.sqrt(config.evaluation.annualization)
            * excess.mean()
            / (excess.var(correction=1) + 1e-12).sqrt()
        )

    return loss


def reduced_policy(anchor: torch.Tensor, config: Protocol, columns: list[int]) -> ResidualPolicy:
    """Keep the reference's initialized weights for the retained input features."""
    policy = ResidualPolicy("transformer", anchor, config)
    assert isinstance(policy.g, SequenceResidual)
    previous = policy.g.projection
    rng = torch.get_rng_state()
    projection = nn.Linear(len(columns), previous.out_features, dtype=torch.float64)
    torch.set_rng_state(rng)
    with torch.no_grad():
        projection.weight.copy_(previous.weight[:, columns])
        projection.bias.copy_(previous.bias)
    policy.g.projection = projection
    return policy


def ridge_allocations(
    train: Batch,
    validation: Batch,
    anchor: torch.Tensor,
    columns: list[int],
    *,
    ridge: bool = True,
) -> torch.Tensor:
    """Train ridge on relative gross sleeve outcomes, then form long-only allocations."""
    train_x = train[0][:, -1, columns]
    val_x = validation[0][:, -1, columns]
    sleeve_returns = (train[1] * train[2].unsqueeze(1)).sum(-1)
    relative_returns = sleeve_returns - sleeve_returns.mean(dim=1, keepdim=True)
    x_mean, y_mean = train_x.mean(0), relative_returns.mean(0)
    x = train_x - x_mean
    y = relative_returns - y_mean
    if ridge:
        covariance = x.T @ x / len(x)
        beta = torch.linalg.solve(
            covariance + torch.eye(len(columns), dtype=x.dtype), x.T @ y / len(x)
        )
    else:
        beta = torch.linalg.lstsq(x, y, driver="gelsd").solution
    forecasts = (val_x - x_mean) @ beta + y_mean
    return residual_allocation(anchor.softmax(-1), forecasts / 0.01, 1.0)


def fit_candidate(
    name: str,
    anchor: torch.Tensor,
    train: Batch,
    validation: Batch,
    columns: list[int],
    rf: torch.Tensor,
    config: Protocol,
    checkpoint: Path,
    epochs: int,
    seed: int = 0,
) -> tuple[ResidualPolicy, EpochMonitor, Batch]:
    variant = next(item for item in candidates(config) if item.name == "smaller")
    config = variant_config(config, variant)
    if name == "restricted":
        models = config.models.model_copy(
            update={"residual": config.models.residual.model_copy(update={"epsilon": EPSILON})}
        )
        config = config.model_copy(update={"models": models})
    factory = None
    if name == "reduced_features":
        train = (train[0][..., columns], train[1], train[2])
        validation = (validation[0][..., columns], validation[1], validation[2])

        def factory() -> ResidualPolicy:
            return reduced_policy(anchor, config, columns)

    alternate = (
        objective(config, name, rf) if name in ("turnover_penalty", "negative_sharpe") else None
    )
    assert config.training.lambda_ is not None
    options = {
        "lambda_": config.training.lambda_,
        "seed": seed,
        "lr": variant.lr,
        "weight_decay": variant.decay,
        "patience": PATIENCE,
        "execution": EXECUTION,
        "resume_path": checkpoint,
        "training_objective": alternate,
        "model_factory": factory,
    }
    model, monitor = fit_monitored(
        "transformer", anchor, train, validation, config, epochs=epochs, **options
    )
    return model, monitor, validation


def measure_neural(
    name: str,
    anchor: torch.Tensor,
    train: Batch,
    validation: Batch,
    columns: list[int],
    rf: torch.Tensor,
    config: Protocol,
    scratch: Path,
) -> float:
    path = scratch / "training.pt"
    args = (name, anchor, train, validation, columns, rf, config, path)
    fit_candidate(*args, epochs=2)
    started = perf_counter()
    _, monitor, _ = fit_candidate(*args, epochs=12)
    measured = (perf_counter() - started) / 10
    assert monitor.history[-1].epochs == 12
    path.unlink()
    return measured


def benchmark(output: Path) -> None:
    from aatc.evaluation.calibration import prepare_calibration

    config = load_protocol()
    provenance = {**design_fingerprint(config), "benchmark": "priorities-v1"}
    if output.exists():
        result = json.loads(output.read_text())
        if result["provenance"] != provenance:
            raise ValueError("The output belongs to a different benchmark environment.")
        print(json.dumps(result, indent=2))
        return
    market = development_market(load_snapshot(config.data.snapshot_dir), config)
    feature_names = daily_features(market, config).columns
    columns = [
        i for i, name in enumerate(feature_names) if name.endswith(("_mom63", "_mom126", "_vol63"))
    ]
    assert len(columns) == 12 and config.training.lambda_ is not None
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        for year in (2011, 2012):
            split = config.calibration.model_copy(
                update={
                    "dev_train_end": config.calibration.dev_train_end.replace(year=year - 1),
                    "dev_end": config.calibration.dev_end.replace(year=year),
                }
            )
            fold = config.model_copy(update={"calibration": split})
            started = perf_counter()
            inputs = prepare_calibration(market, fold, config.training.lambda_)
            elapsed = perf_counter() - started
            rf = holding_rf(market, inputs.metadata["train_decisions"], config)
            rates = {}
            for name in NEURAL:
                rates[name] = measure_neural(
                    name,
                    inputs.b_star,
                    inputs.train,
                    inputs.validation,
                    columns,
                    rf,
                    config,
                    Path(scratch),
                )
            started = perf_counter()
            allocations = ridge_allocations(inputs.train, inputs.validation, inputs.b_star, columns)
            ridge_seconds = perf_counter() - started
            assert torch.allclose(
                allocations.sum(-1), torch.ones(len(allocations), dtype=torch.float64)
            )
            rows.append(
                {
                    "validation_year": year,
                    "train_weeks": len(inputs.train[0]),
                    "validation_weeks": len(inputs.validation[0]),
                    "last_validation_exit": inputs.metadata["validation_last_exit"],
                    "preparation_seconds": elapsed,
                    "neural_seconds_per_epoch": rates,
                    "ridge_fit_and_prediction_seconds": ridge_seconds,
                }
            )
    result = {
        "provenance": provenance,
        "cpu_threads": EXECUTION.threads,
        "chunk_size": EXECUTION.chunk_size,
        "retained_features": feature_names[columns].tolist(),
        "timings": rows,
    }
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cache/course_regularisation/candidate_benchmark.json"),
    )
    args = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        benchmark(args.output)
