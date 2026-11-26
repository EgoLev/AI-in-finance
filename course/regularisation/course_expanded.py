"""Resumable pre-test expanded validation and promotion."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from course_candidate_benchmark import (
    EXECUTION,
    holding_rf,
    objective,
    reduced_policy,
    ridge_allocations,
)
from course_monitor import Batch, EpochMonitor, fit_monitored, forward_chunks
from course_regularisation import PATIENCE, candidates, variant_config, write_json
from course_resources import design_fingerprint
from torch import nn
from torch.nn import functional as F

from aatc.config import Protocol, load_protocol
from aatc.data.development import development_market
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.calibration import CalibrationInputs, prepare_calibration
from aatc.features.daily import daily_features
from aatc.models.residual import ResidualPolicy, feature_dimension
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import mean_variance
from aatc.walkforward import t10_lock

PLAN = Path("docs/plans/course-expanded-screen.md")
YEARS = (2010, 2011, 2012)
POLICIES = (
    "reference",
    "restricted",
    "restricted_equal",
    "negative_sharpe",
    "turnover_penalty",
    "reduced_features",
    "ridge",
    "forecast_ols",
    "cnn",
)
DETERMINISTIC = ("ridge", "forecast_ols")
CAP = 80


class TemporalCNN(nn.Module):
    """One left-padded causal convolution, followed by pooling over the known window."""

    def __init__(self, features: int):
        super().__init__()
        self.filter = nn.Conv1d(features, 8, kernel_size=5, dilation=2)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(8, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = self.filter(F.pad(x.transpose(1, 2), (8, 0)))
        return self.head(self.dropout(values.relu().mean(-1)))


def cnn_policy(anchor: torch.Tensor, config: Protocol) -> ResidualPolicy:
    model = ResidualPolicy("transformer", anchor, config)
    model.g = TemporalCNN(feature_dimension(config)).double()
    return model


def subset(batch: Batch, columns: list[int]) -> Batch:
    return batch[0][..., columns], batch[1], batch[2]


def net_sharpe(net_returns: torch.Tensor, rf: torch.Tensor, config: Protocol) -> torch.Tensor:
    excess = net_returns - rf
    return (
        math.sqrt(config.evaluation.annualization)
        * excess.mean()
        / (excess.var(correction=1) + 1e-12).sqrt()
    )


def fit_policy(
    label: str,
    anchor: torch.Tensor,
    train: Batch,
    validation: Batch | None,
    columns: list[int],
    train_rf: torch.Tensor,
    val_rf: torch.Tensor | None,
    config: Protocol,
    checkpoint: Path,
    epochs: int,
    seed: int,
) -> tuple[ResidualPolicy, EpochMonitor]:
    variant = next(item for item in candidates(config) if item.name == "smaller")
    config = variant_config(config, variant)
    if label in ("restricted", "restricted_equal"):
        residual = config.models.residual.model_copy(update={"epsilon": 0.5})
        config = config.model_copy(
            update={"models": config.models.model_copy(update={"residual": residual})}
        )
    if label == "restricted_equal":
        anchor = torch.zeros_like(anchor)
    factory = None
    if label == "reduced_features":
        train = subset(train, columns)
        validation = None if validation is None else subset(validation, columns)

        def factory() -> ResidualPolicy:
            return reduced_policy(anchor, config, columns)

    elif label == "cnn":

        def factory() -> ResidualPolicy:
            return cnn_policy(anchor, config)

    alternate = (
        objective(config, label, train_rf)
        if label in ("negative_sharpe", "turnover_penalty")
        else None
    )

    def validate(alloc: torch.Tensor, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        assert val_rf is not None
        realized = simulate(combine(alloc, q), r, config.costs.kappa_bps_primary / 10000)
        return -net_sharpe(realized.net_returns, val_rf, config)

    assert config.training.lambda_ is not None
    return fit_monitored(
        "transformer",
        anchor,
        train,
        validation,
        config,
        lambda_=config.training.lambda_,
        epochs=epochs,
        seed=seed,
        lr=variant.lr,
        weight_decay=variant.decay,
        patience=PATIENCE if validation is not None else None,
        execution=EXECUTION,
        resume_path=checkpoint,
        training_objective=alternate,
        model_factory=factory,
        validation_objective=validate if validation is not None else None,
    )


def allocation_metrics(
    alloc: torch.Tensor, q: torch.Tensor, r: torch.Tensor, rf: torch.Tensor, config: Protocol
) -> dict[str, float]:
    assert config.training.lambda_ is not None
    realized = simulate(combine(alloc, q), r, config.costs.kappa_bps_primary / 10000)
    return {
        "net_sharpe": float(net_sharpe(realized.net_returns, rf, config)),
        "weekly_mv": -float(mean_variance(realized, config.training.lambda_, 0)),
        "turnover": float(realized.turnover.mean()),
        "instability": float(alloc.diff(dim=0).abs().sum(dim=-1).mean()),
    }


def development_folds(
    config: Protocol,
) -> Iterator[tuple[int, CalibrationInputs, list[int], torch.Tensor, torch.Tensor]]:
    assert config.training.lambda_ is not None
    market = development_market(load_snapshot(config.data.snapshot_dir), config)
    columns = [
        i
        for i, name in enumerate(daily_features(market, config).columns)
        if name.endswith(("_mom63", "_mom126", "_vol63"))
    ]
    for year in (2011, 2010, 2012):
        bounds = config.calibration.model_copy(
            update={
                "dev_train_end": config.calibration.dev_train_end.replace(year=year - 1),
                "dev_end": config.calibration.dev_end.replace(year=year),
            }
        )
        fold = config.model_copy(update={"calibration": bounds})
        inputs = prepare_calibration(market, fold, config.training.lambda_)
        yield (
            year,
            inputs,
            columns,
            holding_rf(market, inputs.metadata["train_decisions"], config),
            holding_rf(market, inputs.metadata["validation_decisions"], config),
        )


def trial(
    path: Path,
    label: str,
    seed: int,
    data: CalibrationInputs,
    columns: list[int],
    train_rf: torch.Tensor,
    val_rf: torch.Tensor,
    config: Protocol,
    *,
    time_probe: bool,
) -> dict:
    if path.exists():
        row = json.loads(path.read_text())
        return {key: value for key, value in row.items() if key != "history"}
    started = perf_counter()
    history = []
    restored = None
    probe = None
    checkpoint = path.with_suffix(".pt")
    if label in DETERMINISTIC:
        alloc = ridge_allocations(
            data.train, data.validation, data.b_star, columns, ridge=label == "ridge"
        )
    else:
        args = (
            label,
            data.b_star,
            data.train,
            data.validation,
            columns,
            train_rf,
            val_rf,
            config,
            checkpoint,
        )
        if time_probe:
            probe_path = path.with_suffix(".timing.json")
            if probe_path.exists():
                probe = json.loads(probe_path.read_text())
            elif not checkpoint.exists():
                probe_start = perf_counter()
                fit_policy(*args, epochs=10, seed=seed)
                probe = perf_counter() - probe_start
                write_json(probe_path, probe)
                print(f"{label}: {probe:.2f}s for ten monitored epochs", flush=True)
        model, monitor = fit_policy(*args, epochs=CAP, seed=seed)
        model.eval()
        x = data.validation[0]
        if label == "reduced_features":
            x = x[..., columns]
        with torch.no_grad():
            alloc = forward_chunks(model, x, EXECUTION.chunk_size)
        restored = monitor.best_epoch
        history = [vars(point) for point in monitor.history]
    result = allocation_metrics(alloc, data.validation[1], data.validation[2], val_rf, config)
    if restored is not None and abs(result["net_sharpe"] + history[restored]["val_loss"]) > 1e-12:
        raise ValueError("Restored checkpoint did not reproduce the saved validation score")
    result.update(
        {
            "restored_epoch": restored,
            "trained_epochs": history[-1]["epochs"] if history else None,
            "seconds": perf_counter() - started,
            "ten_epoch_probe_seconds": probe,
        }
    )
    write_json(path, {**result, "history": history})
    checkpoint.unlink(missing_ok=True)
    return result


def compare(rows: dict, candidate: str) -> dict:
    """Apply prespecified threshold routes to paired means across folds."""
    diffs: dict[str, dict[str, float]] = {}
    for year, policies in rows.items():
        base, tested = policies["reference"], policies[candidate]
        diffs[year] = {
            field: mean(row[field] for row in tested.values())
            - mean(row[field] for row in base.values())
            for field in ("net_sharpe", "weekly_mv", "turnover", "instability")
        }
    summary = {
        name: mean(row[name] for row in diffs.values()) for name in next(iter(diffs.values()))
    }
    sh, mv, turnover, stability = (
        summary[k] for k in ("net_sharpe", "weekly_mv", "turnover", "instability")
    )
    routes = {}
    if turnover <= 0.05 and stability <= 0.10:
        if sh >= 0.10 and sum(r["net_sharpe"] > 0 for r in diffs.values()) >= 2 and mv >= -0.0002:
            routes["sharpe"] = sh / 0.10
        if mv >= 0.0001 and sum(r["weekly_mv"] > 0 for r in diffs.values()) >= 2 and sh >= -0.05:
            routes["mean_variance"] = mv / 0.0001
        if (
            turnover <= -0.02
            and sum(r["turnover"] < 0 for r in diffs.values()) >= 2
            and stability <= 0
            and sh >= -0.05
            and mv >= -0.0001
        ):
            routes["turnover"] = -turnover / 0.02
    return {
        "mean_delta": summary,
        "fold_deltas": diffs,
        "qualifying_routes": routes,
        "score": max(routes.values(), default=0.0),
    }


def experiment(root: Path, *, confirm: bool) -> None:
    config = load_protocol()
    design = {**design_fingerprint(config), "plan_sha256": sha256(PLAN.read_bytes()).hexdigest()}
    key = sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:16]
    run = root / key
    run.mkdir(parents=True, exist_ok=True)
    output = run / ("confirmation.json" if confirm else "screening.json")
    if output.exists():
        print(output.read_text())
        return
    policies, seeds, original = POLICIES, (0,), {}
    if confirm:
        previous = json.loads((run / "screening.json").read_text())
        winner = previous["winner"]
        if winner is None:
            print("No candidate qualified for confirmation.")
            return
        policies, seeds, original = ("reference", winner), (1, 2), previous["results"]
    rows, splits = {}, {}
    for year, data, columns, train_rf, val_rf in development_folds(config):
        y = str(year)
        splits[y] = {key: data.metadata[key] for key in ("train_last_exit", "validation_last_exit")}
        splits[y].update(
            {"train_weeks": len(data.train[0]), "validation_weeks": len(data.validation[0])}
        )
        rows[y] = {}
        for label in policies:
            trials = original[y][label].copy() if confirm else {}
            for seed in seeds:
                if label in DETERMINISTIC and seed:
                    continue
                path = run / f"{year}_{label}_{seed}.json"
                trials[str(seed)] = trial(
                    path,
                    label,
                    seed,
                    data,
                    columns,
                    train_rf,
                    val_rf,
                    config,
                    time_probe=year == 2011 and seed == 0,
                )
                print(f"{year} {label} seed {seed}: complete", flush=True)
            rows[y][label] = trials
    comparisons = {name: compare(rows, name) for name in policies[1:]}
    winner = max(
        (name for name in comparisons if comparisons[name]["score"] > 0),
        key=lambda name: comparisons[name]["score"],
        default=None,
    )
    frozen = {}
    if confirm and winner:
        for label in policies:
            frozen[label] = (
                {
                    seed: int(median(rows[y][label][seed]["restored_epoch"] for y in rows))
                    for seed in ("0", "1", "2")
                }
                if label not in DETERMINISTIC
                else {"deterministic": True}
            )
    result = {
        "design": design,
        "splits": splits,
        "results": rows,
        "comparisons": comparisons,
        "winner": winner,
        "frozen_annual_epochs": frozen,
    }
    write_json(output, result)
    print(f"{output}: {winner or 'no candidate qualified'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("results/cache/course_regularisation/expanded")
    )
    parser.add_argument("--confirm", action="store_true")
    options = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        experiment(options.output, confirm=options.confirm)
