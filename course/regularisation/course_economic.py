"""Run the three prespecified economic experiments exclusively on development data."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from course_economic_models import (
    REGIMES,
    VAR_FLOOR,
    cash_overlay,
    exposure,
    labels,
    logistic_fit,
    prediction_allocations,
    regime_rule,
    ridge_predict,
    variance_windows,
)
from course_expanded import development_folds, fit_policy
from course_monitor import forward_chunks
from course_regularisation import write_json
from course_resources import design_fingerprint

from aatc.config import Protocol, load_protocol
from aatc.data.development import development_market
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.metrics import path_metrics
from aatc.features.daily import daily_features
from aatc.models.static import equal_weight
from aatc.portfolio.simulator import SimResult, combine, simulate
from aatc.schedule import build_schedule, holding_period_returns
from aatc.walkforward import t10_lock

PLAN = Path("docs/plans/course-economic-experiments.md")
REFERENCE = Path("course/regularisation/expanded_results/screening.json")
REFERENCE_ALLOCATIONS = Path("course/regularisation/economic_results/reference_allocations.json")


def classification_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    positive = y.astype(bool)
    ranks = pd.Series(p).rank().to_numpy()
    n, m = int(positive.sum()), int((~positive).sum())
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "bce": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        "accuracy": float(np.mean((p > 0.5) == positive)),
        "auc": float((ranks[positive].sum() - n * (n + 1) / 2) / (n * m)) if n and m else None,
    }


def regression_metrics(forecast: np.ndarray, realized: np.ndarray) -> dict:
    error = forecast - realized
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "accuracy": float(np.mean((forecast > 0) == (realized > 0))),
    }


def score(
    result: SimResult,
    sleeves: torch.Tensor,
    rf: torch.Tensor,
    config: Protocol,
    days: float,
    invested: np.ndarray,
    ticker_weights: torch.Tensor,
) -> dict:
    assert config.training.lambda_ is not None
    out = path_metrics(
        result.net_returns.numpy(),
        rf.numpy(),
        result.turnover.numpy(),
        result.costs.numpy(),
        annualization=config.evaluation.annualization,
        lambda_=config.training.lambda_,
        calendar_days=days,
    )
    z = sleeves.numpy() * invested[:, None]
    mean_spy, mean_ief, mean_gld, mean_shy = ticker_weights[:, :4].mean(dim=0).tolist()
    return {
        **{key: value for key, value in out.items() if key != "sortino"},
        "annualized_net_mean": float(config.evaluation.annualization * result.net_returns.mean()),
        "momentum_weight": float(z[:, 0].mean()),
        "inverse_vol_weight": float(z[:, 1].mean()),
        "passive_weight": float(z[:, 2].mean()),
        "cash_weight": float((1 - invested).mean()),
        "spy_weight": mean_spy,
        "ief_weight": mean_ief,
        "gld_weight": mean_gld,
        "shy_weight": mean_shy,
        "mean_invested": float(invested.mean()),
    }


def replay_reference(run: Path, year: int, data, rf, vrf, config, columns, expected):
    path = run / f"{year}_transformer.json"
    checkpoint = path.with_suffix(".pt")
    if path.exists():
        saved = json.loads(path.read_text())
        fitted, alloc = (
            torch.tensor(saved[key], dtype=torch.float64) for key in ("train", "validation")
        )
    elif REFERENCE_ALLOCATIONS.exists():
        archive = json.loads(REFERENCE_ALLOCATIONS.read_text())
        expected_snapshot = sha256((Path(config.data.snapshot_dir) / "manifest.json").read_bytes())
        if (
            archive["reference_sha256"] != sha256(REFERENCE.read_bytes()).hexdigest()
            or archive["snapshot_manifest_sha256"] != expected_snapshot.hexdigest()
        ):
            raise ValueError("Archived Transformer allocation provenance differs")
        saved = archive["folds"][str(year)]
        fitted, alloc = (
            torch.tensor(saved[key], dtype=torch.float64) for key in ("train", "validation")
        )
    else:
        epoch = expected["restored_epoch"]
        if epoch:
            model, _ = fit_policy(
                "reference",
                data.b_star,
                data.train,
                None,
                columns,
                rf,
                vrf,
                config,
                checkpoint,
                epoch,
                0,
            )
            model.eval()
            with torch.no_grad():
                alloc = forward_chunks(model, data.validation[0], 64)
                fitted = forward_chunks(model, data.train[0], 64)
        else:
            alloc = data.b_star.softmax(-1).expand(len(vrf), -1)
            fitted = data.b_star.softmax(-1).expand(len(rf), -1)
    if (fitted.shape, alloc.shape) != ((len(rf), 3), (len(vrf), 3)):
        raise ValueError("Transformer allocations do not match the development fold")
    path_returns = simulate(
        combine(alloc, data.validation[1]),
        data.validation[2],
        config.costs.kappa_bps_primary / 10000,
    ).net_returns
    from course_expanded import net_sharpe

    if abs(float(net_sharpe(path_returns, vrf, config)) - expected["net_sharpe"]) > 1e-11:
        raise ValueError("Reference did not reproduce the archived validation checkpoint")
    if not path.exists():
        write_json(path, {"train": fitted.tolist(), "validation": alloc.tolist()})
    checkpoint.unlink(missing_ok=True)
    return fitted, alloc


def predictor(run, year, seed, hidden, x, train_y, vx, val_y) -> tuple[np.ndarray, int]:
    key = f"{year}_{'mlp' if hidden else 'logit'}_{seed}"
    result = run / f"{key}.json"
    if result.exists():
        saved = json.loads(result.read_text())
        return np.asarray(saved["probability"]), saved["epoch"]
    checkpoint = result.with_suffix(".pt")
    p, epoch, history = logistic_fit(
        x, train_y, vx, val_y, hidden=hidden, seed=seed, checkpoint=checkpoint
    )
    write_json(result, {"probability": p.tolist(), "epoch": epoch, "bce_by_epoch": history})
    checkpoint.unlink(missing_ok=True)
    return p, epoch


def study(root: Path) -> None:
    config = load_protocol()
    design = {
        **design_fingerprint(config),
        "plan_sha256": sha256(PLAN.read_bytes()).hexdigest(),
        "reference_sha256": sha256(REFERENCE.read_bytes()).hexdigest(),
    }
    run = root / sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:16]
    manifest = run / "manifest.json"
    if manifest.exists():
        print(manifest.read_text())
        return
    started = perf_counter()
    run.mkdir(parents=True, exist_ok=True)
    ref = json.loads(REFERENCE.read_text())["results"]
    market = development_market(load_snapshot(config.data.snapshot_dir), config)
    daily = daily_features(market, config)
    schedule = build_schedule(market.calendar, config.schedule.primary_weekday)
    schedule = schedule.loc[schedule["evaluable"]].reset_index(drop=True)
    calendar = schedule.set_index("decision")
    asset_history = holding_period_returns(market, schedule)
    kappa = config.costs.kappa_bps_primary / 10000
    annualization = config.evaluation.annualization
    folds, economics, predictive, regimes, vol_quality, weights = {}, [], [], [], [], []
    supplemental = {}
    for year, data, columns, train_rf, val_rf in development_folds(config):
        start = perf_counter()
        torch.set_num_threads(2)
        train_dates = pd.DatetimeIndex(data.metadata["train_decisions"])
        dates = pd.DatetimeIndex(data.metadata["validation_decisions"])
        days = float((calendar.loc[dates[-1], "exit"] - calendar.loc[dates[0], "execution"]).days)
        x, vx = data.train[0][:, -1, columns], data.validation[0][:, -1, columns]
        spread_train, spread = labels(data.train), labels(data.validation)
        y, vy = (spread_train > 0).double(), (spread > 0).double()
        anchor = data.b_star.softmax(-1)
        q, r = data.validation[1:]
        n = len(dates)
        transformer_train, transformer_val = replay_reference(
            run, year, data, train_rf, val_rf, config, columns, ref[str(year)]["reference"]["0"]
        )
        base = {
            "equal": equal_weight(n),
            "static": anchor.expand(n, -1),
            "momentum": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).expand(n, -1),
            "transformer": transformer_val,
        }

        indicators = ["SPY_mom126", "SPY_vol63"]
        rule, summary, state = regime_rule(
            daily.loc[train_dates, indicators].to_numpy(),
            daily.loc[dates, indicators].to_numpy(),
            data.train,
            train_rf,
            anchor,
            config,
        )
        for row in summary:
            regimes.append(
                {
                    "year": year,
                    **row,
                    "validation_weeks": int((state == REGIMES.index(row["regime"])).sum()),
                }
            )

        def record(
            label,
            sleeves,
            result=None,
            invested=None,
            positions=None,
            *,
            q=q,
            r=r,
            n=n,
            year=year,
            val_rf=val_rf,
            days=days,
            dates=dates,
            state=state,
        ):
            if positions is None:
                positions = combine(sleeves, q)
            if invested is None:
                invested = np.ones(n)
            if result is None:
                result = simulate(positions, r, kappa)
            stats = score(result, sleeves, val_rf, config, days, invested, positions)
            economics.append({"year": year, "policy": label, "weeks": n, **stats})
            for i, (day, sleeve_row) in enumerate(zip(dates, sleeves.tolist(), strict=True)):
                weights.append(
                    {
                        "year": year,
                        "decision": day.date().isoformat(),
                        "policy": label,
                        "momentum": invested[i] * sleeve_row[0],
                        "inverse_volatility": invested[i] * sleeve_row[1],
                        "passive": invested[i] * sleeve_row[2],
                        "cash": 1 - invested[i],
                        "regime": REGIMES[state[i]],
                        "net_return": float(result.net_returns[i]),
                    }
                )
            return stats

        for name, a in base.items():
            record(name, a)
        record("regime_rule", rule)

        train_a = {
            "equal": equal_weight(len(train_dates)),
            "static": anchor.expand(len(train_dates), -1),
            "momentum": base["momentum"][0].expand(len(train_dates), -1),
        }
        train_a["transformer"] = transformer_train
        for name, a in base.items():
            risky = combine(a, q)
            tr = combine(train_a[name], data.train[1])
            past, future = variance_windows(
                tr.numpy(),
                train_dates,
                schedule,
                asset_history,
                pd.Timestamp(data.metadata["normalizer_train_end"]),
            )
            val_past, val_future = variance_windows(
                risky.numpy(), dates, schedule, asset_history, pd.Timestamp(f"{year}-12-31")
            )
            known = np.isfinite(future)
            forecast = ridge_predict(
                np.log(np.maximum(past[known], VAR_FLOOR)),
                np.log(np.maximum(future[known], VAR_FLOOR)),
                np.log(np.maximum(val_past, VAR_FLOOR)),
            )
            evaluated = np.isfinite(val_future)
            actual = np.log(np.maximum(val_future[evaluated], VAR_FLOOR))
            trailing_log = np.log(np.maximum(val_past[:, 1], VAR_FLOOR))
            for label, log_variance in (("trailing", trailing_log), ("forecast", forecast)):
                e = exposure(np.exp(log_variance), annualization)
                net, target = cash_overlay(risky, r, val_rf, e, kappa)
                record(f"{name}_10pct_{label}", a, net, e, target)
                vol_quality.append(
                    {
                        "year": year,
                        "base": name,
                        "estimator": label,
                        "training_labels": int(known.sum()),
                        "validation_labels": int(evaluated.sum()),
                        "log_variance_rmse": float(
                            np.square(log_variance[evaluated] - actual).mean() ** 0.5
                        ),
                    }
                )
        baseline = np.full(n, float(y.mean()))
        predictive.append(
            {
                "year": year,
                "model": "prevalence",
                "seed": 0,
                **classification_metrics(baseline, vy.numpy()),
            }
        )
        for name, hidden in (("logistic", False), ("mlp", True)):
            p, epoch = predictor(run, year, 0, hidden, x, y, vx, vy)
            predictive.append(
                {
                    "year": year,
                    "model": name,
                    "seed": 0,
                    "epoch": epoch,
                    **classification_metrics(p, vy.numpy()),
                }
            )
            record(f"{name}_prediction", prediction_allocations(2 * p - 1))
        forecast = ridge_predict(x.numpy(), spread_train.numpy(), vx.numpy())
        for name, estimate in (
            ("training_mean", np.full(n, float(spread_train.mean()))),
            ("ridge_magnitude", forecast),
        ):
            predictive.append(
                {
                    "year": year,
                    "model": name,
                    "seed": 0,
                    **regression_metrics(estimate, spread.numpy()),
                }
            )
        record("ridge_magnitude_prediction", prediction_allocations(np.tanh(forecast / 0.01)))
        supplemental[year] = (x, y, vx, vy, record)
        folds[year] = {
            "train_weeks": len(train_dates),
            "validation_weeks": n,
            "last_validation_exit": data.metadata["validation_last_exit"],
            "seconds": perf_counter() - start,
        }
        print(f"{year}: regime, volatility overlays and prediction screen complete", flush=True)

    pred = pd.DataFrame(predictive)
    pivot = pred.pivot(index="year", columns="model", values="brier")
    diff = pivot["logistic"] - pivot["mlp"]
    econ = pd.DataFrame(economics).pivot(index="year", columns="policy", values="sharpe")
    mlp_gate = bool(
        diff.mean() >= 0.005
        and (diff > 0).sum() >= 2
        and (econ["mlp_prediction"] - econ["logistic_prediction"]).mean() >= -0.05
    )
    counts = pd.DataFrame(regimes).weeks
    regime_gate = bool(
        counts.min() >= 40
        and (econ["regime_rule"] - econ["static"]).mean() >= 0.10
        and ((econ["regime_rule"] - econ["static"]) > 0).sum() >= 2
        and pd.DataFrame(economics)
        .pivot(index="year", columns="policy", values="ceq")
        .eval("regime_rule - static")
        .mean()
        >= -0.0002 * annualization
    )
    if mlp_gate:
        for year, (x, y, vx, vy, recorder) in supplemental.items():
            for seed in (1, 2):
                p, epoch = predictor(run, year, seed, True, x, y, vx, vy)
                predictive.append(
                    {
                        "year": year,
                        "model": "mlp",
                        "seed": seed,
                        "epoch": epoch,
                        **classification_metrics(p, vy.numpy()),
                    }
                )
                recorder(f"mlp_prediction_seed{seed}", prediction_allocations(2 * p - 1))
    for name, data in (
        ("economic_metrics", economics),
        ("predictive_metrics", predictive),
        ("training_regimes", regimes),
        ("volatility_forecast_metrics", vol_quality),
        ("weekly_allocations", weights),
    ):
        pd.DataFrame(data).to_csv(run / f"{name}.csv", index=False)
    result = {
        "design": design,
        "folds": folds,
        "mlp_confirmation": mlp_gate,
        "regime_neural_gate": regime_gate,
        "seconds": perf_counter() - started,
    }
    write_json(manifest, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("results/cache/course_regularisation/economic")
    )
    args = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        study(args.output)
