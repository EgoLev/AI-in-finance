"""Diagnose A1 concentration and data integrity using tuning data only.

Usage: python scripts/study5_concentration_diagnosis.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5.config import load_config  # noqa: E402
from aatc.study5.folds import alloc_inputs, fit_stats, forecaster_inputs  # noqa: E402
from aatc.study5.inference import bootstrap_indices, ceq_np  # noqa: E402
from aatc.study5.models import Allocator  # noqa: E402
from aatc.study5.panel import build_panel_from_frames, load_inputs  # noqa: E402
from aatc.study5.tasks import _fit_allocator, context, tuning_size  # noqa: E402
from aatc.study5.trainer import predict_weights, select_recipe  # noqa: E402
from aatc.study5.tuning import tuning_units  # noqa: E402
from aatc.study5.units import Unit, UnitStore  # noqa: E402

RUN = ROOT / "results/study5/runs/tuning"
OUTPUT = ROOT / "results/study5/diagnostics/concentration"


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n with ties averaged (NumPy only, no SciPy dependency)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start
        while stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start : stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def top_share(weights: np.ndarray, count: int) -> np.ndarray:
    return np.sort(weights, axis=-1)[:, -count:].sum(axis=-1)


def effective_industries(weights: np.ndarray) -> np.ndarray:
    return 1 / np.square(weights).sum(axis=-1)


def turnover_stats(turnover: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(turnover)),
        "median": float(np.median(turnover)),
        "p90": float(np.percentile(turnover, 90)),
    }


def drawdown(returns: np.ndarray) -> float:
    wealth = np.r_[1.0, np.cumprod(1 + returns)]
    return float(np.max(1 - wealth / np.maximum.accumulate(wealth)))


def independent_accounting(weights: np.ndarray, returns: np.ndarray, kappa: float) -> tuple:
    gross = np.sum(weights * returns, axis=1)
    drift = weights[:-1] * (1 + returns[:-1]) / (1 + gross[:-1, None])
    turnover = np.r_[0.0, np.abs(weights[1:] - drift).sum(axis=1)]
    return (1 - kappa * turnover) * (1 + gross) - 1, turnover


def consecutive_spearman(weights: np.ndarray) -> float:
    ranks = np.apply_along_axis(_average_ranks, 1, weights)
    ranks -= ranks.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(ranks[:-1], axis=1) * np.linalg.norm(ranks[1:], axis=1)
    corr = np.divide(
        (ranks[:-1] * ranks[1:]).sum(axis=1),
        denom,
        out=np.full_like(denom, np.nan),
        where=denom != 0,
    )
    return float(np.nanmean(corr)) if np.isfinite(corr).any() else float("nan")


def paired_ceq(
    a: np.ndarray, b: np.ndarray, indices: np.ndarray, lam: float, annualization: float
) -> dict:
    point = float(ceq_np(a, lam, annualization) - ceq_np(b, lam, annualization))
    delta = ceq_np(a[indices], lam, annualization) - ceq_np(b[indices], lam, annualization)
    se = float(np.std(delta - delta[0], ddof=1))
    ratio = point / se if se else (float(np.copysign(np.inf, point)) if point else float("nan"))
    return {"difference": point, "se": se, "ratio": ratio}


def summary(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }


def concentration(weights: np.ndarray, industries: tuple, years: np.ndarray) -> dict:
    avg = weights.mean(axis=0)
    order = np.argsort(-avg, kind="stable")
    top = weights.argmax(axis=1)
    modal = int(np.bincount(top, minlength=weights.shape[1]).argmax())
    eff = effective_industries(weights)
    shares = {str(k): top_share(weights, k) for k in (1, 3)}
    return {
        "mean_weight_by_industry": dict(zip(industries, avg.tolist(), strict=True)),
        "top_10": [{"industry": industries[i], "mean_weight": float(avg[i])} for i in order[:10]],
        "above_equal_count": int((avg > 1 / weights.shape[1]).sum()),
        "effective_industries": {
            "mean": float(eff.mean()),
            "min": float(eff.min()),
            "max": float(eff.max()),
        },
        "top_shares": {
            k: {
                **summary(v),
                "yearly_mean": {str(y): float(v[years == y].mean()) for y in np.unique(years)},
            }
            for k, v in shares.items()
        },
        "modal_top_industry": industries[modal],
        "modal_top_week_share": float((top == modal).mean()),
        "distinct_top_industries": int(np.unique(top).size),
        "consecutive_spearman_mean": consecutive_spearman(weights),
        "mean_absolute_weight_change": float(np.abs(np.diff(weights, axis=0)).mean()),
        "mean_weekly_l1_change_from_period_mean": float(np.abs(weights - avg).sum(axis=1).mean()),
        "period_mean_l1_from_equal": float(np.abs(avg - 1 / weights.shape[1]).sum()),
    }


def select_a1(config: object, store: UnitStore) -> object:
    sums: dict = defaultdict(list)
    epochs = np.asarray(sorted(config.training.epochs_grid))
    for unit in tuning_units(config, ("A1",)):
        if not store.done(unit):
            raise ValueError(f"missing tuning unit: {unit.unit_id}")
        arrays, meta = store.read(unit)
        if not np.array_equal(arrays["epochs"], epochs):
            raise ValueError(f"unexpected checkpoints: {unit.unit_id}")
        for epoch, value in zip(epochs.tolist(), arrays["validation"].tolist(), strict=True):
            sums[(meta["lr"], meta["weight_decay"], epoch)].append(value)
    return select_recipe({k: sum(v) / len(v) for k, v in sums.items()})[0]


def train(recipe: object, seed: int) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = context(str(ROOT), phase="tuning")
    fold = ctx.folds["tuning"][0]
    fit = _fit_allocator(
        ctx, "A1", fold.train_rows, fold.eval_rows, recipe, seed, [0, recipe.epochs]
    )
    model = Allocator(fit.spec)
    model.load_state_dict(fit.states[recipe.epochs])
    model.eval()
    with torch.no_grad():
        weights = predict_weights(
            fit.spec, fit.states[recipe.epochs], fit.evaluation.x, fit.evaluation.mask
        ).numpy()
        initial = predict_weights(
            fit.spec, fit.states[0], fit.evaluation.x, fit.evaluation.mask
        ).numpy()
        scores = [
            model.scores(batch.x).numpy()[batch.mask.numpy()]
            for batch in (fit.train, fit.evaluation)
        ]
    return {"seed": seed, "weights": weights, "initial": initial, "scores": scores}


def poisoning(config: object, panel: object) -> dict:
    cutoff = pd.Timestamp(year=config.split.tuning.validation_last_year, month=12, day=31)
    frames = tuple(f.loc[f.index <= cutoff].copy() for f in load_inputs(config, ROOT))
    clean = build_panel_from_frames(*frames, config, phase="tuning")
    dates = clean.decision_date
    targets = ("1965-06-25", "1975-06-27", "1982-06-25", "1985-03-29", "1988-09-30")
    fields = ("decision_day", "active", "x_asset", "x_market_raw", "x_macro_raw", "har_raw")
    failures = []
    checked = []
    for target in targets:
        day = dates[np.abs(dates - np.datetime64(target)).argmin()]
        before = dates <= day
        for use_nan in (False, True):
            copies = tuple(f.copy() for f in frames)
            rng = np.random.default_rng(177)
            for i, frame in enumerate(copies):
                future = frame.index > pd.Timestamp(day)
                frame.loc[future, :] = (
                    np.nan
                    if use_nan and i != 1
                    else rng.normal(size=(int(future.sum()), len(frame.columns)))
                )
            try:
                changed = build_panel_from_frames(*copies, config, phase="tuning")
                after = changed.decision_date <= day
                for field in fields:
                    if (
                        getattr(clean, field)[before].tobytes()
                        != getattr(changed, field)[after].tobytes()
                    ):
                        failures.append(f"{day} {'nan' if use_nan else 'noise'} {field}")
            except (ValueError, ArithmeticError) as exc:
                failures.append(f"{day} {'nan' if use_nan else 'noise'}: {exc}")
        checked.append(str(day)[:10])
    # Also verify the separately built clean panel is the panel actually fitted.
    for field in fields:
        if getattr(clean, field).tobytes() != getattr(panel, field).tobytes():
            failures.append(f"context panel differs: {field}")
    return {
        "pass": not failures,
        "reason": "; ".join(failures) if failures else "all pre-cutoff input bytes identical",
        "cutoffs": checked,
    }


def input_names(config: object) -> list[str]:
    return (
        [f"rank_return_{w}d" for w in config.features.return_windows]
        + ["rank_momentum_long"]
        + [f"rank_volatility_{w}d" for w in config.features.volatility_windows]
        + ["market_return", "market_volatility"]
        + list(config.macro.variables)
    )


def standardisation(panel: object, fold: object, config: object) -> dict:
    stats = fit_stats(panel, fold.train_rows)
    train = alloc_inputs(panel, fold.train_rows, stats).numpy()
    val = alloc_inputs(panel, fold.eval_rows, stats).numpy()
    har = forecaster_inputs(panel, fold.train_rows, stats).numpy()
    har_val = forecaster_inputs(panel, fold.eval_rows, stats).numpy()
    asset_n = panel.x_asset.shape[-1]
    har_n = panel.har_raw.shape[-1]
    active = panel.active[fold.train_rows]
    blocks = {
        "asset": train[active, :asset_n],
        "market": train[:, 0, asset_n : asset_n + len(stats.market_sd)],
        "macro": train[:, 0, asset_n + len(stats.market_sd) :],
        "har": har[active, asset_n : asset_n + har_n],
    }
    # Common inputs are zeroed for inactive entries: take any active industry each week.
    first = active.argmax(axis=1)
    common = train[np.arange(len(train)), first, asset_n:]
    blocks["market"] = common[:, : len(stats.market_sd)]
    blocks["macro"] = common[:, len(stats.market_sd) :]
    details = {}
    failures = []
    for name, values in blocks.items():
        mean, sd = values.mean(axis=0), values.std(axis=0)
        raw_sd = getattr(stats, name + "_sd", None)
        constants = [] if raw_sd is None else np.flatnonzero(raw_sd == 0).tolist()
        details[name] = {"mean": mean.tolist(), "std": sd.tolist(), "constant_columns": constants}
        if raw_sd is not None:
            nonconstant = raw_sd != 0
            if np.any(np.abs(mean[nonconstant]) > 1e-9) or np.any(
                np.abs(sd[nonconstant] - 1) > 1e-9
            ):
                failures.append(f"{name} moments")
    if not all(np.isfinite(x).all() for x in (train, val, har, har_val)):
        failures.append("non-finite inputs")
    vmax = np.max(np.abs(val), axis=(0, 1))
    return {
        "pass": not failures,
        "reason": "; ".join(failures) if failures else "training moments and finite inputs pass",
        "blocks": details,
        "validation_max_abs": float(vmax.max()),
        "validation_columns_above_6": {
            name: float(v) for name, v in zip(input_names(config), vmax, strict=True) if v > 6
        },
    }


def correlations(panel: object, fold: object, config: object) -> dict:
    x = alloc_inputs(panel, fold.eval_rows, fit_stats(panel, fold.train_rows)).numpy()
    rows = fold.eval_rows
    mask = panel.active[rows]
    names = input_names(config)
    result = {}
    for label, prior in (("same", False), ("previous", True)):
        valid = mask.copy()
        if prior:
            valid &= (rows[:, None] > 0) & panel.active[np.maximum(rows - 1, 0)]
        target = panel.ret[np.maximum(rows - int(prior), 0)]
        vals = []
        for i, name in enumerate(names):
            a, b = x[:, :, i][valid], target[valid]
            c = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")
            vals.append({"column": name, "correlation": c})
        result[label] = vals
        result[label + "_top_5"] = sorted(
            vals,
            key=lambda v: abs(v["correlation"]) if np.isfinite(v["correlation"]) else -1,
            reverse=True,
        )[:5]
    violations = [
        v
        for label in ("same", "previous")
        for v in result[label]
        if abs(v["correlation"]) > 0.5
        and not (label == "previous" and v["column"] == "rank_return_5d")
    ]
    return {
        "pass": not violations,
        "reason": str(violations)
        if violations
        else "no applicable absolute correlation exceeds 0.5",
        **result,
    }


def performance(returns: np.ndarray, rf: np.ndarray, lam: float, annualization: float) -> dict:
    excess = returns - rf
    return {
        "annual_mean": float(returns.mean() * annualization),
        "annual_volatility": float(returns.std(ddof=1) * np.sqrt(annualization)),
        "sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(annualization)),
        "ceq": float(ceq_np(returns, lam, annualization)),
        "max_drawdown": drawdown(returns),
    }


def json_safe(value: object) -> object:
    """Keep undefined or infinite diagnostics explicit while producing valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    config = load_config(ROOT / "configs/study5.yaml")
    store = UnitStore(RUN)
    recipe = select_a1(config, store)
    trained = Parallel(n_jobs=args.jobs, backend="loky")(
        delayed(train)(recipe, seed) for seed in config.training.tuning_seeds
    )
    ctx = context(str(ROOT), phase="tuning")
    panel, fold = ctx.panel, ctx.folds["tuning"][0]
    mask = panel.active[fold.eval_rows]
    ret = torch.from_numpy(panel.ret[fold.eval_rows])
    kappa, lam, ann = (
        config.loss.kappa_bps / 10000,
        config.loss.lambda_,
        float(config.calendar.annualization),
    )
    paths = {str(row["seed"]): row["weights"] for row in trained}
    paths["ensemble"] = np.mean(np.stack(list(paths.values())), axis=0)
    paths["equal"] = mask / mask.sum(axis=1, keepdims=True)
    sims = {name: ctx.simulator(torch.from_numpy(w), ret, kappa, None) for name, w in paths.items()}
    for row in trained:
        unit = Unit(
            "A1",
            config.split.tuning.validation_first_year,
            tuning_size(recipe.lr, recipe.weight_decay),
            row["seed"],
        )
        stored, _ = store.read(unit)
        index = np.flatnonzero(stored["epochs"] == recipe.epochs).item()
        loss = -float(ceq_np(sims[str(row["seed"])].net_returns.numpy(), lam, ann))
        if not np.isclose(loss, stored["validation"][index], rtol=1e-9, atol=0):
            sys.stdout.write(f"Mismatch: {unit.unit_id}: {loss} != {stored['validation'][index]}\n")
            return 2
    checks = {
        "future_poisoning": poisoning(config, panel),
        "standardisation": standardisation(panel, fold, config),
    }
    weight_errors, accounting_errors, initial_errors = [], [], []
    for name, w in paths.items():
        if name != "equal" and (
            np.any(w < 0) or np.any(w[~mask] != 0) or np.any(np.abs(w.sum(axis=1) - 1) > 1e-12)
        ):
            weight_errors.append(name)
        net, turnover = independent_accounting(w, ret.numpy(), kappa)
        sim = sims[name]
        wealth = sim.wealth.numpy()
        sim_drawdown = float(np.max(1 - wealth / np.maximum.accumulate(wealth)))
        if (
            not np.allclose(net, sim.net_returns.numpy(), atol=1e-9, rtol=0)
            or not np.allclose(turnover, sim.turnover.numpy(), atol=1e-9, rtol=0)
            or abs(float(ceq_np(net, lam, ann) - ceq_np(sim.net_returns.numpy(), lam, ann))) > 1e-9
            or abs(drawdown(net) - sim_drawdown) > 1e-9
        ):
            accounting_errors.append(name)
    for row in trained:
        if np.max(np.abs(row["initial"] - paths["equal"])) > 1e-15:
            initial_errors.append(str(row["seed"]))
    for name, errors in (
        ("weights", weight_errors),
        ("independent_accounting", accounting_errors),
        ("epoch_zero", initial_errors),
    ):
        checks[name] = {
            "pass": not errors,
            "reason": ", ".join(errors) if errors else "all paths pass",
        }
    checks["contemporaneity"] = correlations(panel, fold, config)
    bootstrap = config.inference.bootstrap
    indices = bootstrap_indices(len(ret), bootstrap.draws, bootstrap.mean_block, bootstrap.seed)
    score_stats = {}
    for row in trained:
        score_stats[str(row["seed"])] = {}
        for name, score in zip(("train", "validation"), row["scores"], strict=True):
            score_stats[str(row["seed"])][name] = {
                "min": float(score.min()),
                "max": float(score.max()),
                "p1": float(np.percentile(score, 1)),
                "p99": float(np.percentile(score, 99)),
                "std": float(score.std()),
            }
    rf = panel.rf[fold.eval_rows]
    result = {
        "recipe": asdict(recipe),
        "n_weeks": len(ret),
        "concentration": {
            name: concentration(w, panel.industries, panel.year[fold.eval_rows])
            for name, w in paths.items()
            if name != "equal"
        },
        "turnover": turnover_stats(sims["ensemble"].turnover.numpy()),
        "performance": {
            name: performance(sim.net_returns.numpy(), rf, lam, ann) for name, sim in sims.items()
        },
        "paired_ceq": paired_ceq(
            sims["ensemble"].net_returns.numpy(),
            sims["equal"].net_returns.numpy(),
            indices,
            lam,
            ann,
        ),
        "bootstrap": {
            "draws": bootstrap.draws,
            "mean_block": bootstrap.mean_block,
            "seed": bootstrap.seed,
        },
        "scores": score_stats,
        "largest_weight_exceeds": {
            name: {str(t): float((w.max(axis=1) > t).mean()) for t in (0.5, 0.9)}
            for name, w in paths.items()
            if name != "equal"
        },
        "checks": checks,
    }
    lines = [
        "A1 concentration diagnostic (tuning validation)",
        f"Recipe: {recipe}",
        f"Weeks: {len(ret)}",
        "Portfolio             CEQ       Sharpe     Max drawdown",
    ]
    for name, metrics in result["performance"].items():
        lines.append(
            f"{name:16} {metrics['ceq']:10.6f} {metrics['sharpe']:10.4f} "
            f"{metrics['max_drawdown']:12.4f}"
        )
    lines.append(f"Paired CEQ: {result['paired_ceq']}")
    lines.append(f"Ensemble turnover: {result['turnover']}")
    lines.append(f"Ensemble top industries: {result['concentration']['ensemble']['top_10']}")
    lines.append(f"Largest same-week correlations: {checks['contemporaneity']['same_top_5']}")
    lines.append(
        f"Largest previous-week correlations: {checks['contemporaneity']['previous_top_5']}"
    )
    lines.append(
        "Previous-week trailing 5-day correlation: "
        + str([x for x in checks["contemporaneity"]["previous"] if x["column"] == "rank_return_5d"])
    )
    for name, check in checks.items():
        lines.append(f"{'PASS' if check['pass'] else 'FAIL'} {name}: {check['reason']}")
    table = "\n".join(lines) + "\n"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "concentration.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "concentration.txt").write_text(table, encoding="utf-8")
    sys.stdout.write(table)
    return 0 if all(check["pass"] for check in checks.values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
