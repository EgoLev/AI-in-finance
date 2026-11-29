"""Read-only numerical verification for the course handover. No model fitting or downloads.

Usage: uv run --locked python scripts/check_course_share.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from reproduce import verify_final

from aatc import ASSETS
from aatc.config import CALENDAR_DAYS_PER_YEAR, IRX_DAYS_PER_YEAR, load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.inference import stationary_indices
from aatc.schedule import build_schedule
from aatc.walkforward import prepare_market

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/final"
COURSE = ROOT / "course/regularisation"
CLOCK = ["decision", "execution", "exit"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, label: str) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=label)


def replay(
    weights: np.ndarray, returns: np.ndarray, kappa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independently replay targets, charging only ETF legs including for cash portfolios."""
    if (weights < -1e-14).any() or weights.shape != returns.shape:
        raise ValueError("Invalid weights")
    close(weights.sum(axis=1), 1, "unit-sum allocations")
    gross = np.sum(weights * returns, axis=1)
    turnover = np.zeros(len(gross))
    for i in range(1, len(gross)):
        drift = weights[i - 1] * (1 + returns[i - 1]) / (1 + gross[i - 1])
        turnover[i] = abs(weights[i, :4] - drift[:4]).sum()
    costs = kappa * turnover
    return (1 + gross) * (1 - costs) - 1, turnover, costs, gross


def metrics(
    net: np.ndarray, rf: np.ndarray, turnover: np.ndarray, costs: np.ndarray, days: int
) -> dict[str, float]:
    excess = net - rf
    wealth = np.r_[1, np.cumprod(1 + net)]
    return {
        "sharpe": float(np.sqrt(52) * excess.mean() / excess.std(ddof=1)),
        "ceq": float(52 * (net.mean() - 0.5 * net.var(ddof=1))),
        "volatility": float(np.sqrt(52) * net.std(ddof=1)),
        "cagr": float(wealth[-1] ** (CALENDAR_DAYS_PER_YEAR / days) - 1),
        "max_drawdown": float((1 - wealth / np.maximum.accumulate(wealth)).max()),
        "mean_turnover": float(turnover.mean()),
        "total_costs": float(costs.sum()),
        "final_wealth": float(wealth[-1]),
    }


def chronology(market, config) -> tuple:
    prepared = prepare_market(market, config)
    for weekday in range(5):
        schedule = build_schedule(market.calendar, weekday).query("evaluable")
        for year, block in schedule.loc[schedule.execution.dt.year >= 2013].groupby(
            schedule.execution.dt.year
        ):
            cutoff = market.calendar[market.calendar.year < year][-1]
            last_exit = schedule.loc[schedule.exit <= cutoff, "exit"].max()
            if not last_exit <= cutoff <= block.decision.iloc[0]:
                raise ValueError(f"Training information unavailable for weekday {weekday}, {year}")
    schedule = prepared.schedule
    reconstructed = np.column_stack(
        [
            [
                (frame.loc[end, "Open"] + frame["Dividends"].loc[start:end].iloc[1:].sum())
                / frame.loc[start, "Open"]
                - 1
                for start, end in schedule[["execution", "exit"]].itertuples(index=False, name=None)
            ]
            for frame in (market.frame(asset) for asset in ASSETS)
        ]
    )
    close(reconstructed, prepared.R.numpy(), "independent open-to-open total returns")

    # Check the original pre-2013 calibration dates without fitting or loading its model outputs.
    dev = read_json(ROOT / "results/calibration/epochs.json")["split"]
    tr = schedule.loc[schedule.exit <= dev["normalizer_train_end"]]
    va = schedule.loc[
        (schedule.exit <= dev["dev_end"]) & (schedule.decision > dev["normalizer_train_end"])
    ]
    for label, frame in (("train", tr), ("validation", va)):
        assert frame.decision.dt.strftime("%Y-%m-%d").tolist() == dev[f"{label}_decisions"]
    complete = prepared.daily.loc[: dev["normalizer_train_end"]].dropna()
    close(complete.mean().to_numpy(), dev["normalizer_mean"], "training-only mean")
    close(
        complete.std(ddof=1).replace(0, 1).to_numpy(), dev["normalizer_std"], "training-only scale"
    )
    return prepared, schedule.set_index("decision")


def rates(market, config, clock: pd.DataFrame) -> np.ndarray:
    rates_known = (
        market.frame(config.data.risk_free_ticker)["Close"].dropna().asof(clock.decision).to_numpy()
    )
    days = (clock.exit - clock.execution).dt.days.to_numpy()
    return (1 + rates_known / 100) ** (days / IRX_DAYS_PER_YEAR) - 1


def verify_paths(market, config, prepared, lookup: pd.DataFrame) -> None:
    historical = pd.read_csv(ARCHIVE / "weekly_returns.csv", parse_dates=CLOCK)
    later = pd.read_csv(COURSE / "results/test_weekly_returns.csv", parse_dates=CLOCK)
    pd.testing.assert_frame_equal(historical[CLOCK], later[CLOCK])
    assert len(historical) == 722
    assert historical.execution.iloc[0] == pd.Timestamp("2013-01-07")
    assert historical.exit.iloc[-1] == pd.Timestamp("2026-11-09")
    assert np.array_equal(historical.exit.to_numpy()[:-1], historical.execution.to_numpy()[1:])
    rows = lookup.index.get_indexer(historical.decision)
    assert (rows >= 0).all()
    np.testing.assert_array_equal(
        lookup.loc[historical.decision, ["execution", "exit"]].to_numpy(),
        historical[["execution", "exit"]].to_numpy(),
    )
    r, q = prepared.R[rows].numpy(), prepared.Q[rows].numpy()
    rf = rates(market, config, historical)
    close(rf, historical.risk_free, "archived decision-dated IRX")
    close(rf, later.risk_free, "course decision-dated IRX")
    days = (historical.exit.iloc[-1] - historical.execution.iloc[0]).days
    kappa = config.costs.kappa_bps_primary / 10000

    exposures = pd.read_csv(ARCHIVE / "exposures.csv", parse_dates=["execution"])
    holdings = pd.read_csv(ARCHIVE / "allocations.csv", parse_dates=["execution"])
    original_metrics = pd.read_csv(ARCHIVE / "ladder.csv").set_index("policy")
    exposures_by_policy = {}
    for policy, group in exposures.groupby("policy"):
        assert group.execution.tolist() == historical.execution.tolist()
        p = group[list(ASSETS)].to_numpy()
        sleeve = holdings.loc[holdings.policy == policy, ["A", "B", "C"]]
        if len(sleeve):
            close(np.einsum("ts,tsa->ta", sleeve.to_numpy(), q), p, policy)
        exposures_by_policy[policy] = p
        net, turnover, costs, _ = replay(p, r, kappa)
        close(net, historical[policy], f"Study 1 {policy}")
        for name, value in metrics(net, rf, turnover, costs, days).items():
            close(value, original_metrics.loc[policy, name], f"Study 1 {policy} {name}")

    course_holdings = pd.read_csv(
        COURSE / "results/test_allocations.csv", parse_dates=["execution"]
    )
    course_metrics = pd.read_csv(COURSE / "results/test_metrics.csv").set_index("policy")
    passive_aliases = {
        "passive_spy": "spy",
        "passive_60_40": "60_40",
        "passive_risk_matched": "risk_matched",
    }
    for policy, group in course_holdings.groupby("policy"):
        assert group.execution.tolist() == later.execution.tolist()
        if policy in passive_aliases:
            p = exposures_by_policy[passive_aliases[policy]]
        else:
            p = np.einsum("ts,tsa->ta", group[["A", "B", "C"]].to_numpy(), q)
        close(p[:, 0], group.spy, policy)
        net, turnover, costs, gross = replay(p, r, kappa)
        close(net, later[policy], f"Course 722-week {policy}")
        row = metrics(net, rf, turnover, costs, days)
        row.update(
            annual_gross_mean=52 * gross.mean(),
            annual_net_mean=52 * net.mean(),
            annual_trading_drag=52 * (gross - net).mean(),
        )
        for name, value in row.items():
            close(value, course_metrics.loc[policy, name], f"Course {policy} {name}")

    # Reproduce the frozen primary paired interval from saved aligned returns.
    primary = read_json(ARCHIVE / "primary.json")
    bootstrap = config.evaluation.bootstrap
    indices = stationary_indices(len(rf), bootstrap.draws, bootstrap.mean_block, bootstrap.seed)

    def estimands(values):
        results = []
        values = np.asarray(values)
        for block in np.array_split(indices, 40):
            net, rates_ = values[block], rf[block]
            excess = net - rates_
            results.extend(
                zip(
                    np.sqrt(52) * excess.mean(axis=1) / excess.std(axis=1, ddof=1),
                    52 * (net.mean(axis=1) - 0.5 * net.var(axis=1, ddof=1)),
                    strict=True,
                )
            )
        return np.asarray(results)

    sampled = estimands(historical.transformer_ensemble) - estimands(historical.static_optimal)
    limits = np.quantile(sampled, [0.025, 0.975], axis=0)
    for i, interval in enumerate(primary["primary_cis"][:2]):
        close(limits[:, i], [interval["lower"], interval["upper"]], "original paired interval")
    print(f"Replayed {exposures.policy.nunique()} Study 1 and {len(course_metrics)} course paths.")


def verify_economic(market, config, prepared, lookup: pd.DataFrame) -> None:
    directory = COURSE / "economic_results"
    weights = pd.read_csv(directory / "weekly_allocations.csv", parse_dates=["decision"])
    published = pd.read_csv(directory / "economic_metrics.csv").set_index(["policy", "year"])
    for (policy, year), group in weights.groupby(["policy", "year"]):
        clock = lookup.loc[group.decision, ["execution", "exit"]].reset_index()
        assert (clock.exit <= pd.Timestamp(f"{year}-12-31")).all()
        assert np.array_equal(clock.exit.to_numpy()[:-1], clock.execution.to_numpy()[1:])
        rows = lookup.index.get_indexer(clock.decision)
        q, r = prepared.Q[rows].numpy(), prepared.R[rows].numpy()
        rf = rates(market, config, clock)
        positions = np.einsum(
            "ts,tsa->ta", group[["momentum", "inverse_volatility", "passive"]].to_numpy(), q
        )
        p, asset_returns = np.column_stack((positions, group.cash)), np.column_stack((r, rf))
        net, turnover, costs, _ = replay(p, asset_returns, config.costs.kappa_bps_primary / 10000)
        close(net, group.net_return, f"Economic {policy} {year}")
        days = (clock.exit.iloc[-1] - clock.execution.iloc[0]).days
        for key, value in metrics(net, rf, turnover, costs, days).items():
            close(value, published.loc[(policy, year), key], f"Economic {policy} {year} {key}")
    assert weights.groupby("policy").decision.nunique().eq(151).all()
    print(f"Replayed {len(published)} economic fold paths on 151 common decisions.")


def verify_provenance() -> None:
    paths = COURSE / "results"
    manifest = read_json(paths / "test_manifest.json")
    assert manifest["selection_sha256"] == digest(paths / "selection.json")
    selected = read_json(paths / "selection.json")
    curves = pd.read_csv(paths / "epoch_losses.csv")
    assert len(curves) == 15015
    assert curves.groupby(["variant", "seed"]).epochs.nunique().eq(1001).all()
    for settings in selected["frozen"].values():
        for seed, expected in settings["epochs"].items():
            rows = curves.loc[
                (curves.variant == settings["variant"]["name"]) & (curves.seed == int(seed))
            ].sort_values("epochs")
            best_value, best_epoch = float("inf"), 0
            for row in rows.itertuples():
                if row.val_loss < best_value:
                    best_value, best_epoch = row.val_loss, row.epochs
                if row.epochs - best_epoch >= selected["patience"]:
                    break
            assert best_epoch == expected
    for folder, plan in (
        ("priority_results", "course-priority-screen"),
        ("expanded_results", "course-expanded-screen"),
        ("economic_results", "course-economic-experiments"),
    ):
        root = COURSE / folder
        obj = read_json(
            root / ("manifest.json" if folder == "economic_results" else "screening.json")
        )
        design = obj.get("design", obj.get("provenance"))
        assert design["plan_sha256"] == digest(ROOT / f"docs/plans/{plan}.md")
        if folder != "economic_results":
            confirm = read_json(root / "confirmation.json")
            assert not confirm["frozen_annual_epochs"]
    economic = read_json(COURSE / "economic_results/manifest.json")
    assert economic["design"]["reference_sha256"] == digest(
        COURSE / "expanded_results/screening.json"
    )
    priority = COURSE / "priority_results"
    assert read_json(priority / "confirmation.json")["stage1_sha256"] == digest(
        priority / "screening.json"
    )
    allocations = read_json(COURSE / "economic_results/reference_allocations.json")
    assert allocations["reference_sha256"] == economic["design"]["reference_sha256"]
    assert allocations["snapshot_manifest_sha256"] == digest(ROOT / "data/snapshot/manifest.json")
    matches = pd.read_csv(COURSE / "economic_results/weekly_allocations.csv")
    matches = matches.loc[matches.policy == "transformer"]
    for year, allocation in allocations["folds"].items():
        assert len(allocation["train"]) == economic["folds"][year]["train_weeks"]
        expected = matches.loc[
            matches.year == int(year), ["momentum", "inverse_volatility", "passive"]
        ]
        close(allocation["validation"], expected, "archived development reference weights")
    print("Verified course plan, selection and reference artifact bindings.")


def main() -> None:
    if not __debug__:
        raise ValueError("Run the verifier without Python's optimized mode.")
    os.chdir(ROOT)
    config = load_protocol(ROOT / "configs/protocol.yaml")
    verify_final()
    market = load_snapshot(ROOT / "data/snapshot")
    prepared, lookup = chronology(market, config)
    verify_paths(market, config, prepared, lookup)
    verify_economic(market, config, prepared, lookup)
    verify_provenance()


if __name__ == "__main__":
    main()
