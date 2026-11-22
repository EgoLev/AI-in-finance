"""Predefined cost/weekday/seed robustness and the fixed 2022 descriptive case study."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc import ASSETS, SLEEVES
from aatc.config import Protocol
from aatc.data.snapshot import load_snapshot
from aatc.data.view import MarketData
from aatc.evaluation.metrics import Array, path_metrics
from aatc.evaluation.primary import (
    SuspiciousResultError,
    check_deltas,
    load_run,
    risk_free,
    write_json,
)
from aatc.models.residual import study_models
from aatc.models.static import equal_weight, fit_static, passive_weights
from aatc.portfolio.simulator import combine, simulate
from aatc.walkforward import prepare_fold, prepare_market, read_npz

LOGGER = logging.getLogger(__name__)


def score(
    result: dict[str, Any], rf: Array, data: dict[str, Any], config: Protocol
) -> dict[str, float]:
    """Score realized continuous-path returns over the supplied execution-to-exit span."""
    if config.training.lambda_ is None:
        raise ValueError("lambda not frozen")
    days = float((data["exit"][-1] - data["execution"][0]) / np.timedelta64(1, "D"))
    return path_metrics(
        result["net_returns"],
        rf,
        result["turnover"],
        result["costs"],
        annualization=config.evaluation.annualization,
        lambda_=config.training.lambda_,
        calendar_days=days,
    )


def rescore(positions: Array, R: Array, bps: float) -> dict[str, Any]:
    """Re-price a fixed complete chronological target path; never reset at fold boundaries."""
    result = simulate(torch.tensor(positions), torch.tensor(R), bps / 10000)
    return {
        name: getattr(result, name).numpy()
        for name in ("net_returns", "turnover", "costs", "wealth")
    }


def weekday_paths(
    market: MarketData, config: Protocol, weekday: int, spy_weight: float
) -> tuple[dict[str, Any], dict[str, Array], list[dict[str, Any]]]:
    """Refit only static anchors on exits before Y; generate targets for executions in Y."""
    if config.training.lambda_ is None:
        raise ValueError("lambda not frozen")
    effective = config.model_copy(
        update={"schedule": config.schedule.model_copy(update={"primary_weekday": weekday})}
    )
    prepared = prepare_market(market, effective)
    targets: dict[str, list[Array]] = {}
    parts, records = [], []
    for year in range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1):
        fold = prepare_fold(prepared, effective, year)
        Q, R = fold.test[1:]
        n = len(R)
        anchor = fit_static(fold.train[1], fold.train[2], config, config.training.lambda_).softmax(
            -1
        )
        positions = {
            "static_optimal": combine(anchor.expand(n, -1), Q).numpy(),
            "ew": combine(equal_weight(n), Q).numpy(),
        }
        positions.update({f"sleeve_{s}": Q[:, i].numpy() for i, s in enumerate(SLEEVES)})
        positions.update(
            {
                name: passive_weights(n, name, spy_weight).numpy()
                for name in ("spy", "60_40", "risk_matched")
            }
        )
        for name, value in positions.items():
            targets.setdefault(name, []).append(value)
        parts.append(
            {
                "R": R.numpy(),
                **{
                    key: fold.test_schedule[key].to_numpy(dtype="datetime64[ns]")
                    for key in ("decision", "execution", "exit")
                },
            }
        )
        records.append(
            {
                "weekday": weekday,
                "year": year,
                "train_end": str(fold.train_end.date()),
                "train_last_exit": str(fold.train_schedule.exit.max().date()),
                "train_rows": len(fold.train[0]),
                "test_rows": n,
                **{f"allocation_{s}": float(anchor[i]) for i, s in enumerate(SLEEVES)},
            }
        )
        LOGGER.info("Weekday %d fold %d static anchor complete", weekday, year)
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if not np.array_equal(data["exit"][:-1], data["execution"][1:]):
        raise ValueError("weekday path is not contiguous")
    return data, {name: np.concatenate(values) for name, values in targets.items()}, records


def concentration(
    delta: Array, k: int
) -> tuple[dict[str, float], npt.NDArray[Any], npt.NDArray[Any]]:
    """Describe fixed top/bottom k weeks of a realized paired difference, without dropping them."""
    order = np.argsort(delta, kind="stable")
    bottom, top = order[:k], order[-k:]
    total = float(delta.sum())
    return (
        {
            "total_paired_return_sum": total,
            "top_sum": float(delta[top].sum()),
            "bottom_sum": float(delta[bottom].sum()),
            "top_share": float(delta[top].sum() / total) if total else np.nan,
            "bottom_share": float(delta[bottom].sum() / total) if total else np.nan,
        },
        top,
        bottom,
    )


def heatmap(frame: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 3))
    im = ax.imshow(frame.to_numpy().T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ticks = np.linspace(0, len(frame) - 1, min(8, len(frame)), dtype=int)
    ax.set_xticks(ticks, [str(frame.index[i].date()) for i in ticks], rotation=25, ha="right")
    ax.set_yticks(range(len(frame.columns)), frame.columns)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Target weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_robustness(run_id: str, output: Path = Path("results/final")) -> dict[str, Any]:
    """Evaluate fixed paths; refit only weekday static anchors on purged historical exits."""
    torch.set_num_threads(1)
    primary = json.loads((output / "primary.json").read_text("utf-8"))
    if primary["run_id"] != run_id or not primary["hard_stop_4_passed"]:
        raise ValueError("matching completed primary gate required")
    if (output / "robustness.json").exists() or (output / "BLOCKED.json").exists():
        raise FileExistsError("robustness already archived or research blocked")
    folder = Path("results/runs") / run_id
    config, _, completion, data = load_run(folder)
    positions = read_npz(folder / "stitched/positions.npz")
    rf = risk_free(data, config)
    rows = []
    try:
        for bps in config.costs.kappa_bps_sensitivity:
            group: list[dict[str, Any]] = []
            for name, weights in positions.items():
                group.append(
                    {
                        "bps": bps,
                        "policy": name,
                        **score(rescore(weights, data["R"], bps), rf, data, config),
                    }
                )
            base = next(r["sharpe"] for r in group if r["policy"] == "static_optimal")
            for row in group:
                row["delta_sharpe_vs_static"] = row["sharpe"] - base
            rows.extend(group)
            pd.DataFrame(rows).to_csv(
                output / "cost_sensitivity.csv", index=False, lineterminator="\n"
            )
            check_deltas({r["policy"]: r["delta_sharpe_vs_static"] for r in group})
        # Reuse Friday exactly; no T10 job or Friday static fit is repeated.
        non_neural = (
            "ew",
            "static_optimal",
            "sleeve_A",
            "sleeve_B",
            "sleeve_C",
            "spy",
            "60_40",
            "risk_matched",
        )
        market = load_snapshot(config.data.snapshot_dir)
        spy_weight = json.loads(Path("results/calibration/lambda.json").read_text("utf-8"))[
            "risk_matched_spy_weight"
        ]
        weekday_rows, anchor_rows = [], []
        for weekday in config.schedule.robustness_weekdays:
            if weekday == config.schedule.primary_weekday:
                wd, wp = data, {n: positions[n] for n in non_neural}
                for year in completion["years"]:
                    anchor = json.loads((folder / f"folds/{year}/anchor.json").read_text("utf-8"))[
                        "allocation"
                    ]
                    record = json.loads((folder / f"folds/{year}/complete.json").read_text("utf-8"))
                    anchor_rows.append(
                        {
                            "weekday": weekday,
                            "year": year,
                            **{
                                k: record[k]
                                for k in ("train_end", "train_last_exit", "train_rows", "test_rows")
                            },
                            **{f"allocation_{s}": anchor[i] for i, s in enumerate(SLEEVES)},
                        }
                    )
            else:
                wd, wp, records = weekday_paths(market, config, weekday, spy_weight)
                anchor_rows.extend(records)
            wrf = rf if weekday == config.schedule.primary_weekday else risk_free(wd, config)
            group = [
                {
                    "weekday": weekday,
                    "policy": name,
                    "periods": len(wrf),
                    **score(
                        rescore(weights, wd["R"], config.costs.kappa_bps_primary), wrf, wd, config
                    ),
                }
                for name, weights in wp.items()
            ]
            base = next(r["sharpe"] for r in group if r["policy"] == "static_optimal")
            for row in group:
                row["delta_sharpe_vs_static"] = row["sharpe"] - base
            weekday_rows.extend(group)
            pd.DataFrame(weekday_rows).to_csv(
                output / "weekdays.csv", index=False, lineterminator="\n"
            )
            pd.DataFrame(anchor_rows).to_csv(
                output / "weekday_anchors.csv", index=False, lineterminator="\n"
            )
            pd.DataFrame(
                {
                    "decision": wd["decision"],
                    "execution": wd["execution"],
                    "exit": wd["exit"],
                    **{
                        name: rescore(weights, wd["R"], config.costs.kappa_bps_primary)[
                            "net_returns"
                        ]
                        for name, weights in wp.items()
                    },
                }
            ).to_csv(output / f"weekday_{weekday}_returns.csv", index=False, lineterminator="\n")
            check_deltas({r["policy"]: r["delta_sharpe_vs_static"] for r in group})
    except SuspiciousResultError as error:
        write_json(
            output / "BLOCKED.json",
            {"hard_stop": 4, "stage": "T12", "run_id": run_id, "reason": str(error)},
        )
        raise
    ladder = pd.read_csv(output / "ladder.csv")
    seed_rows = []
    for model in study_models(config):
        members = ladder[ladder.policy.isin([f"{model}_seed_{s}" for s in config.training.seeds])]
        for metric in ("sharpe", "ceq", "cagr", "mean_turnover", "vertex_share"):
            seed_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n": len(members),
                    "min": members[metric].min(),
                    "median": members[metric].median(),
                    "max": members[metric].max(),
                    "std": members[metric].std(ddof=1),
                    "ensemble": ladder.loc[ladder.policy == f"{model}_ensemble", metric].iloc[0],
                }
            )
    pd.DataFrame(seed_rows).to_csv(
        output / "seed_distribution.csv", index=False, lineterminator="\n"
    )
    folds = [read_npz(folder / f"folds/{y}/allocations.npz") for y in completion["years"]]
    allocs = {name: np.concatenate([f[name] for f in folds]) for name in folds[0]}
    dates = pd.DatetimeIndex(data["execution"])
    allocation_rows = [
        {"execution": dates[t], "policy": name, **{s: a[t, i] for i, s in enumerate(SLEEVES)}}
        for name, a in allocs.items()
        for t in range(len(dates))
    ]
    pd.DataFrame(allocation_rows).to_csv(
        output / "allocations.csv", index=False, lineterminator="\n"
    )
    exposure_rows = [
        {"execution": dates[t], "policy": name, **{s: a[t, i] for i, s in enumerate(ASSETS)}}
        for name, a in positions.items()
        for t in range(len(dates))
    ]
    pd.DataFrame(exposure_rows).to_csv(output / "exposures.csv", index=False, lineterminator="\n")
    paths = {name: read_npz(folder / f"stitched/returns/{name}.npz") for name in positions}
    crows: list[dict[str, Any]] = []
    weeks: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    for name, result in paths.items():
        delta = result["net_returns"] - paths["static_optimal"]["net_returns"]
        stats, top, bottom = concentration(delta, config.evaluation.concentration_top_k)
        crows.append({"policy": name, **stats})
        weeks.extend(
            {"policy": name, "group": label, "execution": dates[i], "paired_difference": delta[i]}
            for label, idx in (("top", top), ("bottom", bottom))
            for i in idx
        )
        for year in completion["years"]:
            mask = dates.year == year
            subset = {
                k: v[mask] for k, v in result.items() if k in ("net_returns", "costs", "turnover")
            }
            fold_metrics.append(
                {
                    "year": year,
                    "policy": name,
                    **score(
                        subset, rf[mask], {k: data[k][mask] for k in ("execution", "exit")}, config
                    ),
                }
            )
    pd.DataFrame(crows).to_csv(output / "concentration.csv", index=False, lineterminator="\n")
    pd.DataFrame(weeks).to_csv(output / "concentration_weeks.csv", index=False, lineterminator="\n")
    pd.DataFrame(fold_metrics).to_csv(output / "fold_metrics.csv", index=False, lineterminator="\n")
    for name in ("static_optimal", *(f"{m}_ensemble" for m in study_models(config))):
        frame = pd.DataFrame(allocs[name], index=dates, columns=SLEEVES)
        heatmap(frame, output / f"allocations_{name}.png", f"OOS sleeve targets: {name}")
    case = dates.year == config.evaluation.case_study_year
    case_names = ("transformer_ensemble", "static_optimal", "linear_ensemble")
    case_returns = pd.DataFrame(
        {
            n: paths[n]["net_returns"][case]
            for n in (*case_names, "sleeve_A", "sleeve_B", "sleeve_C")
        },
        index=dates[case],
    )
    case_returns.index.name = "execution"
    case_returns.to_csv(output / "case2022_returns.csv", lineterminator="\n")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for i, names in enumerate((case_names, ("sleeve_A", "sleeve_B", "sleeve_C"))):
        for name in names:
            axes[i].plot(data["exit"][case], (1 + case_returns[name]).cumprod(), label=name)
        axes[i].set_ylabel("Within-2022 net wealth")
        axes[i].legend()
    fig.suptitle("2022 descriptive case; actual costs retain prior portfolio drift")
    fig.tight_layout()
    fig.savefig(output / "case2022_wealth.png", dpi=150)
    plt.close(fig)
    shifts = []
    for name in case_names:
        a = allocs[name][case]
        frame = pd.DataFrame(a, index=dates[case], columns=SLEEVES)
        frame.to_csv(output / f"case2022_allocations_{name}.csv", lineterminator="\n")
        heatmap(frame, output / f"case2022_allocations_{name}.png", f"2022 sleeve targets: {name}")
        exposure = pd.DataFrame(positions[name][case], index=dates[case], columns=ASSETS)
        exposure.to_csv(output / f"case2022_exposures_{name}.csv", lineterminator="\n")
        heatmap(exposure, output / f"case2022_exposures_{name}.png", f"2022 asset targets: {name}")
        change = np.diff(a, axis=0)
        shifts.append(
            {
                "policy": name,
                "weeks": len(a),
                "A_first": float(a[0, 0]),
                "A_last": float(a[-1, 0]),
                "B_first": float(a[0, 1]),
                "B_last": float(a[-1, 1]),
                "B_to_A_move_weeks": int(((change[:, 0] > 0) & (change[:, 1] < 0)).sum()),
                "A_to_B_move_weeks": int(((change[:, 0] < 0) & (change[:, 1] > 0)).sum()),
                "case_net_return": float((1 + paths[name]["net_returns"][case]).prod() - 1),
            }
        )
    pd.DataFrame(shifts).to_csv(output / "case2022_shifts.csv", index=False, lineterminator="\n")
    summary = {
        "run_id": run_id,
        "costs_bps": list(config.costs.kappa_bps_sensitivity),
        "weekdays": list(config.schedule.robustness_weekdays),
        "seed_counts": len(config.training.seeds),
        "primary_friday_reused": True,
        "learned_models_refit": False,
        "weekday_static_fits": (len(config.schedule.robustness_weekdays) - 1)
        * len(completion["years"]),
        "hard_stop_4_passed": True,
        "case_study": shifts,
        "optional_checks_omitted": [
            "neural weekday retraining",
            "universe extension",
            "feature permutation",
            "ex-post volatility-matched placebo",
        ],
        "notes": (
            "All fixed cost levels/weekdays/seeds/folds reported. Concentration shares can exceed "
            "100% or reverse sign when total paired difference is small. "
            "No causal attribution from case study."
        ),
    }
    write_json(output / "robustness.json", summary)
    return summary
