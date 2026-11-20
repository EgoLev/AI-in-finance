"""Development diagnostics and mechanical lambda calibration; never consume OOS observations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aatc import ASSETS, SLEEVES
from aatc.config import Protocol
from aatc.data.development import development_market
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.models.static import equal_weight, fit_static, risk_matched_spy_weight
from aatc.portfolio.simulator import combine, simulate
from aatc.schedule import build_schedule, holding_period_returns
from aatc.strategies.sleeves import a_equals_b, ready_schedule, sleeve_tensor


def development_inputs(
    market: MarketData, config: Protocol, weekday: int
) -> tuple[MarketData, pd.DataFrame, torch.Tensor, torch.Tensor]:
    """Cut data to dev end before selecting only decisions with fully observed dev exits."""
    dev = development_market(market, config)
    schedule = ready_schedule(dev, build_schedule(dev.calendar, weekday), config)
    Q = torch.tensor(sleeve_tensor(dev, pd.DatetimeIndex(schedule["decision"]), config))
    R = torch.tensor(holding_period_returns(dev, schedule))
    return dev, schedule, Q, R


def write_lambda_calibration(
    market: MarketData, config: Protocol, output: Path = Path("results/calibration/lambda.json")
) -> dict[str, Any]:
    """Fit the pre-registered lambda grid on dev-only decisions; ties select the larger lambda."""
    _, schedule, Q, R = development_inputs(market, config, config.schedule.primary_weekday)
    table: list[dict[str, Any]] = []
    for lambda_ in config.training.lambda_grid:
        logits = fit_static(Q, R, config, lambda_)
        alloc = logits.softmax(-1).expand(len(R), -1)
        result = simulate(combine(alloc, Q), R, config.costs.kappa_bps_primary / 10000)
        volatility = float(result.net_returns.std(correction=1)) * math.sqrt(
            config.evaluation.annualization
        )
        table.append(
            {
                "lambda": lambda_,
                "volatility": volatility,
                "logits": logits.tolist(),
                "distance_to_target": abs(volatility - config.training.target_vol_annual),
            }
        )
    selected = min(table, key=lambda row: (row["distance_to_target"], -row["lambda"]))
    document = {
        "lambda": selected["lambda"],
        "target_vol_annual": config.training.target_vol_annual,
        "grid": table,
        "dev_end": config.calibration.dev_end.isoformat(),
        "last_exit": schedule["exit"].max().date().isoformat(),
        "periods": len(R),
        "risk_matched_spy_weight": risk_matched_spy_weight(R, selected["volatility"], config),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return document


def write_sleeve_report(
    market: MarketData, config: Protocol, output: Path = Path("results/dev")
) -> pd.DataFrame:
    """Write all five weekday diagnostics using only data and holding exits through dev end."""
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for weekday in config.schedule.robustness_weekdays:
        dev, schedule, Q, R = development_inputs(market, config, weekday)
        kappa = config.costs.kappa_bps_primary / 10000
        irx = align_irx(dev, config).reindex(pd.DatetimeIndex(schedule["decision"])).to_numpy()
        days = (schedule["exit"] - schedule["execution"]).dt.days.to_numpy()
        rf = torch.tensor((1 + irx / 100) ** (days / 365) - 1)
        returns = {}
        policies = {name: Q[:, index] for index, name in enumerate(SLEEVES)}
        policies["EW"] = combine(equal_weight(len(R)), Q)
        for name, weights in policies.items():
            result = simulate(weights, R, kappa)
            net = result.net_returns
            excess = net - rf
            peak = torch.cummax(result.wealth, dim=0).values
            rows.append(
                {
                    "weekday": weekday,
                    "policy": name,
                    "periods": len(R),
                    "annual_return": float(net.mean()) * config.evaluation.annualization,
                    "volatility": float(net.std(correction=1))
                    * math.sqrt(config.evaluation.annualization),
                    "sharpe": float(excess.mean() / excess.std(correction=1))
                    * math.sqrt(config.evaluation.annualization),
                    "max_drawdown": float((1 - result.wealth / peak).max()),
                    "mean_turnover": float(result.turnover.mean()),
                }
            )
            returns[name] = net.numpy()
        pd.DataFrame(returns, index=pd.DatetimeIndex(schedule["decision"])).to_csv(
            output / f"returns_weekday_{weekday}.csv"
        )
        if weekday == config.schedule.primary_weekday:
            pd.DataFrame(returns).corr().to_csv(output / "correlations.csv")
            overlap = np.minimum(Q.numpy()[:, :, None, :], Q.numpy()[:, None, :, :]).sum(-1).mean(0)
            pd.DataFrame(overlap, index=SLEEVES, columns=SLEEVES).to_csv(
                output / "holdings_overlap.csv"
            )
            (output / "diagnostics.json").write_text(
                json.dumps(
                    {
                        "a_equals_b_fraction": float(a_equals_b(Q.numpy()).mean()),
                        "dev_end": config.calibration.dev_end.isoformat(),
                        "last_exit": schedule["exit"].max().date().isoformat(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            fig, axes = plt.subplots(len(SLEEVES), 1, figsize=(12, 8), sharex=True)
            for index, name in enumerate(SLEEVES):
                axes[index].stackplot(schedule["decision"], Q[:, index].T, labels=ASSETS)
                axes[index].set_ylabel(name)
            axes[0].legend(loc="upper left", ncol=len(ASSETS))
            fig.tight_layout()
            fig.savefig(output / "sleeve_weights.png", dpi=150)
            plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(output / "weekday_diagnostics.csv", index=False)
    return table
