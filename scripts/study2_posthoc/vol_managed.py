"""Post-hoc 2A (D-076): volatility-managed SPY from saved Study 2 variance forecasts.

Post-hoc exploratory (not pre-registered); descriptive, unadjusted; no multiplicity family.
Design fixed before any computation in docs/plans/study2-posthoc.md section 2A (D-076): one rule
only, sigma_hat = sqrt(F * 252 / 5), SPY weight min(1, 0.10 / sigma_hat), remainder SHY, for each
of the saved EWMA, HAR-RV and LSTM five-session SPY variance forecasts. The forecaster is
secondary in Study 2 and never fed a policy there; this file only re-uses its saved forecasts.

No model fitting, no network, no GPU, no sealed data. Accounting is the shared frozen simulator
(aatc.portfolio.simulator.simulate, four assets SPY, IEF, GLD, SHY), metrics are the frozen
path_metrics, paired inference is the frozen bootstrap_pair via the registered evaluation's
contrast helper (scripts/study2_eval/evaluate.py, loaded read-only), and the Moreira-Muir style
regression is the frozen hac_attribution.

Run from any directory:  uv run --frozen python scripts/study2_posthoc/vol_managed.py [--force]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc import ASSETS
from aatc.config import Protocol, load_protocol
from aatc.evaluation.metrics import path_metrics
from aatc.evaluation.posthoc import hac_attribution
from aatc.models.static import passive_weights
from aatc.portfolio.simulator import combine, simulate
from aatc.study2.artifacts import read_arrays

Array = npt.NDArray[np.float64]
LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/study2/posthoc"
TABLES = OUT / "vol_managed_tables"
A1A = ROOT / "results/study2/releases/A1a-D067"
FORECAST = ROOT / "results/study2/runs/forecaster-evaluation"
EVALUATE = ROOT / "scripts/study2_eval/evaluate.py"
LEVELS_A1A = ROOT / "results/study2/evaluation/tables/levels_A1a.csv"

# Fixed by D-076 / docs/plans/study2-posthoc.md section 2A before any computation.
METHODS = ("EWMA", "HAR-RV", "LSTM")
FORECAST_ASSET = "SPY"
TRADING_DAYS = 252
HORIZON = 5
TARGET_VOL = 0.10
HAC_LAG = 8
YEARS = range(2013, 2027)

POSTHOC_LABEL = "Post-hoc exploratory (not pre-registered)"
INFERENCE_LABEL = "descriptive, unadjusted; no multiplicity family"
FORECASTER_NOTE = (
    "The variance forecaster is secondary in Study 2 and never fed a policy there; 2A only "
    "re-uses its saved real-data forecasts after the fact (D-076)."
)
OUTPUT_JSON = OUT / "vol_managed.json"
TABLE_NAMES = ("levels", "contrasts", "hac", "weekly")


# --------------------------------------------------------------------------- pure helpers


def forecasts_at(
    decisions: npt.NDArray[np.datetime64], units: dict[int, dict[str, Any]], method: str
) -> Array:
    """Stored five-session variance forecast dated exactly on each decision date.

    Timing contract: the forecast for decision d is the one stored for date d in the unit of
    d.year (made with information through the close of d, annual cold fit through the previous
    year end). A missing date raises; nothing is filled, interpolated or substituted.
    """
    years = decisions.astype("datetime64[Y]").astype(np.int64) + 1970
    out = np.empty(len(decisions), dtype=np.float64)
    missing: list[str] = []
    for year in np.unique(years):
        rows = np.flatnonzero(years == year)
        unit = units.get(int(year))
        if unit is None:
            missing.extend(str(d)[:10] for d in decisions[rows])
            continue
        dates = np.asarray(unit[f"{FORECAST_ASSET}::dates"], dtype=np.int64)
        values = np.asarray(unit[f"{FORECAST_ASSET}::{method}"], dtype=np.float64)
        if len(np.unique(dates)) != len(dates) or dates.shape != values.shape:
            raise ValueError(f"forecast unit {year} has duplicate or misaligned dates")
        lookup = dict(zip(dates.tolist(), values.tolist(), strict=True))
        for row in rows:
            key = int(decisions[row].astype("datetime64[ns]").astype(np.int64))
            if key in lookup:
                out[row] = lookup[key]
            else:
                missing.append(str(decisions[row])[:10])
    if missing:
        raise LookupError(f"{method}: no stored forecast for decision dates {missing}")
    return out


def managed_weights(forecast: Array) -> tuple[Array, Array]:
    """D-076 rule: sigma_hat = sqrt(F*252/5); w_SPY = min(1, 0.10/sigma_hat); rest SHY.

    Timing contract: row t uses only the forecast for decision t; the weights are executed at
    the next open by the simulator. Non-positive or non-finite forecasts raise (never invented).
    """
    forecast = np.asarray(forecast, dtype=np.float64)
    bad = ~np.isfinite(forecast) | (forecast <= 0)
    if bad.any():
        raise ValueError(
            f"sigma_hat undefined (forecast <= 0 or non-finite) at rows {list(np.flatnonzero(bad))}"
        )
    sigma = np.sqrt(forecast * TRADING_DAYS / HORIZON)
    spy = np.minimum(1.0, TARGET_VOL / sigma)
    weights = np.zeros((len(forecast), len(ASSETS)), dtype=np.float64)
    weights[:, ASSETS.index("SPY")] = spy
    weights[:, ASSETS.index("SHY")] = 1.0 - spy
    return weights, sigma


def run_weights(weights: Array, returns: Array, kappa: float) -> dict[str, Array]:
    """Shared frozen simulator: target weights held execution open -> exit open, 5 bp costs."""
    result = simulate(torch.tensor(weights), torch.tensor(returns), kappa)
    return dict(
        net=result.net_returns.numpy(),
        turnover=result.turnover.numpy(),
        costs=result.costs.numpy(),
        positions=weights,
    )


def spy_weight_stats(weights: Array) -> dict[str, float]:
    """Mean target SPY weight and the share of weeks exactly at the 100% cap (w_SPY == 1)."""
    spy = weights[:, ASSETS.index("SPY")]
    return dict(mean_spy_weight=float(spy.mean()), cap_share=float(np.mean(spy == 1.0)))


def level_row(path: dict[str, Array], rf: Array, config: Protocol, days: float) -> dict[str, Any]:
    """Frozen path_metrics plus the human-added SPY weight descriptors."""
    assert config.training.lambda_ is not None
    stats: dict[str, Any] = path_metrics(
        path["net"],
        rf,
        path["turnover"],
        path["costs"],
        annualization=config.evaluation.annualization,
        lambda_=config.training.lambda_,
        calendar_days=days,
    )
    stats["calendar_days"] = days
    stats.update(spy_weight_stats(path["positions"]))
    return stats


def load_evaluate() -> ModuleType:
    """Load the registered evaluation script read-only to reuse its inference helpers."""
    spec = importlib.util.spec_from_file_location("study2_evaluate", EVALUATE)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/study2_eval/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- main


def main(force: bool = False) -> None:
    os.chdir(ROOT)  # frozen loaders resolve configs/ and data/ relative to the repository
    torch.set_num_threads(1)
    targets = [OUTPUT_JSON] + [TABLES / f"{n}.csv" for n in TABLE_NAMES]
    existing = [str(t) for t in targets if t.exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist (use --force): {existing}")
    ev = load_evaluate()
    ledger = ev.Ledger()
    ledger.use(EVALUATE)
    ledger.use(ROOT / "configs/protocol.yaml")
    config = load_protocol()
    kappa = config.costs.kappa_bps_primary / 10000
    git = ev.git_state()

    release_hashes = ledger.json(A1A / "hashes.json")["sha256"]
    stitched_path = ledger.use(A1A / "stitched.npz", release_hashes["stitched.npz"])
    a1a = read_arrays(ROOT, stitched_path, release_hashes["stitched.npz"])
    decisions, execution, exits, rf = a1a["decision"], a1a["execution"], a1a["exit"], a1a["rf"]
    returns = a1a["anchor::returns"]
    T = len(rf)
    if returns.shape != (T, len(ASSETS)):
        raise ValueError("unexpected A1a returns shape")
    days = float((exits[-1] - execution[0]) / np.timedelta64(1, "D"))

    units: dict[int, dict[str, Any]] = {}
    for year in YEARS:
        record = ledger.json(FORECAST / f"units/{year}/complete.json")
        units[year] = read_arrays(
            ROOT,
            ledger.use(FORECAST / f"units/{year}/arrays.npz", record["arrays_sha256"]),
            record["arrays_sha256"],
        )

    # References through the same simulator.
    refs: dict[str, dict[str, Array]] = {
        "SPY": run_weights(passive_weights(T, "spy").numpy(), returns, kappa),
        "60/40 SPY:IEF": run_weights(passive_weights(T, "60_40").numpy(), returns, kappa),
    }
    anchor_positions = combine(
        torch.tensor(a1a["anchor::allocations"]), torch.tensor(a1a["anchor::sleeves"])
    ).numpy()
    anchor = run_weights(anchor_positions, returns, kappa)
    checks: dict[str, Any] = dict(
        anchor_net_max_abs_diff_vs_saved=ev.max_abs(anchor["net"], a1a["anchor::net"])
    )
    refs["1/N sleeve anchor (A1a)"] = anchor

    managed: dict[str, dict[str, Array]] = {}
    sigma_stats: dict[str, dict[str, float]] = {}
    forecasts: dict[str, Array] = {}
    for method in METHODS:
        forecasts[method] = forecasts_at(decisions, units, method)
        weights, sigma = managed_weights(forecasts[method])
        managed[f"{method}-managed"] = run_weights(weights, returns, kappa)
        sigma_stats[method] = dict(
            min=float(sigma.min()),
            median=float(np.median(sigma)),
            mean=float(sigma.mean()),
            max=float(sigma.max()),
        )

    levels = {name: level_row(path, rf, config, days) for name, path in {**managed, **refs}.items()}
    reference_levels = pd.read_csv(ledger.use(LEVELS_A1A)).set_index("policy")
    for mine, theirs in (
        ("SPY", "passive_spy"),
        ("60/40 SPY:IEF", "passive_60_40"),
        ("1/N sleeve anchor (A1a)", "anchor"),
    ):
        checks[f"{mine} vs levels_A1a.csv {theirs}: max_abs_diff"] = max(
            abs(levels[mine][k] - float(reference_levels.loc[theirs, k]))
            for k in ("sharpe", "ceq", "volatility", "max_drawdown", "mean_turnover", "cagr")
        )
    if max(v for k, v in checks.items() if k.endswith("max_abs_diff")) > 1e-9:
        raise ValueError(f"reference reproduction failed: {checks}")
    if checks["anchor_net_max_abs_diff_vs_saved"] > 1e-12:
        raise ValueError("anchor net path not reproduced by the shared simulator")

    src = (
        "managed: units/<year>/arrays.npz SPY::<method> via shared simulator; references: "
        "passive_weights / anchor allocations via shared simulator; rf from A1a stitched.npz"
    )
    contrasts = {
        f"{m} - {b}": ev.contrast(
            managed[m]["net"],
            refs[b]["net"],
            rf,
            config,
            source=src,
            label=f"{POSTHOC_LABEL}; {INFERENCE_LABEL}",
        )
        for m in managed
        for b in ("SPY", "60/40 SPY:IEF")
    }
    spy_excess = refs["SPY"]["net"] - rf
    hac = {
        m: hac_attribution(path["net"] - rf, spy_excess, HAC_LAG, config.evaluation.annualization)
        for m, path in managed.items()
    }

    payload = dict(
        label=POSTHOC_LABEL,
        inference=INFERENCE_LABEL,
        forecaster_note=FORECASTER_NOTE,
        design="docs/plans/study2-posthoc.md section 2A; docs/study2/DECISIONS.md D-076",
        rule=dict(
            sigma_hat="sqrt(F * 252 / 5), F = stored five-session SPY variance forecast at d",
            spy_weight="min(1, 0.10 / sigma_hat)",
            remainder="SHY",
            other_assets=0,
            target_vol=TARGET_VOL,
            cap=1.0,
            kappa=kappa,
        ),
        sample=dict(
            weeks=T,
            first_decision=str(decisions[0])[:10],
            last_decision=str(decisions[-1])[:10],
            first_execution=str(execution[0])[:10],
            last_exit=str(exits[-1])[:10],
            calendar_days=days,
            assets=list(ASSETS),
        ),
        feasibility=dict(
            decision_dates_without_forecast=[],
            nonpositive_forecasts=0,
            sigma_hat_annualized=sigma_stats,
            note=(
                "Every decision date has a stored forecast in its year's unit; all forecasts "
                "are positive. LSTM forecasts were produced earlier by the forecaster "
                "evaluation (recorded device/dtype in units/<year>/complete.json); this script "
                "only reads them."
            ),
        ),
        levels=levels,
        contrasts=contrasts,
        hac_regression=dict(
            description=(
                "y = managed net - rf on x = SPY net - rf (SPY from the same simulator), "
                f"Newey-West/Bartlett lag {HAC_LAG}, annualization "
                f"{config.evaluation.annualization}; descriptive only"
            ),
            results=hac,
        ),
        checks=checks,
        git=git,
        inputs_sha256=dict(sorted(ledger.hashes.items())),
    )

    level_table = pd.DataFrame([{"portfolio": k, **v} for k, v in levels.items()])
    contrast_table = pd.DataFrame(
        [
            dict(
                contrast=name,
                delta_sharpe=c["delta_sharpe"],
                delta_ceq=c["delta_ceq"],
                block=block,
                block_role=b["block_role"],
                ci95_sharpe_lo=b["ci95_sharpe"][0],
                ci95_sharpe_hi=b["ci95_sharpe"][1],
                ci95_ceq_lo=b["ci95_ceq"][0],
                ci95_ceq_hi=b["ci95_ceq"][1],
                p_centred_sharpe=b["p_centred_sharpe"],
                p_centred_ceq=b["p_centred_ceq"],
            )
            for name, c in contrasts.items()
            for block, b in c["blocks"].items()
        ]
    )
    hac_table = pd.DataFrame([{"portfolio": k, **v} for k, v in hac.items()])
    weekly = pd.DataFrame(
        dict(
            decision=pd.DatetimeIndex(decisions).strftime("%Y-%m-%d"),
            execution=pd.DatetimeIndex(execution).strftime("%Y-%m-%d"),
            exit=pd.DatetimeIndex(exits).strftime("%Y-%m-%d"),
            rf=rf,
        )
    )
    for method in METHODS:
        weekly[f"F_{method}"] = forecasts[method]
        weekly[f"w_SPY_{method}"] = managed[f"{method}-managed"]["positions"][:, 0]
    for name, path in {**managed, **refs}.items():
        weekly[f"net_{name}"] = path["net"]

    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(ev.clean(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, table in zip(
        TABLE_NAMES, (level_table, contrast_table, hac_table, weekly), strict=True
    ):
        table.insert(0, "label", f"{POSTHOC_LABEL}; {INFERENCE_LABEL}")
        table.to_csv(TABLES / f"{name}.csv", index=False, lineterminator="\n")
    LOGGER.info("wrote %s and %d tables", OUTPUT_JSON, len(TABLE_NAMES))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    main(parser.parse_args().force)
