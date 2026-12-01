"""Evaluate frozen validation policies at matched dates, costs and frequencies."""

from dataclasses import fields

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import ladder, metrics, tune
from .backtest import BacktestResult


OUTPUTS = ("fold_table.csv", "cost_table.csv", "frequency_table.csv", "loss_curves.png",
           "turnover_concentration.csv", "subperiods.csv", "regime_check.csv", "trials_count.csv")
REGIME_COLUMNS = ["scenario", "weeks", "edge", "edge_bp", "flips_sign", "regime_dependent"]


def _execute(blocks, fee, k=None):
    results = {}
    for fold, policies in blocks.items():
        unique = {id(p): p for p in policies}
        runs = {key: policy.execute(fee, k) for key, policy in unique.items()}
        results[fold] = [runs[id(p)] for p in policies]
    return results


def _combine(blocks):
    """Concatenate already executed blocks separately for each matched seed."""
    return [BacktestResult(**{f.name: np.concatenate([getattr(r, f.name) for r in runs])
                              for f in fields(BacktestResult)})
            for runs in zip(*blocks.values(), strict=True)]


def _median_ce(runs, gamma):
    return float(np.median([metrics.annual_ce(r.net, gamma) for r in runs]))


def _grid_row(all_policies, fee, gamma, k=None):
    row = {}
    for name, blocks in all_policies.items():
        tested = _execute(blocks, fee, k)
        row[name] = np.median([_median_ce(runs, gamma) for runs in tested.values()])
        row[name + "_concatenated"] = _median_ce(_combine(tested), gamma)
    return row


def _write(frame, out, name):
    tmp = out / (name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(out / name)


def _loss_plot(out, folds, curves):
    fig, axes = plt.subplots(1, len(folds), figsize=(4 * len(folds), 3.5), squeeze=False)
    for f, ax in zip(folds, axes[0]):
        ax.set(xlabel="Full-batch update", ylabel="Loss (negative weekly net CE)")
        if f in curves:
            stats, curve = curves[f]
            ax.plot(curve["update"], curve.train_loss, label="Train")
            ax.plot(curve["update"], curve.val_loss, label="Validation")
            best = stats["best_update"]
            ax.scatter(best, curve.loc[curve["update"] == best, "val_loss"], color="black", label="Checkpoint")
            ax.set_title(f"Fold {f}, flagged_dead={stats['flagged_dead']}")
            ax.legend()
        else:
            ax.set_title(f"Fold {f}, 1/N (no training)")
    fig.tight_layout()
    tmp = out / "loss_curves.png.tmp"
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(out / "loss_curves.png")


def _concentration(runs, floor):
    values = pd.DataFrame([dict(mean_turnover=metrics.mean_turnover(r.turnover),
                                effective_n=metrics.effective_n(r.weights),
                                avg_max_weight=metrics.avg_max_weight(r.target_weights),
                                cost_share_of_gross_edge=metrics.cost_share_of_gross_edge(
                                    r.gross, r.cost, b.gross))
                           for r, b in zip(runs, floor, strict=True)])
    return values.median().to_dict()


def regime_table(challenger, champion, years, gamma, removed):
    """Challenger minus champion annual net CE on the concatenated validation series.

    One row for all weeks and one for each removed calendar year (by execution year). The edge is the
    median over matched seeds. A step is regime-dependent if removing a year flips the sign of the edge;
    this only reports, the keep/revert rule is unchanged.
    """
    years = np.asarray(years)
    scenarios = [("all weeks", np.ones(len(years), dtype=bool))] + [
        (f"without {y}", years != y) for y in removed]
    rows = []
    for name, keep in scenarios:
        edge = float(np.median([metrics.annual_ce(a.net[keep], gamma) - metrics.annual_ce(b.net[keep], gamma)
                                for a, b in zip(challenger, champion, strict=True)])) if keep.sum() > 1 else np.nan
        rows.append(dict(scenario=name, weeks=int(keep.sum()), edge=edge, edge_bp=1e4 * edge))
    full = rows[0]["edge"]
    for row in rows:
        row["flips_sign"] = bool(row["edge"] * full < 0)
    for row in rows:
        row["regime_dependent"] = any(r["flips_sign"] for r in rows)
    return pd.DataFrame(rows, columns=REGIME_COLUMNS)


def evaluate_step(step: str, *, dry_run: bool = False, workers: int = 1) -> None:
    """Write all standard outputs of a step (tables, loss curves, regime check) from frozen refits."""
    p = ladder.protocol()
    ev, obj = p["evaluation"], p["objective"]
    fee, gamma = obj["kappa_bp"] / 10000, obj["gamma"]
    selected = ladder.selection(step, dry_run)
    out = ladder.directory(step, dry_run)
    folds = range(len(selected["fold_val_ce"]))
    seeds = [0] if dry_run else p["tuning"]["stage2_seeds"]
    floor = dict(spec={"model.kind": "equal_weight"}, config={})
    base, _ = tune.materialize(floor, folds, seeds, p)
    policies = {"1/N": base}
    curves = {}
    if selected["spec"]["model.kind"] != "equal_weight":
        prior = selected["champion_before"]
        policies["champion"] = (tune.materialize(ladder.selection(prior), folds, seeds, p, workers)[0]
                                if prior and prior != p["ladder"]["order"][0] else base)
        policies["challenger"], curves = tune.materialize(selected, folds, seeds, p, workers)
    runs = {n: _execute(blocks, fee) for n, blocks in policies.items()}
    table = pd.DataFrame({n: [_median_ce(r[f], gamma) for f in folds] for n, r in runs.items()})
    for col, op in (("median", "median"), ("min", "min"), ("max", "max")):
        table.loc[col] = getattr(table.iloc[:len(folds)], op)()
    _write(table.rename_axis("fold").reset_index(), out, "fold_table.csv")
    _write(pd.DataFrame([dict(kappa_bp=bp, **_grid_row(policies, bp / 10000, gamma))
                         for bp in ev["cost_grid_bp"]]), out, "cost_table.csv")
    freq = pd.DataFrame([dict(k=k, **_grid_row(policies, fee, gamma, k)) for k in ev["frequency_grid_weeks"]])
    if selected["spec"].get("strategy.rebalance_weeks") == "tuned":
        # The retrained challenger runs at its selected k; the other k rows are frozen-policy evaluations.
        freq["retrained_challenger_k"] = selected["config"]["rebalance_weeks"]
    _write(freq, out, "frequency_table.csv")
    _loss_plot(out, folds, curves)
    dates = pd.concat([base[f][0].data.weeks.execution for f in folds], ignore_index=True)
    totals = {n: _combine(r) for n, r in runs.items()}
    concentration, subperiods = [], []
    for name, blocks in runs.items():
        for f in folds:
            if not policies[name][f][0].data.weeks.execution.equals(base[f][0].data.weeks.execution):
                raise ValueError("Cannot compare policies with different execution dates")
            concentration.append(dict(policy=name, fold=f, **_concentration(blocks[f], runs["1/N"][f])))
        concentration.append(dict(policy=name, fold="overall", **_concentration(totals[name], totals["1/N"])))
        for period, (start, end) in ev["subperiods"].items():
            mask = dates.between(start, end).to_numpy()
            stats = []
            for r in totals[name]:
                net = r.net[mask]
                stats.append(dict(annual_ce=metrics.annual_ce(net, gamma) if len(net) > 1 else np.nan,
                                  annual_return=metrics.annual_return(net) if len(net) else np.nan,
                                  annual_vol=metrics.annual_vol(net) if len(net) > 1 else np.nan,
                                  turnover=metrics.mean_turnover(r.turnover[mask]) if len(net) else np.nan))
            subperiods.append(dict(policy=name, subperiod=period, weeks=int(mask.sum()),
                                   **pd.DataFrame(stats).median().to_dict()))
    years = dates.dt.year.to_numpy()
    regime = (regime_table(totals["challenger"], totals["champion"], years, gamma, ev["regime_years"])
              if "challenger" in totals else pd.DataFrame(columns=REGIME_COLUMNS))
    _write(regime, out, "regime_check.csv")
    _write(pd.DataFrame(concentration), out, "turnover_concentration.csv")
    _write(pd.DataFrame(subperiods), out, "subperiods.csv")
    _write(pd.DataFrame([{k: selected[k] for k in ("step", "n_configs_step", "n_configs_total")}]),
           out, "trials_count.csv")
