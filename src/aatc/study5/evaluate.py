"""Evaluation of finished Study 5 runs (PROTOCOL sections 2, 2.1, 9 and 11).

Everything here reads unit outputs and the panel. Nothing is trained, tuned or selected: seeds,
folds and sizes are the ones named by the configuration (R5). Every function is deterministic;
the only randomness is the seeded stationary bootstrap.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from aatc.data.returns import close_to_close
from aatc.data.snapshot import load_snapshot
from aatc.portfolio.simulator import SimResult
from aatc.study5 import har, inference, provenance, trainer
from aatc.study5.bundle import DirectorySource, RunSource, TuningValues
from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze
from aatc.study5.folds import (
    active_mask,
    alloc_inputs,
    allowed_rows,
    direction_labels,
    fit_stats,
    make_folds,
)
from aatc.study5.panel import Panel, build_panel_from_frames, load_inputs
from aatc.study5.simulator import get_simulator
from aatc.study5.tasks import ALLOCATOR_TASKS, variant_spec
from aatc.study5.units import Unit, UnitStore

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
Simulator = Callable[..., SimResult]

BASIS_POINT = 1e-4
FAMILY_M = ("M1", "M2", "M3", "M4", "M5a", "M5b")
A1S_LABEL = "secondary (pre-registered, D-115)"
RUN_NAMES = {
    "test": ("walkforward", "forecaster", "learning_curve"),
    "pretest": ("pretest", "pretest", None),
}
GAP_TASKS = ("A1", "M5a", "M5b")


@dataclass(frozen=True)
class TaskOutputs:
    """Seed-ensembled unit outputs of one task, folds concatenated chronologically."""

    task: str
    years: tuple[int, ...]
    seeds: tuple[int, ...]
    rows: IntArray
    fold_year: IntArray
    weights: Array | None
    h_net: Array | None
    h_har: Array | None
    prob: Array | None
    train_value: dict[int, float]


@dataclass(frozen=True)
class PathArrays:
    """Weekly results of one continuous simulated path."""

    net: Array
    gross: Array
    turnover: Array
    costs: Array


def _ensemble(
    values: Sequence[Array], fn: Callable[[Sequence[torch.Tensor]], torch.Tensor]
) -> Array:
    tensors = [torch.from_numpy(np.array(v, dtype=np.float64)) for v in values]
    return np.asarray(fn(tensors).numpy(), dtype=np.float64)


def _read_unit(
    store: UnitStore, unit: Unit, expected_stamp: tuple[str, str] | None
) -> dict[str, NDArray[Any]]:
    arrays, meta = store.read(unit)
    if expected_stamp is not None:
        provenance.check_unit_stamp(store.run_dir, unit, meta, expected_stamp)
    return arrays


def load_task(
    run_dir: str | Path,
    task: str,
    years: Sequence[int],
    seeds: Sequence[int],
    size: str = "all",
    *,
    expected_stamp: tuple[str, str] | None = None,
) -> TaskOutputs:
    """Read the units of a task and average the seeds (allocators: mean of weights; F1:
    exp of the mean log variance; B2: seed 0 only). Years and seeds are processed in sorted
    order, so the result does not depend on the order of files or arguments.

    When supplied, the expected stamp is checked for each saved unit before use.
    """
    ordered = tuple(sorted(set(int(y) for y in years)))
    used = (0,) if task == "B2" else tuple(sorted(set(int(s) for s in seeds)))
    if not ordered or not used:
        raise ValueError("years and seeds must be nonempty")
    store = UnitStore(Path(run_dir))
    rows_parts: list[IntArray] = []
    year_parts: list[IntArray] = []
    parts: dict[str, list[Array]] = {"weights": [], "h_net": [], "h_har": [], "prob": []}
    train_value: dict[int, float] = {}
    for year in ordered:
        arrays = [_read_unit(store, Unit(task, year, size, seed), expected_stamp) for seed in used]
        rows = np.asarray(arrays[0]["rows"], dtype=np.int64)
        for other in arrays[1:]:
            if not np.array_equal(other["rows"], rows):
                raise ValueError(f"{task} {year}: seeds disagree on the evaluated rows")
        rows_parts.append(rows)
        year_parts.append(np.full(len(rows), year, dtype=np.int64))
        for key in ("weights", "prob"):
            if any((key in a) != (key in arrays[0]) for a in arrays):
                raise ValueError(f"{task} {year}: seeds disagree on {key} availability")
            if key in arrays[0]:
                parts[key].append(_ensemble([a[key] for a in arrays], trainer.ensemble_weights))
        if "h_net" in arrays[0]:
            parts["h_net"].append(
                _ensemble([a["h_net"] for a in arrays], trainer.ensemble_log_variance)
            )
            har_first = arrays[0]["h_har"]
            if any(not np.array_equal(a["h_har"], har_first) for a in arrays[1:]):
                raise ValueError(f"{task} {year}: HAR forecasts differ between seeds")
            parts["h_har"].append(np.asarray(har_first, dtype=np.float64))
        if "train_value" in arrays[0]:
            train_value[year] = float(
                np.mean([np.asarray(a["train_value"]).reshape(-1)[-1] for a in arrays])
            )
    rows_all = np.concatenate(rows_parts)
    if rows_all.size > 1 and not np.all(np.diff(rows_all) > 0):
        raise ValueError("fold rows overlap or are not chronological")
    if parts["prob"] and len(parts["prob"]) != len(ordered):
        raise ValueError(f"{task}: probability arrays missing for some folds")
    stacked = {k: (np.concatenate(v) if v else None) for k, v in parts.items()}
    return TaskOutputs(
        task,
        ordered,
        used,
        rows_all,
        np.concatenate(year_parts),
        stacked["weights"],
        stacked["h_net"],
        stacked["h_har"],
        stacked["prob"],
        train_value,
    )


def kappa_of(config: StudyConfig, bps: float | None = None) -> float:
    """One-way cost per unit turnover in decimal form."""
    return float(config.loss.kappa_bps if bps is None else bps) * BASIS_POINT


def path(
    panel: Panel, weights: Array, rows: IntArray, simulator: Simulator, kappa: float
) -> SimResult:
    """Simulate the concatenated weights ONCE as a continuous path.

    Timing: row r is decided at the close of its decision day and held over its exit window;
    fold boundaries carry the drifted weights and any change of the active set is charged
    as turnover. Inactive industries must have weight exactly 0 and receive return 0.
    """
    w = np.array(weights, dtype=np.float64)
    r = np.asarray(rows, dtype=np.int64)
    if w.shape != (len(r), panel.active.shape[1]) or len(r) == 0:
        raise ValueError("weights must be [len(rows), N]")
    if r.size > 1 and not np.all(np.diff(r) > 0):
        raise ValueError("rows must be strictly increasing")
    active = panel.active[r]
    if np.any(w[~active] != 0):
        raise ValueError("inactive industries must have weight exactly 0")
    ret = np.where(active, panel.ret[r], 0.0)
    return simulator(torch.from_numpy(w), torch.from_numpy(ret), kappa)


def arrays_of(sim: SimResult) -> PathArrays:
    """Convert a simulator result to numpy."""

    def conv(t: torch.Tensor) -> Array:
        return np.asarray(t.detach().numpy(), dtype=np.float64)

    return PathArrays(
        conv(sim.net_returns), conv(sim.gross_returns), conv(sim.turnover), conv(sim.costs)
    )


def b0_weights(panel: Panel, rows: IntArray) -> Array:
    """B0: equal weight over the industries active in each week."""
    active = panel.active[rows]
    return np.asarray(active / active.sum(axis=1, keepdims=True), dtype=np.float64)


def b1_path(panel: Panel, rows: IntArray) -> PathArrays:
    """B1: the French market over the same holding windows, no costs and no trading."""
    net = np.asarray(panel.mkt[rows], dtype=np.float64)
    zero = np.zeros_like(net)
    return PathArrays(net, net.copy(), zero, zero.copy())


def build_paths(
    panel: Panel,
    config: StudyConfig,
    rows: IntArray,
    weights: Mapping[str, Array],
    kappa: float | None = None,
) -> dict[str, PathArrays]:
    """B0, B1 and one path per supplied weight matrix, all net of the same cost."""
    simulator = get_simulator(panel.active.shape[1])
    k = kappa_of(config) if kappa is None else kappa
    result = {"B0": arrays_of(path(panel, b0_weights(panel, rows), rows, simulator, k))}
    result["B1"] = b1_path(panel, rows)
    for name, w in weights.items():
        result[name] = arrays_of(path(panel, w, rows, simulator, k))
    return result


def _lam_ann(config: StudyConfig) -> tuple[float, float]:
    return float(config.loss.lambda_), float(config.calendar.annualization)


def ceq_of(config: StudyConfig, net: Array) -> float:
    """Compute annualized certainty-equivalent return under the configured lambda."""
    lam, ann = _lam_ann(config)
    with np.errstate(all="ignore"):
        return float(inference.ceq_np(net, lam, ann))


def sharpe_of(config: StudyConfig, net: Array, rf: Array) -> float:
    """Compute annualized Sharpe ratio of net returns over the risk-free rate."""
    _, ann = _lam_ann(config)
    with np.errstate(all="ignore"):
        return float(inference.sharpe_np(net, rf, ann))


def bootstrap_for(config: StudyConfig, periods: int) -> IntArray:
    """Common bootstrap indices for H1 and all family M and S comparisons."""
    b = config.inference.bootstrap
    return inference.bootstrap_indices(periods, b.draws, float(b.mean_block), b.seed)


def _interval(config: StudyConfig, draws: Array) -> tuple[float, float]:
    tail = 100.0 * config.inference.alpha / 2
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        raise ValueError("bootstrap draws contain no finite values")
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return float(lo), float(hi)


def h1(
    config: StudyConfig,
    net_a: Array,
    net_b: Array,
    rf: Array,
    indices: IntArray,
    *,
    arms: tuple[str, str] = ("a1", "b0"),
) -> dict[str, Any]:
    """Compare two net paths over the same weeks using H1's paired one-sided bootstrap."""
    lam, ann = _lam_ann(config)
    draws = inference.paired_ceq_delta_draws(net_a, net_b, indices, lam, ann)
    lo, hi = _interval(config, draws)
    with np.errstate(all="ignore"):
        sharpe_draws = inference.sharpe_np(net_a[indices], rf[indices], ann) - inference.sharpe_np(
            net_b[indices], rf[indices], ann
        )
    slo, shi = _interval(config, sharpe_draws)
    return {
        "weeks": len(net_a),
        f"ceq_{arms[0]}": ceq_of(config, net_a),
        f"ceq_{arms[1]}": ceq_of(config, net_b),
        "delta_ceq": ceq_of(config, net_a) - ceq_of(config, net_b),
        "p": inference.percentile_p_le(draws),
        "ci_low": lo,
        "ci_high": hi,
        f"sharpe_{arms[0]}": sharpe_of(config, net_a, rf),
        f"sharpe_{arms[1]}": sharpe_of(config, net_b, rf),
        "delta_sharpe": sharpe_of(config, net_a, rf) - sharpe_of(config, net_b, rf),
        "delta_sharpe_ci_low": slo,
        "delta_sharpe_ci_high": shi,
        "draws": int(draws.size),
        "ceq_draws_dropped": int(np.count_nonzero(~np.isfinite(draws))),
        "sharpe_draws_dropped": int(np.count_nonzero(~np.isfinite(sharpe_draws))),
    }


def weekly_qlike(
    rv: Array, h: Array, active: NDArray[np.bool_], floor: float, *, allow_missing: bool = False
) -> Array:
    """Weekly cross-industry mean QLIKE over the active (and finite) cells; NaN if none.

    Realized variance must be finite and non-negative in every active cell, and no active
    forecast may be negative; zero forecasts and realizations are floored. Non-finite forecasts
    are an error unless ``allow_missing`` is set, which scores only the finite cells.
    """
    if rv.shape != h.shape or rv.shape != active.shape:
        raise ValueError("rv, forecasts and the active mask must have the same shape")
    if np.any(active & ~(np.isfinite(rv) & (rv >= 0))):
        raise ValueError("realized variance must be finite and non-negative in active cells")
    if not allow_missing and np.any(active & ~np.isfinite(h)):
        raise ValueError("non-finite forecast in active cell")
    with np.errstate(invalid="ignore"):
        if np.any(active & np.isfinite(h) & (h < 0)):
            raise ValueError("negative variance forecast in active cell")
    with np.errstate(all="ignore"):
        ratio = np.maximum(rv, floor) / np.maximum(h, floor)
        values = ratio - np.log(ratio) - 1
    use = active & np.isfinite(h) & np.isfinite(values)
    count = use.sum(axis=1)
    total = np.where(use, values, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def ewma_forecast(panel: Panel, config: StudyConfig, rows: IntArray) -> Array:
    """B3 weekly forecast at each decision, from returns timestamped <= the decision day."""
    s2 = har.ewma_variance(panel.daily_returns, config.forecaster.ewma_decay)
    return har.weekly_ewma_forecast(
        s2,
        panel.decision_day[rows],
        config.panel.valid_lookback_days,
        config.forecaster.horizon_trading_days,
    )


def h2(
    panel: Panel,
    config: StudyConfig,
    rows: IntArray,
    h_har: Array,
    h_net: Array,
    indices: IntArray,
) -> dict[str, Any]:
    """H2: DM test of the weekly QLIKE(HAR) - QLIKE(F1), EWMA benchmark and OOS R-squared."""
    floor = config.forecaster.variance_floor
    rv = panel.rv[rows]
    active = panel.active[rows]
    q_har = weekly_qlike(rv, h_har, active, floor)
    q_net = weekly_qlike(rv, h_net, active, floor)
    q_ewma = weekly_qlike(rv, ewma_forecast(panel, config, rows), active, floor, allow_missing=True)
    dm = inference.dm_one_sided(
        q_har - q_net, config.inference.dm_lag, config.inference.untestable_p
    )
    y = np.where(active, np.log(rv), 0.0)
    with np.errstate(all="ignore"):
        e_net = np.where(active, (y - np.log(np.maximum(h_net, floor))) ** 2, 0.0).sum(axis=1)
        e_har = np.where(active, (y - np.log(np.maximum(h_har, floor))) ** 2, 0.0).sum(axis=1)
        draws = 1 - e_net[indices].sum(axis=1) / e_har[indices].sum(axis=1)
    r2 = inference.r2_oos_log_variance(
        np.log(rv[active]),
        np.log(np.maximum(h_net[active], floor)),
        np.log(np.maximum(h_har[active], floor)),
    )
    lo, hi = _interval(config, draws)
    return {
        "weeks": len(q_har),
        "qlike_har": float(np.nanmean(q_har)),
        "qlike_f1": float(np.nanmean(q_net)),
        "qlike_ewma": float(np.nanmean(q_ewma)),
        "dm_mean": dm["mean"],
        "dm_hac_se": dm["hac_se"],
        "dm_t": dm["t"],
        "p": dm["p"],
        "r2_oos_log_variance": r2,
        "r2_ci_low": lo,
        "r2_ci_high": hi,
        "r2_draws_dropped": int(np.count_nonzero(~np.isfinite(draws))),
    }


def training_years(
    panel: Panel, config: StudyConfig, years: Sequence[int], phase: str = "test"
) -> Array:
    """True number of training years per fold and size, ordered like `curve_labels`.

    Columns: `learning_curve.sizes_years` then "all". The year count is the number of
    allowed training rows divided by `learning_curve.weeks_per_year`.
    """
    lc = config.learning_curve
    by_year = {f.year: f for f in make_folds(panel, config, phase)}
    result = np.empty((len(years), len(lc.sizes_years) + 1))
    for i, year in enumerate(years):
        fold = by_year[year]
        first = int(fold.eval_rows[0])
        for j, size in enumerate(lc.sizes_years):
            rows = allowed_rows(
                panel, first, config.split.embargo_trading_days, size * lc.weeks_per_year
            )
            result[i, j] = len(rows) / lc.weeks_per_year
        result[i, -1] = len(fold.train_rows) / lc.weeks_per_year
    return result


def curve_labels(config: StudyConfig) -> list[str]:
    """Return ordered string labels for the configured learning-curve sizes."""
    return [str(s) for s in config.learning_curve.sizes_years] + ["all"]


def _curve_rows(
    year_ids: IntArray, values: Array, years_by_size: Array, labels: Sequence[str], name: str
) -> list[dict[str, Any]]:
    out = []
    for i, year in enumerate(np.unique(year_ids)):
        for j, label in enumerate(labels):
            out.append(
                {
                    "year": int(year),
                    "size": label,
                    "training_years": float(years_by_size[i, j]),
                    name: float(values[j, i]),
                }
            )
    return out


def h3(
    config: StudyConfig,
    year_ids: IntArray,
    nets_by_size: Array,
    b0_net: Array,
    years_by_size: Array,
) -> dict[str, Any]:
    """H3: mean over test years of the OLS slope of dL(Y, s) on log2(training years)."""
    b = config.inference.bootstrap
    lam, ann = _lam_ann(config)
    log2_years = np.log2(years_by_size)
    statistic, draws = inference.learning_curve_bootstrap(
        year_ids, nets_by_size, b0_net, log2_years, b.draws, float(b.mean_block), b.seed, lam, ann
    )
    lo, hi = _interval(config, draws)
    delta = np.empty((nets_by_size.shape[0], len(np.unique(year_ids))))
    slopes = []
    for i, year in enumerate(np.unique(year_ids)):
        mask = year_ids == year
        with np.errstate(all="ignore"):
            delta[:, i] = -inference.ceq_np(nets_by_size[:, mask], lam, ann) + inference.ceq_np(
                b0_net[mask], lam, ann
            )
        slopes.append(inference.yearly_slope(delta[:, i], log2_years[i]))
    return {
        "statistic": float(statistic),
        "p": inference.percentile_p_ge(draws),
        "ci_low": lo,
        "ci_high": hi,
        "draws_dropped": int(np.count_nonzero(~np.isfinite(draws))),
        "years": len(slopes),
        "positive": bool(statistic >= 0),
        "yearly_slopes": {int(y): s for y, s in zip(np.unique(year_ids), slopes, strict=True)},
        "table": _curve_rows(year_ids, delta, years_by_size, curve_labels(config), "dL"),
    }


def h4(
    config: StudyConfig,
    year_ids: IntArray,
    dq_by_size: Array,
    years_by_size: Array,
) -> dict[str, Any]:
    """H4: the H3 slope statistic on weekly dQ = QLIKE(F1_s) - QLIKE(HAR_s) (not in Holm)."""
    slopes, draws, delta = h4_slope_draws(config, year_ids, dq_by_size, years_by_size)
    ids = np.unique(year_ids)
    lo, hi = _interval(config, draws)
    statistic = float(slopes.mean())
    return {
        "statistic": statistic,
        "p": inference.percentile_p_ge(draws),
        "ci_low": lo,
        "ci_high": hi,
        "draws_dropped": int(np.count_nonzero(~np.isfinite(draws))),
        "years": len(ids),
        "positive": bool(statistic >= 0),
        "yearly_slopes": {int(y): float(s) for y, s in zip(ids, slopes, strict=True)},
        "table": _curve_rows(year_ids, delta, years_by_size, curve_labels(config), "dQ"),
    }


def h4_slope_draws(
    config: StudyConfig, year_ids: IntArray, dq_by_size: Array, years_by_size: Array
) -> tuple[Array, Array, Array]:
    """Return H4 yearly slopes, paired bootstrap draws and yearly mean loss differences."""
    b = config.inference.bootstrap
    log2_years = np.log2(years_by_size)
    ids = np.unique(year_ids)
    slopes = np.empty(len(ids))
    boot = np.empty((len(ids), b.draws))
    delta = np.empty((dq_by_size.shape[0], len(ids)))
    for i, year in enumerate(ids):
        d = dq_by_size[:, year_ids == year]
        delta[:, i] = d.mean(axis=1)
        slopes[i] = inference.yearly_slope(delta[:, i], log2_years[i])
        idx = inference.bootstrap_indices(
            d.shape[1], b.draws, float(b.mean_block), b.seed + int(year)
        )
        x = log2_years[i] - log2_years[i].mean()
        boot[i] = x @ d[:, idx].mean(axis=-1) / (x @ x)
    return slopes, boot.mean(axis=0), delta


def _holm_block(
    config: StudyConfig, names: Sequence[str], p: Sequence[float], testable: Sequence[bool]
) -> dict[str, dict[str, Any]]:
    adjusted = inference.holm_with_untestable(p, testable, config.inference.untestable_p)
    alpha = config.inference.alpha
    return {
        n: {
            "p": float(p_raw) if ok else config.inference.untestable_p,
            "p_holm": float(adj),
            "testable": bool(ok),
            "reject": bool(ok and adj < alpha),
        }
        for n, p_raw, adj, ok in zip(names, p, adjusted, testable, strict=True)
    }


def primary_holm(
    config: StudyConfig, p_h1: float, p_h2: float, p_h3: float, excluded: Collection[str]
) -> dict[str, dict[str, Any]]:
    """Holm over H1, H2, H3. Excluded A1 makes H1 and H3 untestable; excluded F1 makes H2."""
    testable = ["A1" not in excluded, "F1" not in excluded, "A1" not in excluded]
    return _holm_block(config, config.inference.holm_family, [p_h1, p_h2, p_h3], testable)


def family_s(
    config: StudyConfig, paths: Mapping[str, PathArrays], rf: Array, indices: IntArray
) -> dict[str, dict[str, Any]]:
    """Apply Holm to both registered comparisons, retaining excluded arms in the family."""
    results: dict[str, dict[str, Any]] = {}
    testable = []
    for name, baseline in zip(config.inference.holm_family_s, ("B0", "A1"), strict=True):
        missing = [arm for arm in ("A1S", baseline) if arm not in paths]
        testable.append(not missing)
        if missing:
            comparison = {
                "p": config.inference.untestable_p,
                "note": f"{', '.join(missing)} excluded",
            }
        else:
            comparison = h1(
                config,
                paths["A1S"].net,
                paths[baseline].net,
                rf,
                indices,
                arms=("a1s", baseline.lower()),
            )
        results[name] = {"arm": A1S_LABEL, "baseline": baseline, **comparison}
    holm = _holm_block(
        config, config.inference.holm_family_s, [r["p"] for r in results.values()], testable
    )
    for name, adjustment in holm.items():
        results[name].update(adjustment)
    return results


FAMILY_L_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("HL1_B0", "L1", "B0"),
    ("HL2_B0", "L2", "B0"),
    ("HL3_B0", "L3", "B0"),
    ("HA1_L1", "A1", "L1"),
    ("HA1_L2", "A1", "L2"),
    ("HA1_L3", "A1", "L3"),
)
LADDER_ORDER: tuple[tuple[str, str], ...] = (
    ("B0", "equal_weight"),
    ("B1", "market"),
    ("B2", "static"),
    ("L1", "linear_ridge"),
    ("L2", "boosted_trees"),
    ("L3", "random_forest"),
    ("A1", "neural_network"),
    ("A1S", "neural_network_shrunk"),
    ("M1", "family_m"),
    ("M2", "family_m"),
    ("M3", "family_m"),
    ("M4", "family_m"),
    ("M5a", "family_m"),
    ("M5b", "family_m"),
)


def family_l_inference(
    config: StudyConfig,
    holm_names: Sequence[str],
    paths: Mapping[str, PathArrays],
    rf: Array,
    indices: IntArray,
) -> dict[str, Any]:
    """Compute the six secondary Family L tests with Holm adjustment within Family L (D-119)."""
    tests: list[dict[str, Any]] = []
    p_raw: list[float] = []
    testable: list[bool] = []
    for name, candidate, baseline in FAMILY_L_COMPARISONS:
        missing = [arm for arm in (candidate, baseline) if arm not in paths]
        ok = not missing
        testable.append(ok)
        if not ok:
            row: dict[str, Any] = {
                "hypothesis": name,
                "candidate": candidate,
                "baseline": baseline,
                "excluded": True,
                "p": config.inference.untestable_p,
                "note": f"{', '.join(missing)} excluded",
            }
            p_raw.append(config.inference.untestable_p)
        else:
            comp = h1(
                config,
                paths[candidate].net,
                paths[baseline].net,
                rf,
                indices,
                arms=(candidate.lower(), baseline.lower()),
            )
            row = {
                "hypothesis": name,
                "candidate": candidate,
                "baseline": baseline,
                "excluded": False,
                **comp,
            }
            p_raw.append(float(comp["p"]))
        tests.append(row)
    holm = _holm_block(config, holm_names, p_raw, testable)
    for row in tests:
        row.update(holm[row["hypothesis"]])
    return {"tests": tests, "holm": holm}


def ladder_summary(summary_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep fixed ladder positions, including empty rows for excluded models."""
    by_path = {str(r["path"]): dict(r) for r in summary_rows}
    metric_keys = dict.fromkeys(key for row in summary_rows for key in row if key != "path")
    ordered: list[dict[str, Any]] = []
    for rank, (path_name, model_class) in enumerate(LADDER_ORDER, 1):
        row = by_path.get(path_name, {"path": path_name, **metric_keys})
        ordered.append(
            {
                "ladder_rank": rank,
                "model_class": model_class,
                "status": "included" if path_name in by_path else "excluded",
                **row,
            }
        )
    return ordered


def _without_rejections(value: Any) -> Any:
    """Pre-test inference is descriptive; suppress confirmatory decision labels."""
    if isinstance(value, dict):
        return {k: _without_rejections(v) for k, v in value.items() if k != "reject"}
    if isinstance(value, list):
        return [_without_rejections(v) for v in value]
    return value


def _metrics(
    config: StudyConfig, net: Array, rf: Array, turnover: Array, costs: Array
) -> dict[str, float]:
    if len(net) < 2:
        keys = ("weeks", "sharpe", "ceq", "mean_turnover", "total_costs", "max_drawdown")
        return {k: (float(len(net)) if k == "weeks" else math.nan) for k in keys}
    wealth = np.concatenate([[1.0], np.cumprod(1 + net)])
    return {
        "weeks": float(len(net)),
        "sharpe": sharpe_of(config, net, rf),
        "ceq": ceq_of(config, net),
        "mean_turnover": float(turnover.mean()),
        "total_costs": float(costs.sum()),
        "max_drawdown": float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
    }


def path_metrics_of(
    config: StudyConfig, p: PathArrays, rf: Array, mask: NDArray[np.bool_] | None = None
) -> dict[str, float]:
    """Sharpe, CEQ, turnover, costs and drawdown of (a sub-selection of) a continuous path."""
    sel = np.ones(len(p.net), dtype=bool) if mask is None else mask
    return _metrics(config, p.net[sel], rf[sel], p.turnover[sel], p.costs[sel])


def secondary(
    panel: Panel,
    config: StudyConfig,
    rows: IntArray,
    weights: Mapping[str, Array],
    simulator: Simulator | None = None,
    *,
    phase: str = "test",
) -> dict[str, list[dict[str, Any]]]:
    """Descriptive tables for B0, B1 and the supplied weights (B2, A1, ...), no tests.

    Years and test subperiods slice the continuous path, including boundary trades.
    Cost sensitivity re-simulates the same weights at other kappas.
    """
    sim = get_simulator(panel.active.shape[1]) if simulator is None else simulator
    rf = panel.rf[rows]
    year = panel.year[rows]
    periods = []
    if phase == "test":
        test = config.split.test
        split_year = (test.first_year + test.last_year + 1) // 2
        periods = [
            (f"{test.first_year}-{split_year - 1}", year < split_year),
            (f"{split_year}-{test.last_year}", year >= split_year),
        ]
    base = build_paths(panel, config, rows, weights)
    equal = b0_weights(panel, rows)
    weight_paths = {"B0": equal, **weights}
    labels = {name: {"path": name} for name in base}
    if "A1S" in labels:
        labels["A1S"]["arm"] = A1S_LABEL
    summary, subperiods, by_year, sensitivity = [], [], [], []
    for name, p in base.items():
        info = labels[name]
        metrics = path_metrics_of(config, p, rf)
        if name in weight_paths:
            metrics["mean_l1_from_equal"] = float(
                np.abs(weight_paths[name] - equal).sum(axis=1).mean()
            )
        summary.append({**info, **metrics})
        for label, mask in periods:
            subperiods.append({**info, "period": label, **path_metrics_of(config, p, rf, mask)})
        for y in np.unique(year):
            by_year.append({**info, "year": int(y), **path_metrics_of(config, p, rf, year == y)})
    for bps in config.loss.kappa_sensitivity_bps:
        k = kappa_of(config, bps)
        for name, w in weight_paths.items():
            p = arrays_of(path(panel, w, rows, sim, k))
            sensitivity.append(
                {**labels[name], "kappa_bps": float(bps), **path_metrics_of(config, p, rf)}
            )
        sensitivity.append(
            {"path": "B1", "kappa_bps": float(bps), **path_metrics_of(config, base["B1"], rf)}
        )
    return {
        "summary": summary,
        "subperiods": subperiods,
        "by_year": by_year,
        "cost_sensitivity": sensitivity,
    }


def regime_states(
    panel: Panel, config: StudyConfig, rows: IntArray, phase: str = "test"
) -> IntArray:
    """M3 state 2 * [dfy > median] + [tms > median] with the fold-fixed training medians."""
    states = np.full(len(rows), -1, dtype=np.int64)
    for fold in make_folds(panel, config, phase):
        sel = np.isin(rows, fold.eval_rows)
        if not sel.any():
            continue
        stats = fit_stats(panel, fold.train_rows)
        macro = panel.x_macro_raw[rows[sel]]
        high_dfy = (macro[:, 1] > stats.median_dfy) & (stats.macro_sd[1] != 0)
        high_tms = (macro[:, 0] > stats.median_tms) & (stats.macro_sd[0] != 0)
        states[sel] = 2 * high_dfy.astype(np.int64) + high_tms.astype(np.int64)
    if np.any(states < 0):
        raise ValueError("rows outside every fold of the phase")
    return states


def _auc(p: Array, y: Array) -> float:
    positives = y > 0.5
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def direction_metrics(
    panel: Panel, rows: IntArray, prob: Array, config: StudyConfig, phase: str = "test"
) -> dict[str, float]:
    """Compare M4 with prevalence fitted on each fold's eligible training labels."""
    active = panel.active[rows]
    if (
        prob.shape != active.shape
        or not np.isfinite(prob[active]).all()
        or np.any((prob[active] < 0) | (prob[active] > 1))
    ):
        raise ValueError("invalid active direction probabilities")
    y = direction_labels(panel, rows).numpy()[active]
    p = prob[active]
    benchmark = np.full(active.shape, np.nan, dtype=np.float64)
    for fold in make_folds(panel, config, phase):
        selected = np.isin(rows, fold.eval_rows)
        if selected.any():
            train_active = panel.active[fold.train_rows]
            train_labels = direction_labels(panel, fold.train_rows).numpy()[train_active]
            if not train_labels.size:
                raise ValueError("prevalence requires eligible training labels")
            benchmark[selected] = float(train_labels.mean())
    if not np.isfinite(benchmark[active]).all():
        raise ValueError("rows outside every fold of the phase")
    base = benchmark[active]
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "brier_prevalence": float(np.mean((base - y) ** 2)),
        "accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
        "accuracy_prevalence": float(np.mean((base > 0.5) == (y > 0.5))),
        "auc": _auc(p, y),
        "auc_prevalence": _auc(base, y),
        "prevalence": float(base.mean()),
    }


def _parse_token(token: str) -> float:
    return float(re.sub(r"(?<=\d)p(?=\d)", ".", token))


def tuning_source(config: StudyConfig, tuning_dir: str | Path, task: str) -> Path:
    """Return the run directory supplying a task's tuning diagnostics."""
    directory = Path(tuning_dir)
    rho = config.training.tuned.A1.rho if task == "A1" else None
    if task in config.training.extension_tasks or (rho is not None and rho > 0):
        return directory.parent / "tuning_ext"
    return directory


def tuning_gap(
    config: StudyConfig, tuning_dir: str | Path, task: str, *, source: RunSource | None = None
) -> dict[str, float] | None:
    """Mean over tuning seeds of validation minus training objective at the frozen epochs.

    Reads the tuning unit of the tuned (lr, weight decay); the size string is matched
    tolerantly (`lr<value>_wd<value>`, a decimal point may be written as `p`).
    """
    directory = Path(tuning_dir)
    reader = source if source is not None else DirectorySource(directory.parent)
    values = reader.tuning_values(config, directory, task)
    return None if values is None else values.gap()


def read_tuning_values(config: StudyConfig, tuning_dir: Path, task: str) -> TuningValues | None:
    """Read the saved selected checkpoint for each seed without selecting or fitting a recipe."""
    recipe = config.training.a1s if task == "A1S" else getattr(config.training.tuned, task)
    if recipe.lr is None or recipe.weight_decay is None or recipe.epochs is None:
        return None
    rho = recipe.rho if task in ("A1", "A1S") else 0.0
    if rho is None:
        return None
    directory = (
        tuning_dir.parent / "tuning_ext"
        if task == "A1S"
        else tuning_source(config, tuning_dir, task)
    )
    unit_task = "A1" if task == "A1S" else task
    store = UnitStore(directory)
    fold = config.split.tuning.validation_first_year
    size = None
    for unit in sorted(store.completed(), key=lambda u: u.size):
        match = re.fullmatch(r"lr(.+?)_wd(.+?)(?:_rho(.+))?", unit.size)
        if unit.task == unit_task and unit.fold == fold and match:
            try:
                lr, wd = _parse_token(match.group(1)), _parse_token(match.group(2))
                unit_rho = _parse_token(match.group(3)) if match.group(3) else 0.0
            except ValueError:
                continue
            if (
                math.isclose(unit_rho, rho, rel_tol=1e-9, abs_tol=1e-15)
                and math.isclose(lr, recipe.lr, rel_tol=1e-9)
                and math.isclose(wd, recipe.weight_decay, rel_tol=1e-9, abs_tol=1e-15)
            ):
                size = unit.size
                break
    if size is None:
        return None
    val, train = [], []
    seeds = tuple(sorted(config.training.tuning_seeds))
    for seed in seeds:
        arrays, _ = store.read(Unit(unit_task, fold, size, seed))
        k = int(np.flatnonzero(arrays["epochs"] == recipe.epochs)[0])
        val.append(float(arrays["validation"][k]))
        train.append(float(arrays["train_value"][k]))
    return TuningValues(directory.name, size, seeds, tuple(val), tuple(train), recipe.epochs)


def family_m(
    panel: Panel,
    config: StudyConfig,
    rows: IntArray,
    paths: Mapping[str, PathArrays],
    outputs: Mapping[str, TaskOutputs],
    excluded: Collection[str],
    indices: IntArray | None = None,
    *,
    phase: str = "test",
    tuning_dir: str | Path | None = None,
    source: RunSource | None = None,
) -> dict[str, Any]:
    """Six paired contrasts Delta_V = CEQ(V) - CEQ(A1) with the bootstrap indices of H1.

    `paths` holds "B0", "A1" and every non-excluded variant. Excluded variants (and all of
    them when A1 is excluded) get p = untestable_p and stay in the Holm family.
    """
    lam, ann = _lam_ann(config)
    idx = bootstrap_for(config, len(rows)) if indices is None else indices
    rf = panel.rf[rows]
    a1_excluded = "A1" in excluded
    names = list(config.inference.holm_family_m)
    p_values: list[float] = []
    testable: list[bool] = []
    details: list[dict[str, Any]] = []
    a1 = None if a1_excluded else paths["A1"]
    b0 = paths["B0"]
    for name in names:
        ok = not a1_excluded and name not in excluded
        row: dict[str, Any] = {"variant": name, "excluded": name in excluded}
        if ok:
            assert a1 is not None
            v = paths[name]
            draws = inference.paired_ceq_delta_draws(v.net, a1.net, idx, lam, ann)
            row.update(
                p=inference.percentile_p_le(draws),
                p_worse=inference.percentile_p_ge(draws),
                delta_ceq_vs_a1=ceq_of(config, v.net) - ceq_of(config, a1.net),
                delta_sharpe_vs_a1=sharpe_of(config, v.net, rf) - sharpe_of(config, a1.net, rf),
                delta_mean_turnover_vs_a1=float(v.turnover.mean() - a1.turnover.mean()),
                delta_total_costs_vs_a1=float(v.costs.sum() - a1.costs.sum()),
            )
        else:
            row.update(p=config.inference.untestable_p, p_worse=math.nan)
        if name in paths:
            v = paths[name]
            row.update(
                mean_turnover=float(v.turnover.mean()),
                total_costs=float(v.costs.sum()),
                sharpe=sharpe_of(config, v.net, rf),
                ceq=ceq_of(config, v.net),
                delta_ceq_vs_b0=ceq_of(config, v.net) - ceq_of(config, b0.net),
                delta_sharpe_vs_b0=sharpe_of(config, v.net, rf) - sharpe_of(config, b0.net, rf),
            )
        p_values.append(float(row["p"]))
        testable.append(ok)
        details.append(row)
    holm = _holm_block(config, names, p_values, testable)
    for row in details:
        row.update(p_holm=holm[row["variant"]]["p_holm"], reject=holm[row["variant"]]["reject"])

    extras: dict[str, Any] = {"m4": "omitted: no probability array stored by the M4 units"}
    if "M3" in paths:
        states = regime_states(panel, config, rows, phase)
        table = []
        for s in range(4):
            mask = states == s
            table.append(
                {
                    "state": s,
                    "weeks": int(mask.sum()),
                    "share": float(mask.mean()),
                    **{
                        f"ceq_{label}": ceq_of(config, p.net[mask])
                        if p is not None and mask.sum() > 1
                        else math.nan
                        for label, p in (("M3", paths["M3"]), ("A1", a1), ("B0", b0))
                    },
                }
            )
        extras["m3_regimes"] = table
    m4 = outputs.get("M4")
    if m4 is not None and m4.prob is not None:
        extras["m4"] = direction_metrics(panel, rows, m4.prob, config, phase)
    if tuning_dir is not None:
        gaps = {}
        for task in GAP_TASKS:
            gap = tuning_gap(config, tuning_dir, task, source=source)
            if gap is not None:
                gaps[task] = gap
        extras["m5_gap"] = gaps
    return {"tests": details, "holm": holm, **extras}


def too_good(
    config: StudyConfig, delta_sharpe: Mapping[str, float], r2_f1: float | None
) -> dict[str, Any]:
    """S5-2: Delta Sharpe over B0 above the threshold (A1, each variant), F1 R-squared above its."""
    sharpe_limit = config.too_good.delta_sharpe_vs_equal_weight
    r2_limit = config.too_good.r2_oos_log_variance_vs_har
    flagged = [n for n, v in delta_sharpe.items() if not np.isfinite(v) or v > sharpe_limit]
    if r2_f1 is not None and (not np.isfinite(r2_f1) or r2_f1 > r2_limit):
        flagged.append("F1")
    flagged.sort()
    return {
        "ok": not flagged,
        "violations": flagged,
        "delta_sharpe_limit": sharpe_limit,
        "r2_limit": r2_limit,
    }


def active_counts_by_year(panel: Panel, config: StudyConfig, phase: str = "test") -> dict[str, Any]:
    """S5-4: expected active count in every week of the phase and no missing holding return."""
    period = config.split.test if phase == "test" else config.split.pretest
    expected = config.data.industry_count
    rows = np.flatnonzero((panel.year >= period.first_year) & (panel.year <= period.last_year))
    counts = panel.active[rows].sum(axis=1)
    missing = np.where(panel.active[rows], panel.missing_count[rows], 0).sum(axis=1)
    bad = (counts != expected) | (missing > 0)
    table = []
    for y in range(period.first_year, period.last_year + 1):
        sel = panel.year[rows] == y
        table.append(
            {
                "year": y,
                "weeks": int(sel.sum()),
                "min_active": int(counts[sel].min()) if sel.any() else None,
                "max_active": int(counts[sel].max()) if sel.any() else None,
                "missing_holding_returns": int(missing[sel].sum()),
                "bad_weeks": int(bad[sel].sum()),
            }
        )
    return {"ok": bool(not bad.any() and rows.size > 0), "expected": expected, "table": table}


def _eval_rows(panel: Panel, config: StudyConfig, phase: str) -> tuple[tuple[int, ...], IntArray]:
    folds = make_folds(panel, config, phase)
    return (
        tuple(f.year for f in folds),
        np.concatenate([f.eval_rows for f in folds]).astype(np.int64),
    )


def _require_rows(out: TaskOutputs, rows: IntArray) -> None:
    if not np.array_equal(out.rows, rows):
        raise ValueError(f"{out.task}: evaluated rows differ from the folds of the phase")


def _w(out: TaskOutputs) -> Array:
    assert out.weights is not None
    return out.weights


def pretest_check(root: str | Path = ".") -> dict[str, Any]:
    """Check only the finished pretest folds, including verified input hashes (S5-2--4)."""
    from aatc.study5.tables import load_excluded

    base = Path(root)
    lock = verify_freeze(
        base / "configs/study5.yaml", base / "docs/study5/PROTOCOL.md", base / "configs/study5.lock"
    )
    result: dict[str, Any] = {
        "passed": False,
        "hard_stops": [],
        "config_hash": str(lock["config_sha256"]),
        "protocol_hash": str(lock["protocol_sha256"]),
    }
    config = load_config(base / "configs/study5.yaml")
    require_frozen(config)
    try:
        panel = build_panel_from_frames(*load_inputs(config, base), config, phase="pretest")
    except (ValueError, OSError) as error:
        result["hard_stops"].append(f"S5-3/S5-4 data verification failed: {error}")
        return result
    runs = base / "results/study5/runs"
    l_lock = None
    l_config = None
    from aatc.study5 import provenance
    from aatc.study5.family_l import seeds_for_family_l
    from aatc.study5.family_l_config import (
        FAMILY_L_CONFIG_PATH,
        FAMILY_L_LOCK_PATH,
        FAMILY_L_PROTOCOL_PATH,
        combined_lock_sha256,
        family_l_lock_sha256,
        load_family_l_config,
        require_family_l_frozen,
        verify_family_l_freeze,
    )

    core_lock_sha = provenance.lock_sha256(base) if (base / "configs/study5.lock").exists() else ""
    if core_lock_sha:
        result["core_lock_sha256"] = core_lock_sha
        result["lock_sha256"] = core_lock_sha
    if (base / FAMILY_L_LOCK_PATH).exists() and (base / FAMILY_L_CONFIG_PATH).exists():
        l_lock = verify_family_l_freeze(
            base / FAMILY_L_CONFIG_PATH,
            base / FAMILY_L_PROTOCOL_PATH,
            base / FAMILY_L_LOCK_PATH,
        )
        l_config = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
        require_family_l_frozen(l_config)
        l_lock_sha = family_l_lock_sha256(base)
        comb_sha = combined_lock_sha256(base) if core_lock_sha else l_lock_sha
        result["family_l_config_hash"] = str(l_lock["config_sha256"])
        result["family_l_protocol_hash"] = str(l_lock["protocol_sha256"])
        result["family_l_lock_sha256"] = l_lock_sha
        result["combined_lock_sha256"] = comb_sha
        result["lock_sha256"] = comb_sha
    excluded = (
        load_excluded(runs, lock, l_lock=l_lock)
        if l_lock is not None
        else load_excluded(runs, lock)
    )
    from aatc.study5 import runs as runs_mod

    plan = runs_mod.pretest_units(config, excluded, l_config=l_config)
    if not runs_mod._plan_complete(runs / "pretest", plan, config.data.industry_count):
        result["hard_stops"].append("pretest is not complete and error-free")
        return result
    if core_lock_sha:
        try:
            result.update(
                runs_mod.validate_pretest_provenance(
                    base,
                    runs / "pretest",
                    plan,
                    config,
                    lock,
                    l_lock,
                )
            )
        except ValueError as error:
            result["hard_stops"].append(f"provenance: {error}")
            return result
    years, rows = _eval_rows(panel, config, "pretest")
    counts = active_counts_by_year(panel, config, "pretest")
    if not counts["ok"]:
        result["hard_stops"].append("S5-4: active industry counts or missing holding returns")
    weights = {}
    for task in ALLOCATOR_TASKS:
        if task not in excluded:
            out = load_task(runs / "pretest", task, years, config.training.ensemble_seeds)
            _require_rows(out, rows)
            weights[task] = _w(out)
    if l_config is not None:
        for l_task in l_config.tasks:
            if l_task not in excluded:
                out = load_task(
                    runs / "pretest",
                    l_task,
                    years,
                    seeds_for_family_l(l_config, l_task, tuning=False),
                )
                _require_rows(out, rows)
                weights[l_task] = _w(out)
    paths = build_paths(panel, config, rows, weights)
    rf = panel.rf[rows]
    delta = {
        name: sharpe_of(config, value.net, rf) - sharpe_of(config, paths["B0"].net, rf)
        for name, value in paths.items()
        if name in weights
    }
    r2 = None
    if "F1" not in excluded:
        out = load_task(runs / "pretest", "F1", years, config.training.ensemble_seeds)
        _require_rows(out, rows)
        if out.h_net is None or out.h_har is None:
            raise ValueError("F1 forecasts missing")
        active = panel.active[rows]
        floor = config.forecaster.variance_floor
        r2 = inference.r2_oos_log_variance(
            np.log(panel.rv[rows][active]),
            np.log(np.maximum(out.h_net[active], floor)),
            np.log(np.maximum(out.h_har[active], floor)),
        )
    check = too_good(config, delta, r2)
    if not check["ok"]:
        result["hard_stops"].append(f"S5-2: too-good results: {', '.join(check['violations'])}")
    result["passed"] = not result["hard_stops"]
    return result


def etf_continuity(
    config: StudyConfig,
    industry_panel: Panel,
    etf_panel: Panel,
    run_dir: str | Path = "results/study5/runs/walkforward",
    *,
    expected_stamp: tuple[str, str] | None = None,
    source: RunSource | None = None,
) -> list[dict[str, Any]]:
    """Score ETF decision closes with each year's saved industry model and training moments.

    The protocol does not specify a separate ETF normalizer: use the exact embargoed
    industry-fold training moments, with French market and macro inputs on ETF dates.
    Require all four ETFs active; never train or fit statistics on ETF outcomes.
    """
    directory = Path(run_dir)
    reader = source if source is not None else DirectorySource(directory.parent)
    weights, all_rows = [], []
    covered = []
    for fold in make_folds(industry_panel, config, "test"):
        if not config.etf_check.first_year <= fold.year <= config.etf_check.last_year:
            continue
        rows = np.flatnonzero(etf_panel.year == fold.year).astype(np.int64)
        if not rows.size or not etf_panel.active[rows].all():
            raise ValueError(f"ETF continuity has missing or inactive rows in {fold.year}")
        if np.any(etf_panel.missing_count[rows] != 0):
            raise ValueError(f"ETF continuity has missing holding returns in {fold.year}")
        covered.append(fold.year)
        stats = fit_stats(industry_panel, fold.train_rows)
        x = alloc_inputs(etf_panel, rows, stats)
        spec = variant_spec(config, "A1", x.shape[-1])
        predictions = []
        for seed in config.training.ensemble_seeds:
            arrays = reader.a1_state(directory.name, fold.year, seed, expected_stamp=expected_stamp)
            state = {key[7:]: torch.from_numpy(value) for key, value in arrays.items()}
            if not state:
                raise ValueError(f"A1 {fold.year} seed {seed}: saved state missing")
            predictions.append(
                trainer.predict_weights(spec, state, x, active_mask(etf_panel, rows))
            )
        weights.append(trainer.ensemble_weights(predictions).numpy())
        all_rows.append(rows)
    if covered != list(range(config.etf_check.first_year, config.etf_check.last_year + 1)):
        raise ValueError("ETF continuity is missing configured test folds")
    rows = np.concatenate(all_rows)
    if etf_panel.industries != tuple(config.etf_check.assets):
        raise ValueError("ETF panel assets do not match configuration")
    sixty = np.zeros((len(rows), len(etf_panel.industries)), dtype=np.float64)
    sixty[:, etf_panel.industries.index("SPY")] = 0.6
    sixty[:, etf_panel.industries.index("IEF")] = 0.4
    paths = build_paths(etf_panel, config, rows, {"A1": np.concatenate(weights), "60/40": sixty})
    return [
        {
            "label": "continuity check, period previously observed",
            "model": name,
            **path_metrics_of(config, paths[name], etf_panel.rf[rows]),
        }
        for name in ("A1", "B0", "60/40")
    ]


def run_etf_continuity(
    root: str | Path,
    config: StudyConfig,
    industry_panel: Panel,
    *,
    expected_stamp: tuple[str, str] | None = None,
    source: RunSource | None = None,
) -> list[dict[str, Any]]:
    """Build hash-verified ETF returns and evaluate saved test-year models without training."""
    base = Path(root)
    snapshot = load_snapshot(base / config.data.etf_snapshot)
    daily = pd.DataFrame(
        {asset: close_to_close(snapshot.frame(asset)) for asset in config.etf_check.assets}
    )
    _, market, macro = load_inputs(config, base)
    start = max(daily.index.min(), market.index.min())
    end = min(daily.index.max(), market.index.max())
    full_dates = pd.DatetimeIndex(daily.index)
    daily = daily.loc[(daily.index >= start) & (daily.index <= end)]
    market = market.loc[(market.index >= start) & (market.index <= end)]
    if daily.empty or not daily.index.equals(market.index):
        raise ValueError("ETF and market calendars have an interior gap in common coverage")
    weeks = full_dates.to_period("W-SUN").asi8
    ends = np.flatnonzero(weeks[1:] != weeks[:-1])
    decisions = ends
    exits = np.full(len(ends), len(full_dates), dtype=np.int64)
    exits[:-1] = ends[1:] + config.calendar.execution_lag_trading_days
    in_period = (full_dates[decisions].year >= config.etf_check.first_year) & (
        full_dates[decisions].year <= config.etf_check.last_year
    )
    settled = exits < len(full_dates)
    settled[settled] &= full_dates[exits[settled]] <= end
    dropped = int(np.sum(in_period & (full_dates[decisions] >= start) & ~settled))
    etf_config = config.model_copy(
        update={
            "panel": config.panel.model_copy(
                update={"min_active_assets": len(config.etf_check.assets)}
            )
        }
    )
    panel = build_panel_from_frames(daily, market, macro, etf_config)
    evaluated = (panel.year >= config.etf_check.first_year) & (
        panel.year <= config.etf_check.last_year
    )
    if not evaluated.any():
        raise ValueError("ETF continuity has no evaluated holding windows")
    last_exit = pd.Timestamp(panel.calendar[panel.exit_day[evaluated]].max())
    if last_exit > end:
        raise ValueError("ETF continuity holding window exceeds common coverage")
    source_arg = {} if source is None else {"source": source}
    result = etf_continuity(
        config,
        industry_panel,
        panel,
        base / "results/study5/runs/walkforward",
        expected_stamp=expected_stamp,
        **source_arg,
    )
    for row in result:
        row["weeks_dropped_after_common_coverage"] = dropped
        row["last_holding_exit"] = last_exit.date().isoformat()
    return result


def evaluate_all(
    config: StudyConfig,
    panel: Panel,
    run_root: str | Path = "results/study5/runs",
    *,
    phase: str = "test",
    excluded: Collection[str] = (),
    tuning_dir: str | Path | None = None,
    l_config: Any | None = None,
    run_stamps: Mapping[str, tuple[str, str]] | None = None,
    source: RunSource | None = None,
) -> dict[str, Any]:
    """Compute every table of PROTOCOL sections 2, 2.1, 9 and 11 (plus Family L) from runs.

    Plain results: a list of dicts is a table, a dict is a JSON document.
    """
    reader = source if source is not None else DirectorySource(Path(run_root))
    if source is not None and tuning_dir is None and (reader.run_root / "tuning").exists():
        tuning_dir = reader.run_root / "tuning"
    excluded = frozenset(excluded)
    years, rows = _eval_rows(panel, config, phase)
    wf_name, fc_name, lc_name = RUN_NAMES[phase]
    stamps = run_stamps or {}
    ens = config.training.ensemble_seeds
    rf = panel.rf[rows]
    year_ids = panel.year[rows].astype(np.int64)
    idx = bootstrap_for(config, len(rows))

    outputs: dict[str, TaskOutputs] = {}
    for task in ("A1", "B2", *FAMILY_M, "A1S"):
        if task in excluded:
            continue
        outputs[task] = reader.task(wf_name, task, years, ens, expected_stamp=stamps.get(wf_name))
        _require_rows(outputs[task], rows)
    if l_config is not None:
        from aatc.study5.family_l import seeds_for_family_l

        for l_task in l_config.tasks:
            if l_task in excluded:
                continue
            outputs[l_task] = reader.task(
                wf_name,
                l_task,
                years,
                seeds_for_family_l(l_config, l_task, tuning=False),
                expected_stamp=stamps.get(wf_name),
            )
            _require_rows(outputs[l_task], rows)
    f1: TaskOutputs | None = None
    if "F1" not in excluded:
        f1 = reader.task(fc_name, "F1", years, ens, expected_stamp=stamps.get(fc_name))
        _require_rows(f1, rows)

    weights = {k: _w(v) for k, v in outputs.items()}
    paths = build_paths(panel, config, rows, weights)
    results: dict[str, Any] = {"phase": phase, "excluded": sorted(excluded), "years": list(years)}
    untestable = config.inference.untestable_p

    # H1
    if "A1" in outputs:
        r1 = h1(config, paths["A1"].net, paths["B0"].net, rf, idx)
    else:
        r1 = {"p": untestable, "note": "A1 excluded"}
    results["h1"] = r1

    # H2 and the R-squared / S5-2 inputs
    if f1 is not None:
        assert f1.h_net is not None and f1.h_har is not None
        r2 = h2(panel, config, rows, f1.h_har, f1.h_net, idx)
    else:
        r2 = {"p": untestable, "note": "F1 excluded"}
    results["h2"] = r2

    # H3 and H4
    r3: dict[str, Any] = {"p": untestable, "note": "A1 excluded"}
    r4: dict[str, Any] = {"p": untestable, "note": "F1 excluded"}
    if phase == "test" and lc_name is not None:
        labels = curve_labels(config)
        lc_years = training_years(panel, config, years, phase)
        lc = config.learning_curve
        if "A1" in outputs:
            nets = []
            for size in lc.sizes_years:
                a = reader.task(
                    lc_name,
                    "A1",
                    years,
                    lc.seeds,
                    str(size),
                    expected_stamp=stamps.get(lc_name),
                )
                _require_rows(a, rows)
                nets.append(build_paths(panel, config, rows, {"A1": _w(a)})["A1"].net)
            nets.append(paths["A1"].net)
            r3 = h3(config, year_ids, np.stack(nets), paths["B0"].net, lc_years)
        if f1 is not None:
            floor = config.forecaster.variance_floor
            active = panel.active[rows]
            dq = []
            for years_label in map(str, lc.sizes_years):
                f = reader.task(
                    lc_name,
                    "F1",
                    years,
                    lc.seeds,
                    years_label,
                    expected_stamp=stamps.get(lc_name),
                )
                _require_rows(f, rows)
                assert f.h_net is not None and f.h_har is not None
                dq.append(
                    weekly_qlike(panel.rv[rows], f.h_net, active, floor)
                    - weekly_qlike(panel.rv[rows], f.h_har, active, floor)
                )
            assert f1.h_net is not None and f1.h_har is not None
            dq.append(
                weekly_qlike(panel.rv[rows], f1.h_net, active, floor)
                - weekly_qlike(panel.rv[rows], f1.h_har, active, floor)
            )
            r4 = h4(config, year_ids, np.stack(dq), lc_years)
        results["learning_curve_sizes"] = labels
    elif phase != "test":
        r3 = {"p": untestable, "note": "learning curve is a test-phase run"}
        r4 = {"p": untestable, "note": "learning curve is a test-phase run"}
    results["h3"] = r3
    results["h4"] = r4

    results["primary_holm"] = primary_holm(
        config, float(r1["p"]), float(r2["p"]), float(r3["p"]), excluded
    )
    fm_paths = {k: v for k, v in paths.items() if k in ("B0", "A1", *FAMILY_M)}
    results["family_m"] = family_m(
        panel,
        config,
        rows,
        fm_paths,
        outputs,
        excluded,
        idx,
        phase=phase,
        tuning_dir=tuning_dir,
        source=reader,
    )

    s5_2_tasks: tuple[str, ...] = (
        (*ALLOCATOR_TASKS, *l_config.tasks) if l_config is not None else ALLOCATOR_TASKS
    )
    delta_sharpe = {
        name: sharpe_of(config, paths[name].net, rf) - sharpe_of(config, paths["B0"].net, rf)
        for name in s5_2_tasks
        if name in paths
    }
    results["hard_stops"] = {
        "s5_2": too_good(config, delta_sharpe, r2.get("r2_oos_log_variance")),
        "s5_4": active_counts_by_year(panel, config, phase),
    }
    sec = secondary(panel, config, rows, weights, phase=phase)
    results["secondary"] = {
        **sec,
        **family_s(config, paths, rf, idx),
    }
    if l_config is not None:
        results["family_l"] = family_l_inference(
            config, l_config.inference.holm_family_l, paths, rf, idx
        )
        results["ladder_summary"] = ladder_summary(sec["summary"])
    if phase == "pretest":
        results = _without_rejections(results)
        results["inference_status"] = "descriptive pre-test only"
    return results
