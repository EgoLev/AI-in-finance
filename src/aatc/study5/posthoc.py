"""Exploratory Study 5 diagnostics on frozen bundle outputs and registered data."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import stats  # type: ignore[import-untyped]

from aatc.study5 import evaluate as ev
from aatc.study5 import folds, har, inference, losses, runs, tables
from aatc.study5.bundle import DEFAULT_BUNDLE, MANIFEST, BundleSource, TuningValues
from aatc.study5.config import StudyConfig
from aatc.study5.family_l import (
    _build_estimator,
    frozen_l_recipe,
    rank_tilt_allocate,
    seeds_for_family_l,
)
from aatc.study5.family_l_config import FAMILY_L_CONFIG_PATH, FamilyLConfig
from aatc.study5.models import StaticLogits
from aatc.study5.panel import Panel, build_panel_from_frames, load_inputs
from aatc.study5.simulator import get_simulator
from aatc.study5.tasks import CONFIG_PATH, recipe_for
from aatc.study5.trainer import train_static, validation_objective

LABEL = "post-hoc, exploratory, unadjusted"
DEFAULT_OUT = Path("results/study5/posthoc")
POSTHOC_MANIFEST = "posthoc_manifest.json"
_MANIFEST_FIELDS = {"schema": "study5-posthoc-1", "label": LABEL}
_README_HEADER = (
    f"# Study 5 post-hoc analyses\n\n{LABEL}\n\n"
    "`posthoc_manifest.json` records output provenance and hashes.\n"
)
_AUDIT_SECTION = (
    "\n## Additional audit diagnostics\n\n"
    "Regenerate with `python scripts/study5_posthoc.py --audit-diagnostics`. "
    "HAR input sensitivities refit OLS on fold-2000 training rows only; "
    "F1 ensemble diagnostics score saved individual forecasts without fitting and are skipped "
    "when the individual F1 units are absent. "
    "Selection/regularisation metadata uses frozen settings and saved development scores. "
    "Files: `har_input_diagnostics.json`, `f1_ensemble_diagnostics.json`, "
    "and `selection_regularisation.json`. "
    "See docs/study5/POSTHOC.md for scope and limitations.\n"
)
_HAR_DIAGNOSTIC = "har_input_diagnostics.json"
_F1_DIAGNOSTIC = "f1_ensemble_diagnostics.json"
_SELECTION_DIAGNOSTIC = "selection_regularisation.json"
_AUDIT_FILES = {_HAR_DIAGNOSTIC, _F1_DIAGNOSTIC, _SELECTION_DIAGNOSTIC}
_TUNING_FILE = "tuning_curves.csv"
_TUNING_SECTION = (
    "\n## Development tuning curves\n\n"
    "`tuning_curves.csv` contains saved development validation scores and available training "
    "values. Regenerate from local runs with `python scripts/study5_posthoc.py --tuning-curves`. "
    "Family L units have no epoch history. See docs/study5/POSTHOC.md for provenance.\n"
)
MODELS = tuple(name for name, _ in ev.LADDER_ORDER)
REFIT_SCOPES = {
    "f1_logvar.csv": "HAR OLS, embargoed training data of each test fold",
    "family_l_ridge_cancellation.json": "L1 Ridge, embargoed training data of folds 2000 and 2013",
    "b2_convergence.json": "training data of fold 2000 only",
}

Array = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
Row = dict[str, Any]
Table = list[Row]


def har_input_diagnostics(config: StudyConfig, panel: Panel, fold: folds.Fold) -> Row:
    """Inspect saved inputs; all diagnostic OLS fits use only this fold's training rows."""
    train = fold.train_rows
    if not len(train) or panel.exit_day[train].max() >= panel.decision_day[fold.eval_rows].min():
        raise ValueError("HAR diagnostic training outcomes overlap evaluation")
    floor = config.forecaster.variance_floor
    active = panel.active[train]
    terms = panel.har_raw[train]
    rv = panel.rv[train]
    y = np.log(rv)

    def fit(mask: Bools, x: Array) -> har.HarModel:
        return har.fit_har(y, x, mask, floor, config.forecaster.har_min_rows_intercept)

    original = fit(active, terms)
    # Change the floor of every HAR input term, keeping targets and all other settings fixed.
    alternative = fit(active, np.maximum(terms, math.log(1e-8)))
    missing_days = panel.missing_count[train]
    missing = missing_days > 0
    at_floor = rv <= floor
    affected = active & missing
    affected_or_floor = active & (missing | at_floor)

    def variant(excluded: Bools, definition: str) -> Row:
        model = fit(active & ~excluded, terms)
        return {
            "definition": definition,
            "cells": int(excluded.sum()),
            "missing_days": int(missing_days[excluded].sum()),
            "smearing": model.smearing,
            "smearing_change": model.smearing - original.smearing,
            "beta": model.beta.tolist(),
            "max_absolute_beta_change": float(np.max(np.abs(model.beta - original.beta))),
        }

    missing_variant = variant(affected, "active training cells with missing holding days > 0")
    floor_variant = variant(
        affected_or_floor,
        "active training cells with missing holding days > 0 OR rv <= variance floor",
    )
    affected_rows, industries = np.nonzero(affected_or_floor)
    details: Table = [
        {
            "decision_date": str(panel.decision_date[train[row]])[:10],
            "industry": panel.industries[industry],
            "missing_days": int(missing_days[row, industry]),
            "missing": bool(missing[row, industry]),
            "rv_at_floor": bool(at_floor[row, industry]),
        }
        for row, industry in zip(affected_rows, industries, strict=True)
    ]
    details.sort(key=lambda cell: (cell["decision_date"], cell["industry"]))

    def zero_counts(rows: Ints) -> Row:
        mask = panel.active[rows]
        zeros = (panel.daily_returns[panel.decision_day[rows]] == 0) & mask
        return {
            "active_cells": int(mask.sum()),
            "zero_cells": int(zeros.sum()),
            "zero_fraction": float(zeros.sum() / mask.sum()),
        }

    return {
        "fold_year": fold.year,
        "training_rows": len(train),
        "training_last_exit": str(panel.calendar[panel.exit_day[train].max()])[:10],
        "training_only": True,
        "zero_return_definition": "exactly zero decision-day daily return, active industry cells",
        "training": zero_counts(train),
        "test": zero_counts(np.flatnonzero(panel.year >= config.split.test.first_year)),
        "log_floor": math.log(floor),
        "original_beta": original.beta.tolist(),
        "floor_1e8_beta": alternative.beta.tolist(),
        "floor_sensitivity": "all HAR input terms floored at 1e-8; original RV targets retained",
        "missing_active_cells_training": missing_variant["cells"],
        "missing_days_training": missing_variant["missing_days"],
        "missing_active_cells_1990_2025_training": int(
            (affected & (panel.year[train] >= 1990)[:, None]).sum()
        ),
        "floor_or_missing_active_cells_training": floor_variant["cells"],
        "missing_active_cells": details,
        "original_smearing": original.smearing,
        "excluding_missing_smearing": missing_variant["smearing"],
        "smearing_change": missing_variant["smearing_change"],
        "excluding_missing_beta": missing_variant["beta"],
        "max_absolute_beta_change": missing_variant["max_absolute_beta_change"],
        "variant_missing_gt0": missing_variant,
        "variant_missing_or_floor": floor_variant,
    }


def forecast_ensemble_diagnostics(
    config: StudyConfig, panel: Panel, rows: Ints, forecasts: Array, h_har: Array
) -> Row:
    """Score saved seed forecasts; no estimator is fit on evaluation outcomes."""
    if forecasts.ndim != 3 or forecasts.shape[1:] != panel.rv[rows].shape:
        raise ValueError("seed forecasts must have shape [seeds, weeks, industries]")
    if len(forecasts) < 2 or not np.isfinite(forecasts).all() or np.any(forecasts <= 0):
        raise ValueError("need at least two finite, positive seed forecasts")
    rv, active = panel.rv[rows], panel.active[rows]
    floor = config.forecaster.variance_floor

    def score(h: Array) -> float:
        return float(ev.weekly_qlike(rv, h, active, floor).mean())

    geometric = np.exp(np.log(forecasts).mean(axis=0))
    arithmetic = forecasts.mean(axis=0)
    seed_scores = np.array([score(h) for h in forecasts])
    har_score = score(h_har)
    h2 = ev.h2(panel, config, rows, h_har, arithmetic, ev.bootstrap_for(config, len(rows)))
    return {
        "requires_refit": False,
        "seeds": list(config.training.ensemble_seeds),
        "geometric_qlike": score(geometric),
        "arithmetic_qlike": score(arithmetic),
        "arithmetic_minus_geometric": score(arithmetic) - score(geometric),
        "har_qlike": har_score,
        "individual_seed_qlike": seed_scores.tolist(),
        "seed_mean": float(seed_scores.mean()),
        "seed_sample_sd": float(seed_scores.std(ddof=1)),
        "seeds_worse_than_har": int((seed_scores > har_score).sum()),
        "arithmetic_h2_dm_p_one_sided": h2["p"],
        "arithmetic_h2": h2,
    }


def _f1_available(root: Path) -> bool:
    return (root / tables.RUN_ROOT / "forecaster").is_dir()


def run_audit_diagnostics(root: Path, bundle: Path, out: Path) -> list[str]:
    """Write exploratory diagnostics and return all filenames written, including metadata."""
    root, bundle, out = root.resolve(), bundle.resolve(), out.resolve()
    _check_output_dir(root, bundle, out)
    manifest_path = out / POSTHOC_MANIFEST
    manifest = _read_posthoc_manifest(out)
    if manifest is not None:
        for name, info in manifest["files"].items():
            _verify_posthoc_file(out / name, info)
    source = BundleSource(bundle, root=root)
    config, lock, l_config, l_lock = tables.evaluation_config(root)
    source.validate(root, "test", config, lock, set(), l_config, l_lock)
    if manifest is None:
        manifest = {**_posthoc_provenance(root, bundle), **_MANIFEST_FIELDS, "files": {}}
    panel = build_panel_from_frames(*load_inputs(config, root), config, phase="test")
    test_folds = folds.make_folds(panel, config, "test")
    results = {
        _HAR_DIAGNOSTIC: har_input_diagnostics(config, panel, test_folds[0]),
    }
    raw_hashes = {}
    if _f1_available(root):
        # Validate consumed runs and their unit stamps/completions before reading the F1 seeds.
        run_root = root / tables.RUN_ROOT
        runs.validate_consumed_runs(
            root, run_root, "test", config, lock, set(), l_config=l_config, l_lock=l_lock
        )
        raw = run_root / "forecaster"
        years = tuple(fold.year for fold in test_folds)
        seeds = config.training.ensemble_seeds
        stored = source.task("forecaster", "F1", years, seeds)
        per_seed = [ev.load_task(raw, "F1", years, (seed,)) for seed in seeds]
        arrays = []
        for record in per_seed:
            if record.h_net is None:
                raise ValueError("missing individual F1 forecast")
            arrays.append(record.h_net)
        forecasts = np.stack(arrays)
        if any(not np.array_equal(record.rows, stored.rows) for record in per_seed):
            raise ValueError("F1 seed rows differ from bundle")
        assert stored.h_net is not None
        np.testing.assert_allclose(
            np.exp(np.log(forecasts).mean(axis=0)), stored.h_net, rtol=1e-14, atol=0
        )
        assert stored.h_har is not None
        results[_F1_DIAGNOSTIC] = forecast_ensemble_diagnostics(
            config, panel, stored.rows, forecasts, stored.h_har
        )
        raw_hashes = {
            path.relative_to(root).as_posix(): _sha256(path)
            for path in sorted((raw / "units" / "F1").rglob("*"))
            if path.is_file()
        }
    else:
        print(
            f"skipped {_F1_DIAGNOSTIC}: requires individual F1 seed units in "
            "results/study5/runs/forecaster (absent in a clean clone)",
            file=sys.stderr,
        )

    recipe = recipe_for(config, "A1")
    rho_path = root / "results/study5/diagnostics/rho_table/rho_table.json"
    rho_bytes = rho_path.read_bytes()
    rho = json.loads(rho_bytes)
    results[_SELECTION_DIAGNOSTIC] = {
        "a1_direct_decay_fraction": 1 - (1 - recipe.lr * recipe.weight_decay) ** recipe.epochs,
        "a1_learning_rate": recipe.lr,
        "a1_weight_decay": recipe.weight_decay,
        "a1_epochs": recipe.epochs,
        "m1_extra_turnover_cost_bp": config.family_m.turnover_penalty * 10000,
        "rho_delta_in_se": {
            key: row["delta_vs_rho0"] / row["se_vs_rho0"]
            for key, row in rho.items()
            if row["se_vs_rho0"] > 0
        },
        "source": rho_path.relative_to(root).as_posix(),
        "source_sha256": _sha256_lf(rho_bytes),
        "source_sha256_normalisation": "LF line endings",
        "selection_period": "through 1989; no new fit or selection",
    }
    out.mkdir(parents=True, exist_ok=True)
    files = manifest["files"]
    written = list(results)
    for name, result in results.items():
        refit = name == _HAR_DIAGNOSTIC
        tables._write_json(
            out / name,
            {
                "label": LABEL,
                "requires_refit": refit,
                "raw_forecast_sha256": raw_hashes if name == _F1_DIAGNOSTIC else {},
                **result,
            },
        )
        files[name] = {
            "sha256": _sha256(out / name),
            "requires_refit": refit,
            "scope": "fold-2000 embargoed training rows only"
            if refit
            else "saved forecasts or frozen development metadata; no fitting",
        }
    readme = out / "README.md"
    current = readme.read_text(encoding="utf-8") if readme.name in files else _README_HEADER
    if "## Additional audit diagnostics" not in current:
        tables._atomic_write(readme, lambda handle: handle.write(current + _AUDIT_SECTION))
        written.append(readme.name)
    files.setdefault(readme.name, {"requires_refit": False})["sha256"] = _sha256(readme)
    tables._write_json(manifest_path, manifest)
    written.append(manifest_path.name)
    return written


def _ceq_draws(config: StudyConfig, a: Array, b: Array, indices: Ints) -> Array:
    return inference.paired_ceq_delta_draws(
        a, b, indices, config.loss.lambda_, config.calendar.annualization
    )


def minimum_detectable_effect(se: float, alpha: float) -> float:
    """Approximate one-sided minimum detectable effect at 80% power."""
    normal = NormalDist()
    return (normal.inv_cdf(1 - alpha) + normal.inv_cdf(0.8)) * se


def precision(
    config: StudyConfig,
    l_config: FamilyLConfig,
    paths: Mapping[str, ev.PathArrays],
    indices: Ints,
    h2: Row,
    h3_draws: Array,
    h4_draws: Array,
    slopes: tuple[float, float],
) -> Table:
    """Use the registered paired draws for each contrast on the continuous test paths."""
    alpha = config.inference.alpha
    ceq_b0 = ev.ceq_of(config, paths["B0"].net)
    rows = []

    def row(
        name: str,
        m: int,
        estimand: str,
        estimate: float,
        se: float,
        se_method: str,
        ci: tuple[float, float],
        ci_estimand: str,
    ) -> Row:
        mde = minimum_detectable_effect(se, alpha)
        holm_mde = minimum_detectable_effect(se, alpha / m)
        allocation = estimand == "annual delta CEQ"
        return {
            "contrast": name,
            "estimand": estimand,
            "estimate": estimate,
            "se": se,
            "se_method": se_method,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "ci_estimand": ci_estimand,
            "family_size": m,
            "mde_alpha": mde,
            "mde_holm_first_step": holm_mde,
            "mde_share_of_b0_ceq": mde / ceq_b0 if allocation and ceq_b0 else None,
            "mde_holm_share_of_b0_ceq": holm_mde / ceq_b0 if allocation and ceq_b0 else None,
        }

    def allocation(name: str, a: str, b: str, m: int) -> Row:
        net_a, net_b = paths[a].net, paths[b].net
        draws = _ceq_draws(config, net_a, net_b, indices)
        return row(
            name,
            m,
            "annual delta CEQ",
            ev.ceq_of(config, net_a) - ev.ceq_of(config, net_b),
            float(draws.std(ddof=1)),
            "paired stationary bootstrap",
            ev._interval(config, draws),
            "annual delta CEQ",
        ) | {"candidate": a, "baseline": b}

    primary_m = len(config.inference.holm_family)
    rows.append(allocation("H1", "A1", "B0", primary_m))
    h2_mean, h2_se = h2["dm_mean"], h2["dm_hac_se"]
    half_width = NormalDist().inv_cdf(1 - alpha / 2) * h2_se
    rows.append(
        row(
            "H2",
            primary_m,
            "weekly QLIKE(HAR) minus QLIKE(F1)",
            h2_mean,
            h2_se,
            "Newey-West HAC",
            (h2_mean - half_width, h2_mean + half_width),
            "weekly QLIKE(HAR) minus QLIKE(F1)",
        )
        | {
            "registered_r2_ci_low": h2["r2_ci_low"],
            "registered_r2_ci_high": h2["r2_ci_high"],
            "registered_r2_estimate": h2["r2_oos_log_variance"],
            "candidate": "F1",
            "baseline": "HAR",
        }
    )
    for name, m, estimand, estimate, draws in (
        ("H3", primary_m, "yearly slope of negative CEQ delta", slopes[0], h3_draws),
        ("H4", 1, "yearly slope of QLIKE delta (descriptive)", slopes[1], h4_draws),
    ):
        rows.append(
            row(
                name,
                m,
                estimand,
                estimate,
                float(draws.std(ddof=1)),
                "within-year paired stationary bootstrap",
                ev._interval(config, draws),
                estimand,
            )
        )
    family_s = config.inference.holm_family_s
    rows.extend(
        allocation(name, "A1S", baseline, len(family_s))
        for name, baseline in zip(family_s, ("B0", "A1"), strict=True)
    )
    family_m = config.inference.holm_family_m
    rows.extend(allocation(f"{name}_vs_A1", name, "A1", len(family_m)) for name in family_m)
    rows.extend(
        allocation(name, a, b, len(l_config.inference.holm_family_l))
        for name, a, b in ev.FAMILY_L_COMPARISONS
    )
    return rows


def _weight_metrics(weights: Array) -> dict[str, float]:
    return {
        "mean_max_weight": float(weights.max(axis=1).mean()),
        "mean_top3_weight": float(np.sort(weights, axis=1)[:, -3:].sum(axis=1).mean()),
        "mean_effective_holdings": float((1 / np.square(weights).sum(axis=1)).mean()),
    }


def risk_aversion(
    config: StudyConfig,
    paths: Mapping[str, ev.PathArrays],
    weights: Mapping[str, Array],
    rf: Array,
) -> Table:
    """Summarize continuous 5 bp test paths and arithmetic volatility-scaled B0 paths."""
    ann = config.calendar.annualization

    def stats_of(net: Array) -> Row:
        metrics = {f"ceq_gamma_{g}": float(inference.ceq_np(net, g / 2, ann)) for g in (1, 3, 5)}
        np.testing.assert_allclose(
            metrics["ceq_gamma_1"], ev.ceq_of(config, net), rtol=0, atol=1e-12
        )
        return {
            **metrics,
            "annualized_vol": float(math.sqrt(ann) * net.std(ddof=1)),
            "sharpe": ev.sharpe_of(config, net, rf),
        }

    base = paths["B0"].net
    base_vol = base.std(ddof=1)
    if base_vol == 0:
        raise ValueError("volatility scaling requires varying B0 returns")
    rows = []
    for name, p in paths.items():
        metrics = stats_of(p.net)
        rows.append(
            {
                "model": name,
                **metrics,
                "mean_weekly_turnover": float(p.turnover.mean()),
                **(_weight_metrics(weights[name]) if name in weights else {}),
                "note": "French market series, holdings unavailable" if name == "B1" else "",
            }
        )
        leverage = float(p.net.std(ddof=1) / base_vol)
        rows.append(
            {
                "model": f"B0_levered_to_{name}",
                **stats_of(rf + leverage * (base - rf)),
                "leverage": leverage,
                "target_annualized_vol": metrics["annualized_vol"],
                "note": "Arithmetic excess-return scaling, no financing spread or leverage costs. "
                "Time-varying RF can shift realized volatility away from the target.",
            }
        )
    return rows


def yearly_vs_equal(
    config: StudyConfig, paths: Mapping[str, ev.PathArrays], year_ids: Ints
) -> tuple[Table, Table]:
    """Slice continuous test paths by decision year or by the two requested periods."""
    yearly: Table = []
    summary: Table = []
    base = paths["B0"].net
    years = np.unique(year_ids)
    split = (("2000-2007", year_ids < 2008), ("2008-2025", year_ids >= 2008))
    split_indices = [
        (period, mask, ev.bootstrap_for(config, int(mask.sum()))) for period, mask in split
    ]
    for name in ("A1", "A1S", "M5a", "L1"):
        net = paths[name].net
        delta = np.array(
            [
                ev.ceq_of(config, net[year_ids == year]) - ev.ceq_of(config, base[year_ids == year])
                for year in years
            ]
        )
        yearly.extend(
            {"model": name, "year": int(year), "delta_ceq": float(value)}
            for year, value in zip(years, delta, strict=True)
        )
        summary.append(
            {
                "model": name,
                "period": f"{years[0]}-{years[-1]}",
                "years": len(years),
                "mean_yearly_delta_ceq": float(delta.mean()),
                "positive_years": int((delta > 0).sum()),
                "median_yearly_delta_ceq": float(np.median(delta)),
                "mean_excluding_best_3": float(np.sort(delta)[:-3].mean()),
            }
        )
        for period, mask, idx in split_indices:
            annual = delta[np.isin(years, year_ids[mask])]
            a, b = net[mask], base[mask]
            lo, hi = ev._interval(config, _ceq_draws(config, a, b, idx))
            summary.append(
                {
                    "model": name,
                    "period": period,
                    "years": len(annual),
                    "mean_yearly_delta_ceq": float(annual.mean()),
                    "positive_years": int((annual > 0).sum()),
                    "median_yearly_delta_ceq": float(np.median(annual)),
                    "mean_excluding_best_3": float(np.sort(annual)[:-3].mean())
                    if len(annual) > 3
                    else None,
                    "weeks": int(mask.sum()),
                    "subpath_delta_ceq": ev.ceq_of(config, a) - ev.ceq_of(config, b),
                    "subpath_ci_low": lo,
                    "subpath_ci_high": hi,
                }
            )
    return yearly, summary


def pretest_vs_test(
    config: StudyConfig,
    paths: Mapping[str, Mapping[str, ev.PathArrays]],
    rf: Mapping[str, Array],
    indices: Mapping[str, Ints],
) -> Table:
    """Apply H1's paired procedure separately to the two continuous 5 bp paths."""
    rows = []
    for name in paths["test"]:
        if name == "B0":
            continue
        results = {}
        for phase in ("pretest", "test"):
            arm, base = paths[phase][name].net, paths[phase]["B0"].net
            idx = indices[phase]
            result = ev.h1(config, arm, base, rf[phase], idx, arms=("model", "b0"))
            ann = config.calendar.annualization
            sharpe_draws = inference.sharpe_np(arm[idx], rf[phase][idx], ann) - inference.sharpe_np(
                base[idx], rf[phase][idx], ann
            )
            selected = (
                "weeks",
                "delta_ceq",
                "ci_low",
                "ci_high",
                "delta_sharpe",
                "delta_sharpe_ci_low",
                "delta_sharpe_ci_high",
            )
            results[phase] = result
            rows.append(
                {
                    "model": name,
                    "phase": phase,
                    **{key: result[key] for key in selected},
                    "p_ceq_one_sided": result["p"],
                    "p_sharpe_one_sided": inference.percentile_p_le(
                        sharpe_draws[np.isfinite(sharpe_draws)]
                    ),
                }
            )
        rows.append(
            {
                "model": name,
                "phase": "test_minus_pretest",
                **{
                    key: results["test"][key] - results["pretest"][key]
                    for key in ("delta_ceq", "delta_sharpe")
                },
            }
        )
    return rows


def gross_vs_net(
    config: StudyConfig,
    paths: Mapping[str, Mapping[str, ev.PathArrays]],
    indices: Mapping[str, Ints],
) -> Table:
    """Compare unchanged weights to B0 at each cost, on both continuous phase paths."""
    rows = []
    for phase, arms in paths.items():
        base = arms["B0"]
        for name, p in arms.items():
            if name == "B0":
                continue
            d0 = ev.ceq_of(config, p.gross) - ev.ceq_of(config, base.gross)
            d5 = ev.ceq_of(config, p.net) - ev.ceq_of(config, base.net)
            lo, hi = ev._interval(config, _ceq_draws(config, p.gross, base.gross, indices[phase]))
            rows.append(
                {
                    "phase": phase,
                    "model": name,
                    "delta_ceq_0bp": d0,
                    "delta_ceq_5bp": d5,
                    "gross_ci_low": lo,
                    "gross_ci_high": hi,
                    "cost_drag_ceq": d0 - d5,
                    "gross_edge_share_consumed": (d0 - d5) / d0 if d0 > 0 else None,
                }
            )
    return rows


def seed_dispersion(
    config: StudyConfig,
    model: str,
    seeds: Sequence[int],
    series: Mapping[str, Array],
    ensemble: ev.PathArrays,
    weights: Array | None,
    rf: Array,
    b0_ceq: float,
) -> Table:
    """Summarize archived individual seed paths and the continuous weighted-ensemble path."""
    metrics = ("ceq", "sharpe", "mean_max_weight", "mean_weekly_turnover")
    rows = []
    for i, seed in enumerate(seeds):
        net = series["net_return"][i]
        ceq = ev.ceq_of(config, net)
        rows.append(
            {
                "model": model,
                "row_type": "seed",
                "seed": seed,
                "ceq": ceq,
                "sharpe": ev.sharpe_of(config, net, rf),
                "mean_max_weight": float(series["max_weight"][i].mean()),
                "mean_weekly_turnover": float(series["turnover"][i].mean()),
                "delta_ceq_vs_b0": ceq - b0_ceq,
            }
        )
    ceq = ev.ceq_of(config, ensemble.net)
    combined: Row = {
        "model": model,
        "row_type": "ensemble" if seeds else "deterministic",
        "seed_count": len(seeds),
        "ceq": ceq,
        "sharpe": ev.sharpe_of(config, ensemble.net, rf),
        "mean_max_weight": float(weights.max(axis=1).mean()) if weights is not None else None,
        "mean_weekly_turnover": float(ensemble.turnover.mean()),
        "delta_ceq_vs_b0": ceq - b0_ceq,
    }
    if not rows:
        return [combined]
    summary: Row = {"model": model, "row_type": "seed_summary", "seed_count": len(seeds)}
    for key in metrics:
        values = np.array([row[key] for row in rows])
        summary.update(
            {
                f"{key}_min": float(values.min()),
                f"{key}_max": float(values.max()),
                f"{key}_sd": float(values.std(ddof=1)) if len(seeds) > 1 else None,
                f"{key}_ensemble_minus_seed_mean": combined[key] - float(values.mean()),
            }
        )
    summary["delta_ceq_vs_b0_min"] = summary["ceq_min"] - b0_ceq
    summary["delta_ceq_vs_b0_max"] = summary["ceq_max"] - b0_ceq
    return [*rows, combined, summary]


def train_val_pretest_test(
    config: StudyConfig,
    panel: Panel,
    fold: folds.Fold,
    tuning: Mapping[str, TuningValues | None],
    paths: Mapping[str, Mapping[str, ev.PathArrays]],
) -> Table:
    """Compare archived tuning objectives and continuous phase CEQs in the same units."""
    dev = [ev.build_paths(panel, config, rows, {}) for rows in (fold.train_rows, fold.eval_rows)]
    table = []
    for name, test in paths["test"].items():
        record = tuning.get(name)
        if name in ("B0", "B1"):
            train, val = (ev.ceq_of(config, window[name].net) for window in dev)
            source = "deterministic tuning-panel path"
        elif record is None:
            train, val, source = None, None, "no tuning values archived"
        else:
            train = -float(np.mean(record.train_value)) if record.train_value is not None else None
            val = -float(np.mean(record.validation))
            source = record.run if train is not None else f"{record.run} (validation only)"
        table.append(
            {
                "model": name,
                "inner_train_ceq": train,
                "validation_ceq": val,
                "pretest_ceq": ev.ceq_of(config, paths["pretest"][name].net),
                "test_ceq": ev.ceq_of(config, test.net),
                "development_source": source,
                "sign_convention": "Annualized CEQ (higher is better), negating saved tuning loss",
            }
        )
    return table


def f1_logvar(
    config: StudyConfig,
    panel: Panel,
    test_folds: Sequence[folds.Fold],
    rows: Ints,
    h_f1: Array,
    h_smeared: Array,
    registered_r2: float,
) -> Table:
    """Verify stored HAR on each fold, then compare the two log-variance benchmarks."""
    floor = config.forecaster.variance_floor
    active, rv = panel.active[rows], panel.rv[rows]
    y = np.log(rv[active])

    def log_h(h: Array) -> Array:
        return np.log(np.maximum(h[active], floor))

    r2 = inference.r2_oos_log_variance(y, log_h(h_f1), log_h(h_smeared))
    np.testing.assert_allclose(r2, registered_r2, rtol=0, atol=1e-12)
    if not np.array_equal(np.concatenate([fold.eval_rows for fold in test_folds]), rows):
        raise ValueError("HAR fold rows differ from stored forecasts")
    q_smeared = ev.weekly_qlike(rv, h_smeared, active, floor)
    q_f1 = ev.weekly_qlike(rv, h_f1, active, floor)
    summary = {
        "row_type": "summary",
        "weeks": len(rows),
        "active_industry_weeks": int(active.sum()),
        "r2_f1_vs_smeared": r2,
        "mean_weekly_qlike_smeared": float(q_smeared.mean()),
        "mean_weekly_qlike_f1": float(q_f1.mean()),
        "r2_definition": "1 - pooled active-cell SSE(log RV - log forecast) / "
        "SSE(log RV - log benchmark); forecasts floored before log",
    }
    unsmeared = []
    details = []
    start = 0
    for fold in test_folds:
        train, test = fold.train_rows, fold.eval_rows
        stop = start + len(test)
        mask = panel.active[test]
        model = har.fit_har(
            np.log(panel.rv[train]),
            panel.har_raw[train],
            panel.active[train],
            floor,
            config.forecaster.har_min_rows_intercept,
        )
        terms = np.where(mask[..., None], panel.har_raw[test], 0.0)
        rebuilt = np.where(mask, har.har_variance(model, terms), floor)
        expected = h_smeared[start:stop]
        error = float(np.max(np.abs(rebuilt - expected) / expected))
        start = stop
        status = "verified" if error <= 1e-10 else "refit discrepancy; unsmeared comparison stopped"
        details.append(
            {
                "row_type": "fold",
                "fold_year": fold.year,
                "weeks": len(test),
                "mean_log_smearing": math.log(model.smearing),
                "max_relative_refit_error": error,
                "verification": status,
            }
        )
        if error > 1e-10:
            return [summary | {"verification": status, "failed_fold": fold.year}, *details]
        unsmeared.append(har.har_variance(replace(model, smearing=1.0), terms))
    h_ols = np.concatenate(unsmeared)
    q_ols = ev.weekly_qlike(rv, h_ols, active, floor)
    dm = inference.dm_one_sided(
        q_ols - q_f1, config.inference.dm_lag, config.inference.untestable_p
    )
    summary.update(
        {
            "verification": "verified",
            "r2_f1_vs_unsmeared": inference.r2_oos_log_variance(y, log_h(h_f1), log_h(h_ols)),
            "r2_smeared_vs_unsmeared": inference.r2_oos_log_variance(
                y, log_h(h_smeared), log_h(h_ols)
            ),
            "mean_weekly_qlike_unsmeared": float(q_ols.mean()),
            "dm_lag": config.inference.dm_lag,
            "dm_difference": "QLIKE(unsmeared HAR) minus QLIKE(F1)",
            **{f"dm_{name}": value for name, value in dm.items()},
        }
    )
    return [summary, *details]


def f1_crash_weeks(dates: NDArray[np.datetime64], q_har: Array, q_f1: Array) -> Table:
    """Rank stored forecasts' weekly cross-industry QLIKE and summarize their tails."""
    difference = q_f1 - q_har
    series = {"har": q_har, "f1": q_f1, "f1_minus_har": difference}
    totals = {key: float(values.sum()) for key, values in series.items()}

    def shares(which: Ints) -> Row:
        return {
            f"share_total_{key}": float(values[which].sum()) / totals[key] if totals[key] else None
            for key, values in series.items()
        }

    rows = []
    for key, values in (("HAR", q_har), ("F1", q_f1)):
        order = np.argsort(-values, kind="stable")
        for i, loc in enumerate(order[:15], 1):
            rows.append(
                {
                    "row_type": "week",
                    "ranked_by": key,
                    "rank": i,
                    "date": str(dates[loc])[:10],
                    "qlike_har": float(q_har[loc]),
                    "qlike_f1": float(q_f1[loc]),
                    "qlike_f1_minus_har": float(difference[loc]),
                    **shares(np.array([loc])),
                }
            )
        for count in (5, 10, 20):
            worst = order[:count]
            rows.append(
                {
                    "row_type": "tail_share",
                    "ranked_by": key,
                    "requested_top_weeks": count,
                    "weeks": len(worst),
                    **shares(worst),
                }
            )
    return rows


def h4_sensitivity(
    h3_yearly: Mapping[int, float],
    h4_table: Sequence[Row],
    h4_statistic: float,
) -> Row:
    """Recompute H4 from its yearly size table and apply yearly-slope sensitivities."""
    by_year: dict[int, Table] = {}
    for row in h4_table:
        by_year.setdefault(row["year"], []).append(row)
    h4_yearly = {
        year: inference.yearly_slope(
            np.array([row["dQ"] for row in rows]),
            np.log2([row["training_years"] for row in rows]),
        )
        for year, rows in sorted(by_year.items())
    }
    if h3_yearly.keys() != h4_yearly.keys():
        raise ValueError("H3 and H4 yearly slopes must cover the same years")
    np.testing.assert_allclose(np.mean(list(h4_yearly.values())), h4_statistic, rtol=0, atol=1e-12)

    def summarize(yearly: Mapping[int, float]) -> Row:
        slopes = np.array(list(yearly.values()))
        n = len(slopes)
        mean, sd = float(slopes.mean()), float(slopes.std(ddof=1))
        se = sd / math.sqrt(n)
        t = mean / se if se else None
        negative = int((slopes < 0).sum())
        return {
            "years": n,
            "df": n - 1,
            "mean": mean,
            "sd": sd,
            "se": se,
            "t": t,
            "p_t_one_sided_negative": float(stats.t.cdf(t, n - 1)) if t is not None else None,
            "negative_slopes": negative,
            "p_sign_one_sided_negative": float(stats.binom.sf(negative - 1, n, 0.5)),
            "yearly_slopes": dict(sorted(yearly.items())),
        }

    return {
        "analysis": "year-level slope sensitivity",
        "alternative": "negative slopes",
        "H3": summarize(h3_yearly),
        "H4": summarize(h4_yearly),
    }


def family_l_mapping(counts: Sequence[int], tilt: float) -> Table:
    """Apply the registered allocator to tie-free scores at each requested active count."""
    rows = []
    for n in sorted(set(counts)):
        scores = np.arange(n, dtype=np.float64)[None, :]
        w = rank_tilt_allocate(scores, np.ones_like(scores, dtype=bool), tilt)[0]
        rows.append(
            {
                "active_industries": n,
                "tilt": tilt,
                "positive_weights": int((w > 0).sum()),
                "zero_weights": int((w == 0).sum()),
                "max_weight": float(w.max()),
                "min_weight": float(w.min()),
                "effective_holdings": float(1 / (w @ w)),
                "l1_from_equal": float(np.abs(w - 1 / n).sum()),
            }
        )
    return rows


def ridge_rank_decomposition(
    asset: Array, common: Array, active: Bools, *, full: Array | None = None
) -> Row:
    """Measure ranks and decompose active-cell prediction variance by decision week."""
    if full is None:
        full = asset + common[:, None]
    counts = active.sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("Ridge rank diagnostic requires active observations each week")
    asset_week = np.where(active, asset, 0.0).sum(axis=1) / counts
    full_week = np.where(active, full, 0.0).sum(axis=1) / counts
    with np.errstate(invalid="raise"):
        np.testing.assert_allclose(
            full[active],
            (asset + common[:, None])[active],
            rtol=0,
            atol=1e-12,
        )
    mu_asset, mu_common, mu_full = (
        np.average(value, weights=counts) for value in (asset_week, common, full_week)
    )
    within = float(np.mean((full - full_week[:, None])[active] ** 2))
    between = float(np.average((full_week - mu_full) ** 2, weights=counts))
    var_common = float(np.average((common - mu_common) ** 2, weights=counts))
    var_asset_week = float(np.average((asset_week - mu_asset) ** 2, weights=counts))
    twice_cov = float(
        2 * np.average((asset_week - mu_asset) * (common - mu_common), weights=counts)
    )
    total = within + between
    np.testing.assert_allclose(between, var_common + var_asset_week + twice_cov, atol=1e-12, rtol=0)
    rank_correlations = []
    identical = 0
    for a, b, mask in zip(asset, full, active, strict=True):
        ranks_a, ranks_b = stats.rankdata(a[mask]), stats.rankdata(b[mask])
        equal = np.array_equal(ranks_a, ranks_b)
        identical += equal
        if np.ptp(ranks_a) > 0 and np.ptp(ranks_b) > 0:
            rank_correlations.append(1.0 if equal else float(np.corrcoef(ranks_a, ranks_b)[0, 1]))
    return {
        "weeks": len(counts),
        "active_cells": int(counts.sum()),
        "weeks_identical_ranks": identical,
        "spearman_defined_weeks": len(rank_correlations),
        "spearman_full_vs_asset_mean": float(np.mean(rank_correlations))
        if rank_correlations
        else None,
        "spearman_full_vs_asset_min": min(rank_correlations, default=None),
        "variance_total": total,
        "variance_within_week": within,
        "variance_between_week": between,
        "variance_common_within_week": 0.0,
        "variance_common_between_week": var_common,
        "variance_between_week_asset_means": var_asset_week,
        "twice_between_week_asset_common_covariance": twice_cov,
        "within_week_share_of_total_variance": within / total if total else None,
        "between_week_share_of_total_variance": between / total if total else None,
        "common_variance_share_of_total": var_common / total if total else None,
        "common_variance_share_of_between_week": var_common / between if between else None,
    }


def family_l_ridge_cancellation(
    panel: Panel, fold: folds.Fold, l_config: FamilyLConfig, stored: Array
) -> Row:
    """Use the frozen L1 estimator on training only, verifying its archived eval weights."""
    train, test = fold.train_rows, fold.eval_rows
    moments = folds.fit_stats(panel, train)
    inputs = [folds.alloc_inputs(panel, rows, moments).numpy() for rows in (train, test)]
    active_train = panel.active[train]
    n_obs = int(active_train.sum())
    seed = seeds_for_family_l(l_config, "L1", tuning=False)[0]
    recipe = frozen_l_recipe(l_config, "L1")
    ridge = _build_estimator("L1", recipe, seed, n_obs, l_config)
    ridge.fit(np.ascontiguousarray(inputs[0][active_train]), panel.ret[train][active_train])
    n_asset = panel.x_asset.shape[-1]
    n_market = panel.x_market_raw.shape[-1]
    result: Row = {"fold": fold.year, "recipe": recipe}
    for window, rows, x in zip(("training", "evaluation"), (train, test), inputs, strict=True):
        active = panel.active[rows]
        common_x = x[np.arange(len(x)), active.argmax(axis=1), n_asset:]
        if not np.array_equal(
            x[:, :, n_asset:][active], np.repeat(common_x, active.sum(axis=1), axis=0)
        ):
            raise ValueError("Ridge market and macro features must be common across active assets")
        market_end = n_asset + n_market
        common = (
            ridge.intercept_
            + common_x[:, :n_market] @ ridge.coef_[n_asset:market_end]
            + common_x[:, n_market:] @ ridge.coef_[market_end:]
        )
        asset = x[:, :, :n_asset] @ ridge.coef_[:n_asset]
        full = np.zeros_like(asset)
        full[active] = ridge.predict(np.ascontiguousarray(x[active]))
        if window == "evaluation":
            weights = rank_tilt_allocate(full, active, l_config.allocation.tilt_strength)
            if weights.shape != stored.shape:
                raise ValueError(f"L1 fold {fold.year}: unexpected stored weight shape")
            error = float(np.max(np.abs(weights - stored)))
            if error > 1e-12:
                raise ValueError(f"L1 fold {fold.year} refit weight discrepancy: {error:.17g}")
            result["max_abs_stored_weight_difference"] = error
        result[window] = ridge_rank_decomposition(asset, common, active, full=full)
    return result


def b2_convergence(config: StudyConfig, panel: Panel, fold: folds.Fold, stored: Array) -> Row:
    """Fit the frozen B2, verify its archived weights, then optimize its training objective."""
    if fold.year != config.split.test.first_year:
        raise ValueError("B2 convergence is restricted to the first test fold")
    mask = folds.active_mask(panel, fold.train_rows)
    ret = torch.from_numpy(panel.ret[fold.train_rows])
    equal = torch.from_numpy(ev.b0_weights(panel, fold.train_rows))
    recipe = recipe_for(config, "B2")
    sim = get_simulator(mask.shape[1])
    kappa, lam = ev.kappa_of(config), config.loss.lambda_
    eps, ann = config.training.smooth_abs_eps, config.calendar.annualization
    checkpoints = sorted({recipe.epochs, 2000, 5000})
    states = train_static(
        mask,
        ret,
        replace(recipe, epochs=checkpoints[-1]),
        kappa,
        lam,
        eps,
        sim,
        checkpoints,
        grad_clip=config.training.grad_clip_norm,
    )
    model = StaticLogits(mask.shape[1])
    model.load_state_dict(states[recipe.epochs])
    with torch.no_grad():
        frozen_eval = model.weights(folds.active_mask(panel, fold.eval_rows)).numpy()
        frozen_train = model.weights(mask).numpy()
    if frozen_eval.shape != stored.shape:
        raise ValueError(f"B2 fold {fold.year}: unexpected stored weight shape")
    error = float(np.max(np.abs(frozen_eval - stored)))
    if error > 1e-12:
        raise ValueError(f"B2 fold {fold.year} refit weight discrepancy: {error:.17g}")

    def objective() -> torch.Tensor:
        return losses.mean_variance_loss(sim(model.weights(mask), ret, kappa, eps).net_returns, lam)

    def inspect() -> Row:
        with torch.no_grad():
            w = model.weights(mask)
            weights = w.numpy()
            return {
                "training_negative_ceq_exact_cost": validation_objective(
                    w, ret, kappa, lam, ann, sim
                ),
                "training_negative_ceq_smoothed_cost": float(objective()) * ann,
                "mean_l1_from_equal": float((w - equal).abs().sum(dim=1).mean()),
                "mean_l1_from_frozen": float(np.abs(weights - frozen_train).sum(axis=1).mean()),
                "max_weight": float(weights.max()),
                **_weight_metrics(weights),
            }

    trajectory = {}
    for epoch in checkpoints:
        model.load_state_dict(states[epoch])
        trajectory[epoch] = inspect()
    # Continue from the final Adam checkpoint on the same training path.
    max_iterations, max_evaluations = 500, 625
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=max_iterations,
        max_eval=max_evaluations,
        tolerance_grad=1e-10,
        tolerance_change=1e-16,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        value = objective()
        if not bool(torch.isfinite(value)):
            raise ValueError("non-finite B2 training objective")
        value.backward()  # type: ignore[no-untyped-call]
        return value

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    gradient = torch.autograd.grad(objective(), model.logits)[0]
    gradient_norm = float(torch.linalg.vector_norm(gradient))
    return {
        "requires_refit": True,
        "scope": REFIT_SCOPES["b2_convergence.json"],
        "fold": fold.year,
        "training_weeks": len(fold.train_rows),
        "recipe": {"lr": recipe.lr, "weight_decay": recipe.weight_decay, "epochs": recipe.epochs},
        "max_abs_stored_weight_difference": error,
        "frozen": trajectory[recipe.epochs],
        "converged": inspect(),
        "adam_training_trajectory": trajectory,
        "lbfgs_start_epoch": checkpoints[-1],
        "lbfgs_max_iterations": max_iterations,
        "lbfgs_max_evaluations": max_evaluations,
        "lbfgs_closure_evaluations": evaluations,
        "weekly_smoothed_objective_gradient_l2_norm": gradient_norm,
        "gradient_l2_norm_target": 1e-8,
        "gradient_target_met": gradient_norm < 1e-8,
        "objective_definition": "L-BFGS minimizes the registered smooth-cost weekly mean-variance "
        "loss; negative CEQ is annualized. Registered B2 AdamW decay "
        "applies to the frozen fit and Adam continuation.",
    }


def _learning_curves(
    source: BundleSource,
    panel: Panel,
    config: StudyConfig,
    rows: Ints,
    years: tuple[int, ...],
    paths: Mapping[str, ev.PathArrays],
    forecast: ev.TaskOutputs,
) -> tuple[float, Array, dict[int, float], float, Array, Table]:
    """Reconstruct the registered H3 yearly slopes and H4 size table from archived forecasts."""
    sizes = ev.curve_labels(config)
    seeds = config.learning_curve.seeds
    sim = get_simulator(len(panel.industries))
    cost = ev.kappa_of(config)
    floor = config.forecaster.variance_floor
    rv, active = panel.rv[rows], panel.active[rows]
    alloc, qlike = [], []
    for size in sizes:
        if size == "all":
            alloc.append(paths["A1"].net)
            f1 = forecast
        else:
            a1 = source.task("learning_curve", "A1", years, seeds, size)
            ev._require_rows(a1, rows)
            alloc.append(ev.arrays_of(ev.path(panel, ev._w(a1), rows, sim, cost)).net)
            f1 = source.task("learning_curve", "F1", years, seeds, size)
            ev._require_rows(f1, rows)
        assert f1.h_net is not None and f1.h_har is not None
        qlike.append(
            ev.weekly_qlike(rv, f1.h_net, active, floor)
            - ev.weekly_qlike(rv, f1.h_har, active, floor)
        )
    n_train = ev.training_years(panel, config, years)
    log_years = np.log2(n_train)
    year_ids = panel.year[rows].astype(np.int64)
    net, b0 = np.stack(alloc), paths["B0"].net
    boot = config.inference.bootstrap
    lam, ann = config.loss.lambda_, config.calendar.annualization
    h3_stat, h3_draws = inference.learning_curve_bootstrap(
        year_ids,
        net,
        b0,
        log_years,
        boot.draws,
        boot.mean_block,
        boot.seed,
        lam,
        ann,
    )
    yearly = {}
    for i, year in enumerate(years):
        sel = year_ids == year
        delta = -inference.ceq_np(net[:, sel], lam, ann) + inference.ceq_np(b0[sel], lam, ann)
        yearly[year] = inference.yearly_slope(delta, log_years[i])
    h4_slopes, h4_draws, delta_q = ev.h4_slope_draws(config, year_ids, np.stack(qlike), n_train)
    h4_table = ev._curve_rows(year_ids, delta_q, n_train, sizes, "dQ")
    return h3_stat, h3_draws, yearly, float(h4_slopes.mean()), h4_draws, h4_table


_TABLE_DESCRIPTIONS = {
    "precision.csv": "Registered contrasts, precision, intervals and detectable effects. "
    "H2's registered interval estimates log-variance R2. The QLIKE estimate has "
    "its own normal HAC interval. H4 uses m=1 for the standalone calculation and is descriptive. "
    "Family M intervals use the percentile rule on the registered draws.",
    "risk_aversion.csv": "CEQ at gamma 1, 3 and 5, exposures and arithmetic B0 volatility scaling.",
    "yearly_vs_equal.csv": "Annual CEQ differences against B0, sliced from continuous paths.",
    "yearly_vs_equal_summary.csv": "Year summaries and paired bootstrap intervals by subperiod.",
    "pretest_vs_test.csv": "Paired CEQ and Sharpe differences by phase and their point contrasts. "
    "Raw one-sided p-values describe positive differences.",
    "gross_vs_net.csv": "Same-cost comparisons against B0 and trading cost drag.",
    "seed_dispersion.csv": "Individual seed and ensemble path metrics. B2 and L1 use one seed. "
    "B0 and B1 are deterministic. SD is the sample SD across seeds.",
    "train_val_pretest_test.csv": "Development CEQs from the tuning subset or deterministic "
    "benchmarks, and phase CEQs from the ensemble paths. "
    "Family L train and B2 development values are unavailable.",
    "f1_logvar.csv": "Pooled log-variance R2, weekly QLIKE, HAC DM and HAR reproduction.",
    "f1_crash_weeks.csv": "Worst stored HAR and F1 QLIKE weeks, and signed shares of total losses "
    "and total F1-minus-HAR loss. Signed shares can be outside [0, 1].",
    "h4_sensitivity.json": "Year-level t and sign sensitivities for H3 and H4.",
    "family_l_mapping.csv": "Tie-free allocations at the requested and observed active counts.",
    "family_l_ridge_cancellation.json": "Within-week rank invariance and active-cell-weighted "
    "prediction variance decomposition. Common and asset "
    "variance can covary across weeks.",
    "b2_convergence.json": "One training fold's frozen and continued static-logit objectives. "
    "Weight summaries use training masks.",
}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sha256_lf(path: Path | bytes) -> str:
    """Hash a file or its already-read bytes with LF line endings."""
    data = path if isinstance(path, bytes) else path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _posthoc_provenance(root: Path, bundle: Path) -> Row:
    return {
        "bundle_manifest_sha256": _sha256(bundle / MANIFEST),
        "config_hashes": {
            path: _sha256_lf(root / path) for path in (CONFIG_PATH, FAMILY_L_CONFIG_PATH)
        },
        "lock_hashes": tables.evaluation_locks(root, family_l=True),
    }


def _read_posthoc_manifest(out: Path) -> Row | None:
    path = out / POSTHOC_MANIFEST
    if not path.exists():
        return None
    manifest: Row = json.loads(path.read_bytes())
    return manifest


def _verify_posthoc_file(path: Path, info: Row) -> None:
    if not path.is_file() or _sha256(path) != info["sha256"]:
        raise ValueError(f"post-hoc inventory mismatch: {path.name}")


def export_tuning_curves(root: Path, bundle: Path, out: Path) -> list[str]:
    """Export saved 1980–1989 development-fold scores without fitting anything."""
    root, bundle, out = root.resolve(), bundle.resolve(), out.resolve()
    _check_output_dir(root, bundle, out)
    run_names = ("tuning", "tuning_ext", "tuning_l")
    units = [root / tables.RUN_ROOT / name / "units" for name in run_names]
    if any(not path.is_dir() for path in units):
        print("skipped tuning_curves.csv: local tuning runs are absent", file=sys.stderr)
        return []
    manifest = _read_posthoc_manifest(out)
    if manifest is not None:
        for name, info in manifest["files"].items():
            _verify_posthoc_file(out / name, info)
    else:
        manifest = {**_posthoc_provenance(root, bundle), **_MANIFEST_FIELDS, "files": {}}
    rows: list[Mapping[str, Any]] = []
    revisions: dict[str, set[str]] = {name: set() for name in run_names}
    for run_name, unit_root in zip(run_names, units, strict=True):
        for path in sorted(unit_root.glob("*/*/*.npz")):
            model, fold, cell = path.parent.parent.name, path.parent.name, path.stem
            if fold != "1980":
                raise ValueError(f"unexpected tuning fold: {fold}")
            with np.load(path, allow_pickle=False) as unit:
                meta = json.loads(str(unit["__meta__"]))
                if meta.get("task") != model:
                    raise ValueError(f"unit task mismatch: {path}")
                if meta.get("git_sha"):
                    revisions[run_name].add(meta["git_sha"])
                validation = np.atleast_1d(unit["validation"])
                epochs = np.atleast_1d(unit["epochs"]) if "epochs" in unit else [None]
                train = np.atleast_1d(unit["train_value"]) if "train_value" in unit else [None]
                if len(validation) != len(epochs) or len(validation) != len(train):
                    raise ValueError(f"inconsistent tuning arrays: {path}")
                parts = cell.split("_")
                recipe = {}
                for part in parts:
                    for prefix in ("rho", "lr", "wd", "mi", "ml", "md", "mf", "a"):
                        if part.startswith(prefix):
                            recipe[prefix] = part[len(prefix) :].replace("p", ".")
                            break
                for epoch, score, value in zip(epochs, validation, train, strict=True):
                    rows.append(
                        {
                            "label": LABEL,
                            "family_run": run_name,
                            "model": model,
                            "fold": fold,
                            "cell": cell,
                            "seed": meta["seed"],
                            "epoch": epoch,
                            "validation": format(float(score), ".6g"),
                            "train_value": "" if value is None else format(float(value), ".6g"),
                            **{
                                key: recipe.get(key, "")
                                for key in ("lr", "wd", "rho", "a", "mi", "ml", "md", "mf")
                            },
                        }
                    )
    if not rows:
        raise ValueError("no tuning units found")
    out.mkdir(parents=True, exist_ok=True)
    tables._write_csv(out / _TUNING_FILE, rows)
    scope = "read from local uncommitted tuning runs, 1980-1989 development folds only, no fitting"
    provenance = "; ".join(
        f"{name} git " + ", ".join(sorted(shas)) for name, shas in revisions.items() if shas
    )
    if provenance:
        scope += "; " + provenance
    files = manifest["files"]
    files[_TUNING_FILE] = {
        "sha256": _sha256(out / _TUNING_FILE),
        "requires_refit": False,
        "scope": scope,
    }
    readme = out / "README.md"
    current = readme.read_text(encoding="utf-8") if readme.name in files else _README_HEADER
    if "## Development tuning curves" not in current:
        tables._atomic_write(readme, lambda handle: handle.write(current + _TUNING_SECTION))
    files.setdefault(readme.name, {"requires_refit": False})["sha256"] = _sha256(readme)
    tables._write_json(out / POSTHOC_MANIFEST, manifest)
    return [_TUNING_FILE, readme.name, POSTHOC_MANIFEST]


def write_posthoc(
    out: Path, results: Mapping[str, Table | Row], provenance: Mapping[str, Any]
) -> Row:
    """Write byte-stable tables and their inventory, publishing the manifest last."""
    files: dict[str, Row] = {}
    previous = _read_posthoc_manifest(out)
    if previous is not None:
        for name, info in previous["files"].items():
            path = out / name
            if name not in results and name != "README.md" and path.exists():
                _verify_posthoc_file(path, info)
                files[name] = info

    out.mkdir(parents=True, exist_ok=True)
    for name, value in results.items():
        path = out / name
        scope = REFIT_SCOPES.get(name)
        info = {"requires_refit": scope is not None}
        if isinstance(value, list):
            tables._write_csv(path, [{"label": LABEL, **row} for row in value])
        else:
            tables._write_json(path, {**value, "label": LABEL, **info})
        files[name] = {"sha256": _sha256(path), **info}
        if scope is not None:
            files[name]["scope"] = scope
    readme = (
        _README_HEADER
        + "\n"
        + "".join(f"- **{name}**. {_TABLE_DESCRIPTIONS[name]}\n" for name in results)
    )
    if _AUDIT_FILES.intersection(files):
        readme += _AUDIT_SECTION
    if _TUNING_FILE in files:
        readme += _TUNING_SECTION
    tables._atomic_write(out / "README.md", lambda handle: handle.write(readme))
    files["README.md"] = {"sha256": _sha256(out / "README.md"), "requires_refit": False}
    manifest = {**provenance, **_MANIFEST_FIELDS, "files": files}
    tables._write_json(out / POSTHOC_MANIFEST, manifest)
    return manifest


def _check_output_dir(root: Path, bundle: Path, out: Path) -> None:
    """Require an empty or post-hoc output directory disjoint from the inputs."""
    root, bundle, out = root.resolve(), bundle.resolve(), out.resolve()
    study_results = root / "results/study5"
    protected = (
        bundle,
        root / DEFAULT_BUNDLE,
        root / "configs",
        root / "docs",
        root / "data",
        root / tables.RUN_ROOT,
        *study_results.glob("final*"),
    )
    reserved_final = (
        out.is_relative_to(study_results)
        and out != study_results
        and out.relative_to(study_results).parts[0].lower().startswith("final")
    )
    if (
        root.is_relative_to(out)
        or reserved_final
        or any(
            out.is_relative_to(path.resolve()) or path.resolve().is_relative_to(out)
            for path in protected
        )
    ):
        raise ValueError("post-hoc output must be separate from inputs")
    if out.exists() and (
        not out.is_dir() or (not (out / POSTHOC_MANIFEST).is_file() and any(out.iterdir()))
    ):
        raise ValueError("post-hoc output must be empty or contain a post-hoc manifest")


def run_posthoc(root: Path, bundle: Path, out: Path) -> Row:
    """Read the verified bundle and committed study inputs, and write post-hoc tables."""
    root, bundle, out = root.resolve(), bundle.resolve(), out.resolve()
    _check_output_dir(root, bundle, out)
    source = BundleSource(bundle, root=root)
    config, lock, l_config, l_lock = tables.evaluation_config(root)
    if l_config is None or l_lock is None:
        raise ValueError("the post-hoc analyses require the frozen Family L configuration")
    excluded = tables.load_excluded(source=source, lock=lock, l_lock=l_lock, root=root)
    if excluded:
        raise ValueError(f"this post-hoc analysis requires the complete ladder: {sorted(excluded)}")
    source.validate(root, "test", config, lock, excluded, l_config, l_lock)
    torch.set_num_threads(1)
    frames = load_inputs(config, root)
    panels = {}
    path_sets: dict[str, dict[str, ev.PathArrays]] = {}
    by_phase = {}
    phase_weights = {}
    phase_rows = {}
    risk_free: dict[str, Array] = {}
    bootstrap: dict[str, Ints] = {}
    phases: tuple[Literal["pretest"], Literal["test"]] = ("pretest", "test")
    for phase in phases:
        run = ev.RUN_NAMES[phase][0]
        panel = build_panel_from_frames(*frames, config, phase=phase)
        years, rows = ev._eval_rows(panel, config, phase)
        outputs, weights = {}, {}
        for name in MODELS[2:]:
            seeds = (
                seeds_for_family_l(l_config, name, tuning=False)
                if name in l_config.tasks
                else config.training.ensemble_seeds
            )
            record = source.task(run, name, years, seeds)
            ev._require_rows(record, rows)
            outputs[name] = record
            weights[name] = ev._w(record)
        panels[phase], by_phase[phase], phase_weights[phase] = panel, outputs, weights
        phase_rows[phase], risk_free[phase] = rows, panel.rf[rows]
        path_sets[phase] = ev.build_paths(panel, config, rows, weights)
        bootstrap[phase] = ev.bootstrap_for(config, len(rows))

    panel, rows, paths = panels["test"], phase_rows["test"], path_sets["test"]
    weights = {"B0": ev.b0_weights(panel, rows), **phase_weights["test"]}
    test_folds = folds.make_folds(panel, config, "test")
    years = tuple(fold.year for fold in test_folds)
    forecast = source.task("forecaster", "F1", years, config.training.ensemble_seeds)
    ev._require_rows(forecast, rows)
    assert forecast.h_net is not None and forecast.h_har is not None
    h2 = ev.h2(panel, config, rows, forecast.h_har, forecast.h_net, bootstrap["test"])
    h3, h3_draws, h3_yearly, h4, h4_draws, h4_table = _learning_curves(
        source, panel, config, rows, years, paths, forecast
    )
    annual, annual_summary = yearly_vs_equal(config, paths, panel.year[rows].astype(np.int64))

    seed_rows = []
    b0_ceq = ev.ceq_of(config, paths["B0"].net)
    for name in MODELS:
        test_record = by_phase["test"].get(name)
        series = source.seed_series("walkforward", test_record) if test_record is not None else {}
        seed_rows.extend(
            seed_dispersion(
                config,
                name,
                test_record.seeds if test_record is not None else (),
                series,
                paths[name],
                weights.get(name),
                risk_free["test"],
                b0_ceq,
            )
        )
    tuning = {
        name: source.tuning_values(config, source.run_root / "tuning", name) for name in MODELS
    }
    tuning_panel = build_panel_from_frames(*frames, config, phase="tuning")
    dev = folds.make_folds(tuning_panel, config, "tuning")[0]
    rv, active, floor = panel.rv[rows], panel.active[rows], config.forecaster.variance_floor
    results: dict[str, Table | Row] = {
        "precision.csv": precision(
            config, l_config, paths, bootstrap["test"], h2, h3_draws, h4_draws, (h3, h4)
        ),
        "risk_aversion.csv": risk_aversion(config, paths, weights, risk_free["test"]),
        "yearly_vs_equal.csv": annual,
        "yearly_vs_equal_summary.csv": annual_summary,
        "pretest_vs_test.csv": pretest_vs_test(config, path_sets, risk_free, bootstrap),
        "gross_vs_net.csv": gross_vs_net(config, path_sets, bootstrap),
        "seed_dispersion.csv": seed_rows,
        "train_val_pretest_test.csv": train_val_pretest_test(
            config, tuning_panel, dev, tuning, path_sets
        ),
        "f1_logvar.csv": f1_logvar(
            config,
            panel,
            test_folds,
            rows,
            forecast.h_net,
            forecast.h_har,
            h2["r2_oos_log_variance"],
        ),
        "f1_crash_weeks.csv": f1_crash_weeks(
            panel.decision_date[rows],
            ev.weekly_qlike(rv, forecast.h_har, active, floor),
            ev.weekly_qlike(rv, forecast.h_net, active, floor),
        ),
        "h4_sensitivity.json": h4_sensitivity(h3_yearly, h4_table, h4),
        "family_l_mapping.csv": family_l_mapping(
            [20, 49, *map(int, np.unique(active.sum(axis=1)))],
            l_config.allocation.tilt_strength,
        ),
    }
    synthetic_ridge = ridge_rank_decomposition(
        np.array([[0.0, 1.0, -1.0], [2.0, -2.0, 0.0]]),
        np.array([-1.0, 1.0]),
        np.ones((2, 3), dtype=bool),
    )
    if synthetic_ridge["weeks_identical_ranks"] != synthetic_ridge["weeks"]:
        raise AssertionError("synthetic Ridge within-week ranks changed")
    results["family_l_ridge_cancellation.json"] = {
        "synthetic": synthetic_ridge,
        "folds": [
            family_l_ridge_cancellation(
                panel, fold, l_config, weights["L1"][panel.year[rows] == fold.year]
            )
            for fold in test_folds
            if fold.year in (2000, 2013)
        ],
    }
    first = test_folds[0]
    results["b2_convergence.json"] = b2_convergence(
        config,
        panel,
        first,
        weights["B2"][panel.year[rows] == first.year],
    )
    return write_posthoc(out, results, _posthoc_provenance(root, bundle))
