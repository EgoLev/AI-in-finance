"""Study 2 post-hoc 2B: robust static anchors over sleeves A/B/C (D-076, plans/study2-posthoc).

Post-hoc exploratory (not pre-registered); descriptive, unadjusted. Every estimate uses only the
fold's training rows (decisions whose exit precedes the test year, frozen walk.fold_masks); the
test year never enters estimation. Anchors, constant within a fold, long-only, fully invested:
Ledoit-Wolf (2004) minimum variance, Michaud resampled frozen fit_static (500 stationary-bootstrap
resamples, block 8, seed 12345 per fold; stopped if the timed projection exceeds about one hour),
inverse volatility and 1/N, versus the fitted static mix (frozen fit_static, lambda 0.5). No
neural network is trained; no sealed data is read; no frozen file is modified.

Run from any directory:  uv run --frozen python scripts/study2_posthoc/robust_static.py [--force]
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import itertools
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import psutil
import torch

from aatc.config import Protocol, load_protocol
from aatc.evaluation.inference import stationary_indices
from aatc.execution import choose_workers
from aatc.models.static import fit_static
from aatc.study2.accounting import engine
from aatc.study2.artifacts import read_arrays
from aatc.study2.inputs import BASE_ASSETS, draft, load_primary, prepare
from aatc.study2.walk import fold_masks, replay_stitched

Array = npt.NDArray[np.float64]
LOGGER = logging.getLogger("robust_static")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/study2/posthoc"
JSON_NAME = "robust_static.json"
TABLES = "robust_static_tables"
A1A = ROOT / "results/study2/releases/A1a-D067"
S1_FINAL = ROOT / "results/final"

LABEL = "Post-hoc exploratory (not pre-registered)"
INFERENCE_LABEL = "descriptive, unadjusted"
ESTIMATION_LABEL = "fold training rows only (decisions whose exit precedes the test year)"
YEARS = tuple(range(2013, 2027))
# Fixed by D-076 before any computation; never reduced or varied.
MICHAUD_RESAMPLES = 500
MICHAUD_MEAN_BLOCK = 8
MICHAUD_SEED = 12345
MICHAUD_BUDGET_SECONDS = 3600.0  # "about one hour"
ANCHORS = ("lw_min_variance", "michaud_resampled", "inverse_volatility", "equal_weight_1N")
REFERENCE = "fitted_static"


# --------------------------------------------------------------------------- pure estimators


def sleeve_returns(q: Array, r: Array) -> Array:
    """Weekly gross sleeve returns s[t,k] = Q[t,k,:] . R[t,:] (pre-cost) on supplied rows only."""
    if q.ndim != 3 or r.ndim != 2 or q.shape[0] != r.shape[0] or q.shape[2] != r.shape[1]:
        raise ValueError("Q[t,k,i] and R[t,i] must align")
    return np.asarray(np.einsum("tki,ti->tk", q, r), dtype=np.float64)


def ledoit_wolf(x: Array) -> tuple[Array, float, Array]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward the scaled identity m*I.

    Convention of the 2004 paper (and scikit-learn): demean by the sample mean, sample covariance
    S with divisor n, m = tr(S)/p, d2 = ||S - mI||^2, b2_bar = n^-2 sum_k ||x_k x_k' - S||^2,
    b2 = min(b2_bar, d2), intensity delta = b2/d2 (Frobenius norms; the 1/p normalization of
    the paper cancels in the ratio). Returns (delta*m*I + (1-delta)*S, delta, S).
    """
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("finite observations [n>=2, p] required")
    n, p = x.shape
    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / n
    m = float(np.trace(sample)) / p
    target = m * np.eye(p)
    d2 = float(((sample - target) ** 2).sum())
    outer = np.einsum("ki,kj->kij", centred, centred)
    b2_bar = float(((outer - sample) ** 2).sum()) / n**2
    delta = 1.0 if d2 == 0 else min(b2_bar, d2) / d2
    return delta * target + (1 - delta) * sample, delta, sample


def min_variance_simplex(cov: Array) -> Array:
    """Exact long-only fully invested minimum of w'Cw by enumerating every support.

    On each nonempty support the equality-constrained minimizer is C_S^-1 1 / 1'C_S^-1 1; the
    global simplex minimum is the feasible (nonnegative) candidate of lowest variance. Requires a
    positive definite C (Ledoit-Wolf output), so each candidate is unique.
    """
    p = cov.shape[0]
    if cov.shape != (p, p) or not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("symmetric positive definite covariance required")
    best: tuple[float, Array] | None = None
    for size in range(1, p + 1):
        for support in itertools.combinations(range(p), size):
            idx = list(support)
            raw = np.linalg.solve(cov[np.ix_(idx, idx)], np.ones(size))
            weights = np.zeros(p)
            weights[idx] = raw / raw.sum()
            if (weights < 0).any():
                continue
            variance = float(weights @ cov @ weights)
            if best is None or variance < best[0]:
                best = (variance, weights)
    if best is None:
        raise ValueError("no feasible support (impossible for a positive definite matrix)")
    return best[1]


def inverse_volatility(s: Array) -> Array:
    """Weights proportional to 1 / sample standard deviation (ddof=1) of each sleeve column."""
    std = s.std(axis=0, ddof=1)
    if not (std > 0).all():
        raise ValueError("every sleeve needs positive training volatility")
    inv = 1 / std
    return np.asarray(inv / inv.sum(), dtype=np.float64)


def equal_weight(k: int) -> Array:
    return np.full(k, 1 / k, dtype=np.float64)


def static_weights(q: Array, r: Array, config: Protocol, lambda_: float) -> Array:
    """Frozen Study 1 fit_static on supplied training rows, mapped to a softmax allocation."""
    logits = fit_static(torch.tensor(q), torch.tensor(r), config, lambda_)
    return np.asarray(logits.softmax(-1).numpy(), dtype=np.float64)


def fit_chunk(fit: Callable[[Array, Array], Array], q: Array, r: Array, idx: Any) -> Array:
    """One worker: fit every resample in the chunk (same row index applied to Q and R)."""
    torch.set_num_threads(1)
    return np.stack([fit(q[i], r[i]) for i in idx])


def michaud_mean(
    q: Array,
    r: Array,
    indices: npt.NDArray[np.int64],
    fit: Callable[[Array, Array], Array],
    *,
    workers: int,
    chunk: int = 25,
    backend: str = "loky",
) -> tuple[Array, Array]:
    """Mean of resampled allocations; chunks return in input order, so the mean is independent
    of the worker count (fixed summation order over resamples)."""
    from joblib import Parallel, delayed

    chunks = [indices[i : i + chunk] for i in range(0, len(indices), chunk)]
    parts = Parallel(n_jobs=workers, backend=backend)(
        delayed(fit_chunk)(fit, q, r, c) for c in chunks
    )
    allocations = np.concatenate(parts)
    if allocations.shape != (len(indices), q.shape[1]):
        raise ValueError("resample results lost or misaligned")
    return np.asarray(allocations.mean(axis=0), dtype=np.float64), allocations


def project_seconds(seconds_per_fit: float, fits: int, workers: int) -> float:
    """Wall-clock projection assuming perfect parallel scaling (an optimistic lower bound)."""
    if seconds_per_fit < 0 or fits < 0 or workers < 1:
        raise ValueError("invalid projection inputs")
    return seconds_per_fit * fits / workers


# --------------------------------------------------------------------------- frozen helpers


def load_evaluate() -> ModuleType:
    """Import (never modify) the registered evaluation helpers from scripts/study2_eval."""
    spec = importlib.util.spec_from_file_location(
        "study2_evaluate", ROOT / "scripts/study2_eval/evaluate.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("scripts/study2_eval/evaluate.py not loadable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fold_data(spec: dict[str, Any], config: Protocol, year: int) -> dict[str, Any]:
    """Mirror walk.fit_fold's data path exactly (same until/fit_end/prepare/fold_masks)."""
    end = pd.Timestamp(year=year - 1, month=12, day=31)
    until = min(pd.Timestamp(spec["data"]["cutoff"]), pd.Timestamp(year=year + 1, month=1, day=10))
    prepared = prepare(load_primary(ROOT, until), config, spec, "A1a", until=until, fit_end=end)
    train, test = fold_masks(prepared.schedule, year)
    _, q, r = prepared.batch
    selected = prepared.schedule.loc[test]
    return dict(
        year=year,
        train_q=q[train].numpy(),
        train_r=r[train].numpy(),
        test_q=q[test].numpy(),
        test_r=r[test].numpy(),
        train_rows=int(train.sum()),
        test_rows=int(test.sum()),
        train_first_exit=prepared.schedule.loc[train, "exit"].min().isoformat(),
        train_last_exit=prepared.schedule.loc[train, "exit"].max().isoformat(),
        **{
            name: selected[name].to_numpy(dtype="datetime64[ns]")
            for name in ("decision", "execution", "exit")
        },
    )


def stitched_path(
    folds: list[dict[str, Any]], weights: dict[int, Array], config: Protocol
) -> dict[str, Array]:
    """Fold-by-fold blocks into the shared replay_stitched (drift/costs continue across years),
    plus the same bound simulator's turnover and costs (net checked bitwise against the replay)."""
    blocks = [
        dict(
            allocations=np.tile(weights[f["year"]], (f["test_rows"], 1)),
            sleeves=f["test_q"],
            returns=f["test_r"],
            execution=f["execution"],
            exit=f["exit"],
        )
        for f in folds
    ]
    path = replay_stitched(blocks, config)
    _, simulator = engine(path["returns"].shape[1], path["sleeves"].shape[1])
    positions = np.einsum("tk,tki->ti", path["allocations"], path["sleeves"])
    result = simulator(
        torch.tensor(positions),
        torch.tensor(path["returns"]),
        config.costs.kappa_bps_primary / 10000,
    )
    if not np.array_equal(result.net_returns.numpy(), path["net"]):
        raise ValueError("simulator turnover replay disagrees with replay_stitched")
    return dict(
        net=path["net"],
        turnover=result.turnover.numpy(),
        costs=result.costs.numpy(),
        positions=positions,
        allocations=path["allocations"],
    )


# --------------------------------------------------------------------------- main


def main(force: bool = False) -> None:
    os.chdir(ROOT)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    json_out, table_dir = OUT / JSON_NAME, OUT / TABLES
    if (json_out.exists() or table_dir.exists()) and not force:
        raise FileExistsError("robust_static outputs exist; rerun with --force to replace")
    ev = load_evaluate()
    ledger = ev.Ledger()
    for rel in (
        "scripts/study2_posthoc/robust_static.py",
        "scripts/study2_eval/evaluate.py",
        "configs/protocol.yaml",
        "configs/study2/protocol.yaml",
        "configs/study2/protocol.lock",
        "docs/plans/study2-posthoc.md",
        "docs/study2/DECISIONS.md",
    ):
        ledger.use(ROOT / rel)
    for group in ("data/snapshot", "data/study2/risk"):
        manifest = ledger.json(ROOT / group / "manifest.json")
        for name, record in manifest["files"].items():
            ledger.use(ROOT / group / name, record["sha256"])
    config, spec = load_protocol(), draft(ROOT)
    lambda_ = float(spec["calibration"]["fixed_lambda"])
    if config.training.lambda_ != lambda_:
        raise ValueError("Study 1 lambda and Study 2 fixed lambda must agree (0.5)")
    git = ev.git_state()

    # ---------------------------------------------------------------- A1a stitched reference
    release = ledger.json(A1A / "hashes.json")["sha256"]
    a1a = read_arrays(
        ROOT, ledger.use(A1A / "stitched.npz", release["stitched.npz"]), release["stitched.npz"]
    )
    rf = a1a["rf"]
    rf_check = ev.max_abs(rf, ev.risk_free_like_finish_walk(spec, config, a1a))
    if rf_check != 0:
        raise ValueError("saved A1a rf differs from the finish_walk alignment")

    # ---------------------------------------------------------------- folds (training only)
    folds = []
    for year in YEARS:
        LOGGER.info("preparing fold %s", year)
        folds.append(fold_data(spec, config, year))
    checks: dict[str, Any] = dict(rf_max_abs_diff_saved_vs_finish_walk_recompute=rf_check)
    for key in ("decision", "execution", "exit"):
        same = np.array_equal(
            np.concatenate([f[key] for f in folds]), a1a[key].astype("datetime64[ns]")
        )
        checks[f"{key}_dates_equal_A1a_stitched"] = same
        if not same:
            raise ValueError(f"{key} dates differ from A1a stitched")
    checks["test_Q_bitwise_equal_A1a_stitched"] = bool(
        np.array_equal(np.concatenate([f["test_q"] for f in folds]), a1a["anchor::sleeves"])
    )
    checks["test_R_bitwise_equal_A1a_stitched"] = bool(
        np.array_equal(np.concatenate([f["test_r"] for f in folds]), a1a["anchor::returns"])
    )
    if not (
        checks["test_Q_bitwise_equal_A1a_stitched"] and checks["test_R_bitwise_equal_A1a_stitched"]
    ):
        raise ValueError("fold Q/R do not reproduce A1a stitched inputs")
    checks["weeks"] = len(rf)

    # ---------------------------------------------------------------- reference: fitted static
    weights: dict[str, dict[int, Array]] = {name: {} for name in (REFERENCE, *ANCHORS)}
    lw_delta: dict[int, float] = {}
    largest = max(folds, key=lambda f: f["train_rows"])
    started = time.perf_counter()
    weights[REFERENCE][largest["year"]] = static_weights(
        largest["train_q"], largest["train_r"], config, lambda_
    )
    seconds_per_fit = time.perf_counter() - started
    peak = int(psutil.Process().memory_info().rss)
    plan = choose_workers(peak, max_workers=int(config.calibration.n_jobs))
    fits = len(folds) * MICHAUD_RESAMPLES
    projected = project_seconds(seconds_per_fit, fits, plan.workers)
    rows_scaled = project_seconds(
        seconds_per_fit * sum(f["train_rows"] for f in folds) / largest["train_rows"],
        MICHAUD_RESAMPLES,
        plan.workers,
    )
    run_michaud = projected <= MICHAUD_BUDGET_SECONDS
    LOGGER.info(
        "fit_static %.1fs on %s rows; projected %.0fs with %s workers; michaud=%s",
        seconds_per_fit,
        largest["train_rows"],
        projected,
        plan.workers,
        run_michaud,
    )
    for f in folds:
        if f["year"] not in weights[REFERENCE]:
            LOGGER.info("fit_static fold %s", f["year"])
            weights[REFERENCE][f["year"]] = static_weights(
                f["train_q"], f["train_r"], config, lambda_
            )

    # ---------------------------------------------------------------- anchors
    michaud_info: dict[str, Any] = dict(
        resamples_per_fold=MICHAUD_RESAMPLES,
        mean_block=MICHAUD_MEAN_BLOCK,
        seed_per_fold=MICHAUD_SEED,
        fit="aatc.models.static.fit_static(Q[idx], R[idx], config, lambda 0.5); anchor = mean "
        "of the 500 softmax allocations",
        timing=dict(
            seconds_single_fit_static=seconds_per_fit,
            timed_fold=largest["year"],
            timed_fold_train_rows=largest["train_rows"],
            total_fits=fits,
            workers=plan.workers,
            worker_plan=dict(
                rule="aatc.execution.choose_workers (25% headroom, 1 GiB reserve, cap n_jobs 11) "
                "with peak = measured RSS of this process after the timed fit (conservative)",
                measured_peak_rss_bytes=peak,
                available_bytes=plan.available_bytes,
                total_bytes=plan.total_bytes,
                per_worker_budget_bytes=plan.per_worker_budget_bytes,
                cpu_count=os.cpu_count(),
            ),
            projected_seconds_largest_fold_rate=projected,
            projected_seconds_row_scaled=rows_scaled,
            projection_note="perfect parallel scaling assumed (optimistic); the decision uses "
            "the largest-fold rate times 14 x 500 fits divided by workers",
            budget_seconds=MICHAUD_BUDGET_SECONDS,
        ),
        executed=run_michaud,
    )
    for f in folds:
        year, s = f["year"], sleeve_returns(f["train_q"], f["train_r"])
        shrunk, delta, _ = ledoit_wolf(s)
        lw_delta[year] = delta
        weights["lw_min_variance"][year] = min_variance_simplex(shrunk)
        weights["inverse_volatility"][year] = inverse_volatility(s)
        weights["equal_weight_1N"][year] = equal_weight(s.shape[1])
        if run_michaud:
            idx = stationary_indices(
                f["train_rows"], MICHAUD_RESAMPLES, MICHAUD_MEAN_BLOCK, MICHAUD_SEED
            )
            fit = functools.partial(static_weights, config=config, lambda_=lambda_)
            weights["michaud_resampled"][year], _ = michaud_mean(
                f["train_q"], f["train_r"], idx, fit, workers=plan.workers
            )
    if not run_michaud:
        michaud_info["status"] = (
            "STOPPED before any resample fit: projected runtime exceeds about one hour (D-076 "
            "rule); count 500 not reduced; no Michaud numbers exist"
        )
    active = [n for n in (REFERENCE, *ANCHORS) if len(weights[n]) == len(folds)]
    for name in active:
        for w in weights[name].values():
            if (w < 0).any() or abs(w.sum() - 1) > 1e-12:
                raise ValueError(f"{name} weights leave the simplex")

    # ---------------------------------------------------------------- paths and checks
    paths = {name: stitched_path(folds, weights[name], config) for name in active}
    eq_net = paths["equal_weight_1N"]["net"]
    st_net = paths[REFERENCE]["net"]
    weekly = pd.read_csv(ledger.use(S1_FINAL / "weekly_returns.csv"))
    inventory = ledger.json(S1_FINAL / "artifacts.json")["sha256"]
    for name in ("weekly_returns.csv", "allocations.csv"):
        if name in inventory:
            ledger.use(S1_FINAL / name, inventory[name])
    s1_alloc = pd.read_csv(ledger.use(S1_FINAL / "allocations.csv"))
    s1_static = s1_alloc.loc[s1_alloc.policy == "static_optimal", ["A", "B", "C"]].to_numpy()
    checks["weekly_csv_dates_equal_A1a"] = bool(
        (pd.to_datetime(weekly.execution).to_numpy() == a1a["execution"]).all()
    )
    reproduction = dict(
        equal_weight_net_vs_A1a_anchor_net_max_abs=ev.max_abs(eq_net, a1a["anchor::net"]),
        equal_weight_net_bitwise_equal_A1a_anchor=bool(np.array_equal(eq_net, a1a["anchor::net"])),
        equal_weight_net_vs_study1_ew_max_abs=ev.max_abs(eq_net, weekly["ew"].to_numpy()),
        fitted_static_alloc_vs_A1a_diagnostic_static_max_abs=ev.max_abs(
            paths[REFERENCE]["allocations"], a1a["diagnostic_static-0::allocations"]
        ),
        fitted_static_net_vs_A1a_diagnostic_static_net_max_abs=ev.max_abs(
            st_net, a1a["diagnostic_static-0::net"]
        ),
        fitted_static_net_bitwise_equal_A1a_diagnostic_static=bool(
            np.array_equal(st_net, a1a["diagnostic_static-0::net"])
        ),
        fitted_static_net_vs_study1_static_optimal_max_abs=ev.max_abs(
            st_net, weekly["static_optimal"].to_numpy()
        ),
        fitted_static_alloc_vs_study1_static_optimal_alloc_max_abs=(
            ev.max_abs(paths[REFERENCE]["allocations"], s1_static)
            if s1_static.shape == paths[REFERENCE]["allocations"].shape
            else None
        ),
        rf_vs_study1_risk_free_max_abs=ev.max_abs(rf, weekly["risk_free"].to_numpy()),
    )
    reproduced_s1 = reproduction["fitted_static_net_vs_study1_static_optimal_max_abs"] <= 1e-12
    reference_note = (
        "fitted static = frozen fit_static on the A1a fold training rows (lambda 0.5); "
        + (
            "it reproduces Study 1 static_optimal within 1e-12"
            if reproduced_s1
            else "it does NOT reproduce Study 1 results/final static_optimal within 1e-12; the "
            "comparison reference is the D-076 definition (fit_static on the same A1a training "
            "rows, identical to the A1a fresh diagnostic static); Study 1 static_optimal "
            "differences are reported above"
        )
    )

    # ---------------------------------------------------------------- metrics and contrasts
    days = float((a1a["exit"][-1] - a1a["execution"][0]) / np.timedelta64(1, "D"))
    levels = {
        name: ev.levels(paths[name], rf, config, days, BASE_ASSETS, paths[name]["allocations"])
        for name in active
    }
    src = "scripts/study2_posthoc/robust_static.py stitched replay (A1a dates, rf, 5 bp)"
    contrasts = {
        f"{name} - {REFERENCE}": ev.contrast(
            paths[name]["net"],
            st_net,
            rf,
            config,
            source=src,
            label=f"{LABEL}; {INFERENCE_LABEL}: {name} minus fitted static mix",
        )
        for name in active
        if name != REFERENCE
    }
    per_fold = [
        dict(
            year=f["year"],
            anchor=name,
            w_A=weights[name][f["year"]][0],
            w_B=weights[name][f["year"]][1],
            w_C=weights[name][f["year"]][2],
            train_rows=f["train_rows"],
            train_first_exit=f["train_first_exit"],
            train_last_exit=f["train_last_exit"],
            test_rows=f["test_rows"],
            lw_shrinkage_intensity=lw_delta[f["year"]] if name == "lw_min_variance" else None,
        )
        for f in folds
        for name in active
    ]

    payload = dict(
        label=LABEL,
        inference=INFERENCE_LABEL
        + "; no multiplicity family; no claim of confirmed significance (D-076)",
        estimation=ESTIMATION_LABEL,
        design="docs/plans/study2-posthoc.md section 2B; docs/study2/DECISIONS.md D-076",
        git=git,
        inputs_sha256=dict(sorted(ledger.hashes.items())),
        conventions=dict(
            sleeve_return="s[t,k] = Q[t,k,:] . R[t,:] (gross, pre-cost), training rows only",
            ledoit_wolf="LW 2004 toward m*I, m = tr(S)/p; demeaned, divisor n; closed-form "
            "intensity min(b2_bar, d2)/d2",
            min_variance="exact support enumeration over the 3-sleeve simplex",
            inverse_volatility="1/std (ddof=1) normalized to sum 1",
            simulation="aatc.study2.walk.replay_stitched with fold blocks (drift and costs "
            "continue across years), kappa 5 bp, A1a dates and rf",
            metrics="aatc.evaluation.metrics.path_metrics via scripts/study2_eval/evaluate.levels",
            contrasts="scripts/study2_eval/evaluate.contrast: bootstrap_pair, 5000 draws, seed "
            "12345, block 8 registered + 4/13 sensitivity, percentile 95% CI, centred p = "
            "(1+#{|d*-d^|>=|d^|})/(5000+1)",
            lambda_=lambda_,
            calendar_days=days,
        ),
        folds=[
            dict(
                year=f["year"],
                train_rows=f["train_rows"],
                train_first_exit=f["train_first_exit"],
                train_last_exit=f["train_last_exit"],
                test_rows=f["test_rows"],
            )
            for f in folds
        ],
        michaud=michaud_info,
        anchors_reported=active,
        reference=dict(name=REFERENCE, note=reference_note),
        checks=checks,
        reproduction=reproduction,
        levels=levels,
        contrasts_vs_fitted_static=contrasts,
        per_fold_weights=per_fold,
    )
    tables = {
        "levels": pd.DataFrame([dict(anchor=k, **v) for k, v in levels.items()]),
        "contrasts": pd.DataFrame(ev.contrast_rows("robust_static_vs_fitted_static", contrasts)),
        "fold_weights": pd.DataFrame(per_fold),
    }
    for table in tables.values():
        table.insert(0, "posthoc_label", f"{LABEL}; {INFERENCE_LABEL}; {ESTIMATION_LABEL}")
    if (json_out.exists() or table_dir.exists()) and not force:
        raise FileExistsError("robust_static outputs appeared during the run; use --force")
    table_dir.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(ev.clean(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, table in tables.items():
        table.to_csv(table_dir / f"{name}.csv", index=False, lineterminator="\n")
    LOGGER.info("wrote %s and %s", json_out, table_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    main(parser.parse_args().force)
