"""Synthetic-only oracle power calibration for Study 5 positive control (D-118).

Evaluates theoretical oracles that know the planted signal on synthetic panels only (never
reads real market, industry, or macro data) using the exact Study 5 synthetic generator,
5 bp portfolio simulator, and paired stationary bootstrap (5,000 draws, mean block 8,
seed 12345). Writes deterministic JSON evidence to `docs/study5/oracle-power-D118.json`.

    uv run python scripts/study5_oracle_power.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5 import inference, synthetic  # noqa: E402
from aatc.study5.config import StudyConfig, load_config  # noqa: E402
from aatc.study5.simulator import get_simulator  # noqa: E402

_Floats = NDArray[np.float64]

DEFAULT_ICS: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12)
BETA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0)
OUTPUT_PATH = ROOT / "docs" / "study5" / "oracle-power-D118.json"


def project_simplex(values: _Floats) -> _Floats:
    """Euclidean projection of each row onto the probability simplex (Duchi et al. 2008)."""
    ordered = np.sort(values, axis=1)[:, ::-1]
    cssv = np.cumsum(ordered, axis=1) - 1.0
    indices = np.arange(1, values.shape[1] + 1, dtype=np.float64)
    cond = ordered - cssv / indices > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(values.shape[0]), rho] / (rho + 1)
    return np.maximum(values - theta[:, None], 0.0)


def exact_ceq_simplex_weights(z: _Floats, planted_ic: float, sigma_w: float, lam: float) -> _Floats:
    """Single-period CEQ maximizer of `a' mu - lam * sigma_w^2 * ||a||^2` on the simplex."""
    mu = planted_ic * sigma_w * z
    unconstrained = mu / (2.0 * lam * (sigma_w**2))
    return project_simplex(unconstrained)


def softmax_rows(scores: _Floats) -> _Floats:
    """Row-wise numerically stable softmax."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=1, keepdims=True), dtype=np.float64)


def top1_weights(scores: _Floats) -> _Floats:
    """Put weight 1 on the single highest-scoring asset per week."""
    out = np.zeros_like(scores, dtype=np.float64)
    out[np.arange(scores.shape[0]), np.argmax(scores, axis=1)] = 1.0
    return out


def binomial_tail(n: int, k: int, p: float) -> float:
    """Exact probability `P(Binom(n, p) >= k)`."""
    return float(sum(math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1)))


def _config_with_ic(config: StudyConfig, planted_ic: float) -> StudyConfig:
    gen = config.controls.generator.model_copy(update={"planted_ic": planted_ic})
    ctl = config.controls.model_copy(update={"generator": gen})
    return config.model_copy(update={"controls": ctl})


def _extract_train_test(
    replicate: int, config: StudyConfig
) -> tuple[_Floats, _Floats, _Floats, _Floats, _Floats, _Floats, _Floats]:
    """Generate synthetic `planted_alloc` and extract embargoed train and test arrays.

    Timing: week `w` has decision day `5w + 4`, execution day `5w + 5`, holding window
    `5w + 6 .. 5w + 10`. Embargo removes training rows whose exit is within
    `split.embargo_trading_days` of the first test decision day.
    """
    data = synthetic.make_dataset("planted_alloc", replicate, config)
    gen = config.controls.generator
    dpw = gen.days_per_week
    sigma_w = gen.daily_vol * math.sqrt(dpw)
    scale = gen.planted_ic * sigma_w
    w0 = gen.warmup_weeks
    n_train = config.controls.train_weeks
    n_test = config.controls.test_weeks
    window = config.features.return_windows[1]
    daily = data.industries.to_numpy(dtype=np.float64)

    first_test_dec = dpw * (w0 + n_train) + dpw - 1
    embargo_limit = first_test_dec - config.split.embargo_trading_days
    train_weeks = [w for w in range(w0, w0 + n_train) if dpw * w + 2 * dpw < embargo_limit]
    test_weeks = list(range(w0 + n_train, w0 + n_train + n_test))

    def build_slice(weeks: list[int]) -> tuple[_Floats, _Floats, _Floats]:
        z_arr = data.drift[weeks] / scale
        ret_arr = np.empty((len(weeks), config.controls.assets), dtype=np.float64)
        rank_arr = np.empty_like(ret_arr)
        n_assets = config.controls.assets
        for row, w in enumerate(weeks):
            dec = dpw * w + dpw - 1
            exc = dec + 1
            ext = exc + dpw
            ret_arr[row] = (1.0 + daily[exc + 1 : ext + 1]).prod(axis=0) - 1.0
            cum = (1.0 + daily[dec + 1 - window : dec + 1]).prod(axis=0) - 1.0
            order = np.argsort(cum, kind="mergesort")
            ranks = np.empty(n_assets, dtype=np.float64)
            sorted_vals = cum[order]
            start = 0
            while start < n_assets:
                stop = start
                while stop + 1 < n_assets and sorted_vals[stop + 1] == sorted_vals[start]:
                    stop += 1
                ranks[order[start : stop + 1]] = 0.5 * (start + stop)
                start = stop + 1
            rank_arr[row] = ranks / (n_assets - 1) - 0.5
        return z_arr, rank_arr, ret_arr

    z_tr, r_tr, ret_tr = build_slice(train_weeks)
    z_te, r_te, ret_te = build_slice(test_weeks)
    sim = get_simulator(config.controls.assets)
    kappa = config.loss.kappa_bps / 10_000.0
    equal_t = torch.full(
        (len(test_weeks), config.controls.assets), 1.0 / config.controls.assets, dtype=torch.float64
    )
    with torch.no_grad():
        r_equal = sim(equal_t, torch.from_numpy(ret_te), kappa, None).net_returns.numpy()
    return z_tr, r_tr, ret_tr, z_te, r_te, ret_te, np.asarray(r_equal, dtype=np.float64)


def _evaluate_weights(
    weights: _Floats,
    ret_test: _Floats,
    r_equal: _Floats,
    indices: NDArray[np.int64],
    config: StudyConfig,
) -> tuple[float, float, float, float]:
    sim = get_simulator(weights.shape[1])
    kappa = config.loss.kappa_bps / 10_000.0
    lam = config.loss.lambda_
    ann = float(config.calendar.annualization)
    with torch.no_grad():
        res = sim(
            torch.from_numpy(np.ascontiguousarray(weights, dtype=np.float64)),
            torch.from_numpy(ret_test),
            kappa,
            None,
        )
    r_model = np.asarray(res.net_returns.numpy(), dtype=np.float64)
    draws = inference.paired_ceq_delta_draws(r_model, r_equal, indices, lam, ann)
    delta = float(inference.ceq_np(r_model, lam, ann) - inference.ceq_np(r_equal, lam, ann))
    p_val = inference.percentile_p_le(draws)
    l1 = float(np.abs(weights - 1.0 / weights.shape[1]).sum(axis=1).mean())
    turnover = float(res.turnover.mean().item())
    return delta, p_val, l1, turnover


def _fit_1param_beta(r_train: _Floats, ret_train: _Floats, config: StudyConfig) -> float:
    sim = get_simulator(r_train.shape[1])
    kappa = config.loss.kappa_bps / 10_000.0
    lam = config.loss.lambda_
    ann = float(config.calendar.annualization)
    ret_t = torch.from_numpy(ret_train)
    best_beta = BETA_GRID[0]
    best_ceq = -math.inf
    for beta in BETA_GRID:
        w_t = torch.from_numpy(softmax_rows(beta * r_train))
        with torch.no_grad():
            net = sim(w_t, ret_t, kappa, None).net_returns.numpy()
        val = float(inference.ceq_np(net, lam, ann))
        if val > best_ceq:
            best_ceq = val
            best_beta = beta
    return best_beta


def _summarise(rows: list[tuple[float, float, float, float]], alpha: float) -> dict[str, float]:
    arr = np.asarray(rows, dtype=np.float64)
    pass_rate = float(np.mean(arr[:, 1] < alpha))
    return {
        "n_replicates": len(rows),
        "pass_rate": pass_rate,
        "p_pass_16_of_20": binomial_tail(20, 16, pass_rate),
        "mean_delta_ceq": float(arr[:, 0].mean()),
        "sd_delta_ceq": float(arr[:, 0].std(ddof=1)) if len(rows) > 1 else 0.0,
        "median_p": float(np.median(arr[:, 1])),
        "mean_l1": float(arr[:, 2].mean()),
        "mean_turnover": float(arr[:, 3].mean()),
    }


def run_oracle_power(
    config: StudyConfig,
    ics: tuple[float, ...] = DEFAULT_ICS,
    replicates: int = 100,
) -> dict[str, Any]:
    """Estimate synthetic oracle power across `ics` for 20-replicate and full sets."""
    boot = config.inference.bootstrap
    indices = inference.bootstrap_indices(
        config.controls.test_weeks, boot.draws, float(boot.mean_block), boot.seed
    )
    gen = config.controls.generator
    sigma_w = gen.daily_vol * math.sqrt(gen.days_per_week)
    alpha = config.inference.alpha
    control_reps = min(config.controls.replicates, replicates)
    results: dict[str, Any] = {}

    for ic in ics:
        cfg_ic = _config_with_ic(config, ic)
        oracle_rows: dict[str, list[tuple[float, float, float, float]]] = {
            "exact_ceq_simplex": [],
            "top1_argmax": [],
            "softmax_4_rank21d": [],
            "trained_1param_softmax_rank21d": [],
        }
        chosen_betas: list[float] = []
        for rep in range(replicates):
            _z_tr, r_tr, ret_tr, z_te, r_te, ret_te, r_eq = _extract_train_test(rep, cfg_ic)
            beta = _fit_1param_beta(r_tr, ret_tr, cfg_ic)
            chosen_betas.append(beta)
            candidates = {
                "exact_ceq_simplex": exact_ceq_simplex_weights(
                    z_te, ic, sigma_w, cfg_ic.loss.lambda_
                ),
                "top1_argmax": top1_weights(z_te),
                "softmax_4_rank21d": softmax_rows(4.0 * r_te),
                "trained_1param_softmax_rank21d": softmax_rows(beta * r_te),
            }
            for name, weights in candidates.items():
                oracle_rows[name].append(_evaluate_weights(weights, ret_te, r_eq, indices, cfg_ic))
        results[f"{ic:.2f}"] = {
            "planted_ic": ic,
            "all_replicates": {name: _summarise(rows, alpha) for name, rows in oracle_rows.items()},
            "control_20_replicates": {
                name: _summarise(rows[:control_reps], alpha) for name, rows in oracle_rows.items()
            },
            "trained_1param_median_beta": float(np.median(chosen_betas)),
            "trained_1param_mean_beta": float(np.mean(chosen_betas)),
        }

    return {
        "purpose": "Synthetic-only oracle power calibration for Study 5 positive control (D-118)",
        "real_data_used": False,
        "replicates": replicates,
        "control_replicates": control_reps,
        "seed_start": config.controls.seed_start,
        "assets": config.controls.assets,
        "train_weeks": config.controls.train_weeks,
        "test_weeks": config.controls.test_weeks,
        "daily_vol": gen.daily_vol,
        "kappa_bps": config.loss.kappa_bps,
        "lambda": config.loss.lambda_,
        "alpha": alpha,
        "positive_min_pass_fraction": config.controls.positive_min_pass_fraction,
        "bootstrap": {
            "draws": boot.draws,
            "mean_block": boot.mean_block,
            "seed": boot.seed,
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error("replicates must be at least 2")
    config = load_config(ROOT / "configs" / "study5.yaml")
    report = run_oracle_power(config, DEFAULT_ICS, args.replicates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(
        (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    )
    sys.stdout.write(
        "IC    | Exact CEQ Oracle (100r / 20r) | P(>=16/20) | Top-1 (100r) | 1-param CEQ (100r)\n"
    )
    for key, entry in report["results"].items():
        all_r = entry["all_replicates"]
        c20 = entry["control_20_replicates"]
        ex = all_r["exact_ceq_simplex"]
        ex20 = c20["exact_ceq_simplex"]
        t1 = all_r["top1_argmax"]
        p1 = all_r["trained_1param_softmax_rank21d"]
        sys.stdout.write(
            f"{key}  | {ex['pass_rate']:5.1%} / {ex20['pass_rate']:5.1%} "
            f"(dCEQ {ex['mean_delta_ceq']:+.4f}) | {ex['p_pass_16_of_20']:9.1%} | "
            f"{t1['pass_rate']:11.1%} | {p1['pass_rate']:16.1%}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
