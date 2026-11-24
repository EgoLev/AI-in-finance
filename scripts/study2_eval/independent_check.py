"""Independent numpy-only recomputation of Study 2 A1a/K estimands and forecast accuracy.

Deliberately imports nothing from ``aatc``. Definitions were read from docs/study2/PROTOCOL.md
(sections 4 and 6) and the frozen sources only to match the registered formulas and RNG call
order; all code here is written separately. Reads only released/committed run outputs, never
sealed market data. Writes results/study2/evaluation/independent_check.json (refuses to
overwrite unless --force).

Usage: uv run --frozen python scripts/study2_eval/independent_check.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
A1A_NPZ = ROOT / "results/study2/releases/A1a-D067/stitched.npz"
A1A_BLOCKED = ROOT / "results/study2/runs/A1a/BLOCKED.json"
A1A_HASHES = ROOT / "results/study2/releases/A1a-D067/hashes.json"
K_NPZ = ROOT / "results/study2/runs/K/stitched.npz"
K_DONE = ROOT / "results/study2/runs/K/DONE.json"
FE_DIR = ROOT / "results/study2/runs/forecaster-evaluation"
FE_DONE = FE_DIR / "DONE.json"
CFG_BASE = ROOT / "configs/protocol.yaml"
CFG_S2 = ROOT / "configs/study2/protocol.yaml"
OUT = ROOT / "results/study2/evaluation/independent_check.json"


# ---------------------------------------------------------------- helpers


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def diff(mine: float, ref: float) -> dict[str, float]:
    a = abs(mine - ref)
    return {"mine": mine, "registered": ref, "abs_diff": a, "rel_diff": a / abs(ref) if ref else a}


# ---------------------------------------------------------------- estimands


def estimands(r: np.ndarray, rf: np.ndarray, periods_per_year: int, lam: float) -> np.ndarray:
    """Return [..., 2] = (annualized Sharpe of r-rf, annualized CEQ of r) along the last axis.

    Sharpe = mean(r-rf)/sd(r-rf, n-1) * sqrt(P); CEQ = P*(mean(r) - lam*var(r, n-1)).
    """
    n = r.shape[-1]
    x = r - rf
    mx = np.sum(x, axis=-1) / n
    sx = np.sqrt(np.sum((x - mx[..., None]) ** 2, axis=-1) / (n - 1))
    mr = np.sum(r, axis=-1) / n
    vr = np.sum((r - mr[..., None]) ** 2, axis=-1) / (n - 1)
    sharpe = mx / sx * math.sqrt(periods_per_year)
    ceq = periods_per_year * (mr - lam * vr)
    return np.stack([sharpe, ceq], axis=-1)


def stationary_bootstrap_index(n: int, draws: int, block: float, seed: int) -> np.ndarray:
    """Circular stationary bootstrap indices with the registered RNG draw order.

    Draw order (must match registration): uniforms U[draws, n] -> restart flag U < 1/block;
    then integer starts S[draws, n] in [0, n). Position 0 always takes S[:, 0]; position t
    continues (prev + 1) mod n unless restart[t]. Vectorized: for each t find the most recent
    restart position s <= t (position 0 counts as a restart) and set idx = (S[s] + t - s) mod n.
    """
    gen = np.random.default_rng(seed)
    restart = gen.random((draws, n)) < 1.0 / block
    starts = gen.integers(0, n, size=(draws, n))
    restart[:, 0] = True
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, t[None, :], 0), axis=1)
    base = np.take_along_axis(starts, last, axis=1)
    return (base + (t[None, :] - last)) % n


def linear_quantile(sorted_vals: np.ndarray, q: float) -> np.ndarray:
    """Hyndman-Fan type 7 quantile of pre-sorted values along axis 0."""
    pos = q * (sorted_vals.shape[0] - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, sorted_vals.shape[0] - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def contrast(
    model: np.ndarray,
    bench: np.ndarray,
    rf: np.ndarray,
    *,
    ppy: int,
    lam: float,
    draws: int,
    seed: int,
    blocks: list[int],
) -> dict[str, Any]:
    point = estimands(model, rf, ppy, lam) - estimands(bench, rf, ppy, lam)
    out: dict[str, Any] = {
        "delta_sharpe": float(point[0]),
        "delta_ceq": float(point[1]),
        "bootstrap": {},
    }
    for b in blocks:
        idx = stationary_bootstrap_index(len(model), draws, b, seed)
        boot = estimands(model[idx], rf[idx], ppy, lam) - estimands(bench[idx], rf[idx], ppy, lam)
        if not np.isfinite(boot).all():
            raise ValueError("nonfinite bootstrap estimand")
        srt = np.sort(boot, axis=0)
        lo, hi = linear_quantile(srt, 0.025), linear_quantile(srt, 0.975)
        exceed = (np.abs(boot - point[None, :]) >= np.abs(point)[None, :]).sum(axis=0)
        p = (1 + exceed) / (draws + 1)
        out["bootstrap"][f"block_{b}"] = {
            "CI95_sharpe": [float(lo[0]), float(hi[0])],
            "CI95_ceq": [float(lo[1]), float(hi[1])],
            "p_centered_sharpe": float(p[0]),
            "p_centered_ceq": float(p[1]),
            "boot_mean_sharpe": float(boot[:, 0].mean()),
            "boot_mean_ceq": float(boot[:, 1].mean()),
        }
    return out


# ---------------------------------------------------------------- forecasts


def losses(y_raw: np.ndarray, h_raw: np.ndarray, floor: float) -> dict[str, np.ndarray]:
    if (y_raw < 0).any() or (h_raw < 0).any() or not np.isfinite(h_raw).all():
        raise ValueError("invalid variance arrays")
    y = np.maximum(y_raw, floor)
    h = np.maximum(h_raw, floor)
    u = y / h
    return {"QLIKE": u - np.log(u) - 1.0, "MSE-log-variance": (np.log(y) - np.log(h)) ** 2}


def newey_west_dm(d: np.ndarray, lag: int) -> dict[str, float]:
    """DM statistic: mean of d, Bartlett HAC long-run variance (1/n autocovariances)."""
    n = d.size
    m = d.sum() / n
    c = d - m
    gam = np.array([np.dot(c[k:], c[: n - k]) / n for k in range(lag + 1)])
    w = 1.0 - np.arange(lag + 1) / (lag + 1.0)
    lrv = gam[0] + 2.0 * float(np.dot(w[1:], gam[1:]))
    se = math.sqrt(max(lrv, 0.0) / n)
    z = m / se if se > 0 else math.inf
    p = math.erfc(abs(z) / math.sqrt(2.0)) if se > 0 else (1.0 if m == 0 else 0.0)
    return {"mean_loss_difference": float(m), "HAC_SE": se, "z": float(z), "p": p}


def holm_adjust(p: list[float]) -> list[float]:
    m = len(p)
    order = sorted(range(m), key=lambda i: (p[i], i))
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT} exists; use --force to overwrite", file=sys.stderr)
        return 1

    base = yaml.safe_load(CFG_BASE.read_text("utf-8"))
    s2 = yaml.safe_load(CFG_S2.read_text("utf-8"))
    bs = base["evaluation"]["bootstrap"]
    ppy = int(base["evaluation"]["annualization"])
    lam = float(s2["calibration"]["fixed_lambda"])
    floor = float(s2["risk"]["variance_floor"])
    fe = s2["forecast_evaluation"]
    dm_lag = int(fe["DM_HAC_lag"])
    blocks = [int(bs["mean_block"]), *map(int, bs["block_sensitivity"])]
    draws, seed = int(bs["draws"]), int(bs["seed"])
    assert (blocks, draws, seed, ppy, lam, floor, dm_lag) == (
        [8, 4, 13],
        5000,
        12345,
        52,
        0.5,
        1e-12,
        4,
    ), "unexpected registered configuration"
    kw = dict(ppy=ppy, lam=lam, draws=draws, seed=seed, blocks=blocks)

    unit_files = sorted(FE_DIR.glob("units/*/arrays.npz"), key=lambda p: int(p.parent.name))
    inputs = [A1A_NPZ, A1A_BLOCKED, A1A_HASHES, K_NPZ, K_DONE, FE_DONE, CFG_BASE, CFG_S2]
    report: dict[str, Any] = {
        "script": "scripts/study2_eval/independent_check.py",
        "imports_from_aatc": False,
        "git_head": git("rev-parse", "HEAD"),
        "git_dirty_paths": git("status", "--porcelain").splitlines(),
        "numpy_version": np.__version__,
        "input_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in inputs + unit_files
        },
        "config": {
            "blocks": blocks,
            "draws": draws,
            "seed": seed,
            "annualization": ppy,
            "lambda": lam,
            "CI_quantiles": [0.025, 0.975],
            "variance_floor": floor,
            "DM_HAC_lag": dm_lag,
        },
    }
    hashes = json.loads(A1A_HASHES.read_text("utf-8"))
    k_done = json.loads(K_DONE.read_text("utf-8"))
    report["artifact_hash_checks"] = {
        "A1a_stitched_matches_release_hashes": json.dumps(hashes).find(
            report["input_sha256"]["results/study2/releases/A1a-D067/stitched.npz"]
        )
        >= 0,
        "K_stitched_matches_DONE": report["input_sha256"]["results/study2/runs/K/stitched.npz"]
        == k_done["stitched_sha256"],
    }

    max_abs: dict[str, float] = {}

    # ---- A1a
    a = np.load(A1A_NPZ)
    rf_a = a["rf"]
    names_a = sorted(k[: -len("::net")] for k in a.files if k.endswith("::net"))
    levels_a = {n: estimands(a[n + "::net"], rf_a, ppy, lam) for n in names_a}
    blocked = json.loads(A1A_BLOCKED.read_text("utf-8"))["scores"]
    lvl_cmp = {}
    for n in names_a:
        ref = blocked[n]
        lvl_cmp[n] = {
            "sharpe": diff(float(levels_a[n][0]), ref[0]),
            "ceq": diff(float(levels_a[n][1]), ref[1]),
        }
    max_abs["A1a_levels_vs_BLOCKED_scores"] = max(
        max(v["sharpe"]["abs_diff"], v["ceq"]["abs_diff"]) for v in lvl_cmp.values()
    )
    report["A1a"] = {
        "n_periods": int(rf_a.size),
        "levels_vs_runs_A1a_BLOCKED_scores": lvl_cmp,
        "primary_transformer_minus_anchor": contrast(
            a["transformer::net"], a["anchor::net"], rf_a, **kw
        ),
        "registered_primary_CI": None,
        "note": "A1a release has evaluation pending; no registered CI/p exists to compare.",
    }

    # ---- K
    k = np.load(K_NPZ)
    rf_k = k["rf"]
    names_k = sorted(x[: -len("::net")] for x in k.files if x.endswith("::net"))
    lvl_k = {}
    for n in names_k:
        e = estimands(k[n + "::net"], rf_k, ppy, lam)
        ref = k_done["scores"][n]
        lvl_k[n] = {"sharpe": diff(float(e[0]), ref[0]), "ceq": diff(float(e[1]), ref[1])}
    max_abs["K_levels_vs_DONE_scores"] = max(
        max(v["sharpe"]["abs_diff"], v["ceq"]["abs_diff"]) for v in lvl_k.values()
    )
    k_tr = contrast(k["transformer::net"], k["anchor::net"], rf_k, **kw)
    k_li = contrast(k["linear::net"], k["anchor::net"], rf_k, **kw)
    reg = k_done["primary_CI"]  # [[q025_sharpe, q025_ceq], [q975_sharpe, q975_ceq]]
    b8 = k_tr["bootstrap"]["block_8"]
    ci_cmp = {
        "sharpe_lo": diff(b8["CI95_sharpe"][0], reg[0][0]),
        "sharpe_hi": diff(b8["CI95_sharpe"][1], reg[1][0]),
        "ceq_lo": diff(b8["CI95_ceq"][0], reg[0][1]),
        "ceq_hi": diff(b8["CI95_ceq"][1], reg[1][1]),
    }
    max_abs["K_primary_CI_vs_DONE"] = max(v["abs_diff"] for v in ci_cmp.values())
    report["K"] = {
        "n_periods": int(rf_k.size),
        "levels_vs_DONE_scores": lvl_k,
        "transformer_minus_anchor": k_tr,
        "linear_minus_anchor": k_li,
        "primary_CI_block8_vs_DONE": ci_cmp,
    }

    # ---- forecasts
    units = [np.load(p) for p in unit_files]
    years = [int(u["forecast_year"]) for u in units]
    assets, methods = list(fe["assets"]), ["EWMA", "HAR-RV", "LSTM"]
    fe_done = json.loads(FE_DONE.read_text("utf-8"))
    reg_scores = {(s["asset"], s["method"]): s for s in fe_done["scores"]}
    reg_annual = {(s["year"], s["asset"], s["method"]): s for s in fe_done["annual_scores"]}
    reg_tests = {(t["asset"], t["method"], t["loss"]): t for t in fe_done["tests"]}
    pooled, annual, tests = [], [], []
    pooled_mean: dict[str, dict[str, list[float]]] = {m: {"QLIKE": [], "MSE": []} for m in methods}
    for asset in assets:
        dates = np.concatenate([u[asset + "::dates"] for u in units])
        if not (np.diff(dates) > 0).all():
            raise ValueError(f"{asset} dates not strictly increasing across years")
        y = np.concatenate([u[asset + "::realized"] for u in units])
        L = {
            m: losses(y, np.concatenate([u[asset + "::" + m] for u in units]), floor)
            for m in methods
        }
        for m in methods:
            q, mse = float(L[m]["QLIKE"].mean()), float(L[m]["MSE-log-variance"].mean())
            pooled_mean[m]["QLIKE"].append(q)
            pooled_mean[m]["MSE"].append(mse)
            r = reg_scores[(asset, m)]
            pooled.append(
                {
                    "asset": asset,
                    "method": m,
                    "n": int(y.size),
                    "QLIKE": diff(q, r["QLIKE"]),
                    "MSE-log-variance": diff(mse, r["MSE-log-variance"]),
                }
            )
            for yr, u in zip(years, units, strict=True):
                lu = losses(u[asset + "::realized"], u[asset + "::" + m], floor)
                ra = reg_annual[(yr, asset, m)]
                annual.append(
                    {
                        "year": yr,
                        "asset": asset,
                        "method": m,
                        "n": int(lu["QLIKE"].size),
                        "QLIKE": diff(float(lu["QLIKE"].mean()), ra["QLIKE"]),
                        "log_MSE": diff(float(lu["MSE-log-variance"].mean()), ra["log_MSE"]),
                    }
                )
        for m in ("LSTM", "EWMA"):
            for loss in ("QLIKE", "MSE-log-variance"):
                t = newey_west_dm(L[m][loss] - L["HAR-RV"][loss], dm_lag)
                rt = reg_tests[(asset, m, loss)]
                tests.append(
                    {
                        "asset": asset,
                        "method": m,
                        "loss": loss,
                        "z": t["z"],
                        **{
                            key: diff(t[key], rt[key])
                            for key in ("mean_loss_difference", "HAC_SE", "p")
                        },
                        "_ref_holm": rt["Holm_p"],
                    }
                )
    holm = holm_adjust([t["p"]["mine"] for t in tests])
    for t, h in zip(tests, holm, strict=True):
        t["Holm_p"] = diff(h, t.pop("_ref_holm"))
    max_abs["forecast_pooled_scores"] = max(
        max(s["QLIKE"]["abs_diff"], s["MSE-log-variance"]["abs_diff"]) for s in pooled
    )
    max_abs["forecast_annual_scores"] = max(
        max(s["QLIKE"]["abs_diff"], s["log_MSE"]["abs_diff"]) for s in annual
    )
    max_abs["DM_tests_QLIKE"] = max(
        max(t[x]["abs_diff"] for x in ("mean_loss_difference", "HAC_SE", "p"))
        for t in tests
        if t["loss"] == "QLIKE"
    )
    max_abs["DM_tests_all_incl_Holm"] = max(
        max(t[x]["abs_diff"] for x in ("mean_loss_difference", "HAC_SE", "p", "Holm_p"))
        for t in tests
    )
    report["forecast"] = {
        "assumption": (
            "stored ::realized is the settled next-5-day sum of squared daily log total returns "
            "(exp of the floored log target) and ::LSTM/::EWMA/::HAR-RV are next-5-day variance "
            "forecasts (LSTM exp(log-var), EWMA 5*v, HAR sqrt(max(f,0))**2); floors applied to "
            "both before scoring; pooled = mean over all concatenated daily rows 2013-2026 "
            "in chronological order (not mean of annual means); DM on that chronological series"
        ),
        "years": years,
        "pooled": pooled,
        "equal_asset_aggregate": {
            m: {"QLIKE": float(np.mean(v["QLIKE"])), "MSE-log-variance": float(np.mean(v["MSE"]))}
            for m, v in pooled_mean.items()
        },
        "annual": annual,
        "DM_vs_HAR": tests,
    }
    report["max_abs_diff_vs_registered"] = max_abs

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(json.dumps(max_abs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
