"""Independent Study-1 recomputation (audit). numpy/pandas only; imports nothing from aatc.

Read-only. Checks: raw-data TR / schedule / open-to-open R, sleeves A/B/C, accounting for saved
policies, metrics, stationary bootstrap, placebo. Run:
  .venv/Scripts/python.exe -I scripts/audit_claude_full/a_study1_recompute.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/runs/20261120T214021068584Z_3b073a5"
ASSETS = ["SPY", "IEF", "GLD", "SHY"]
LAM, ANN, KAPPA = 0.5, 52, 5e-4
out: dict[str, object] = {}


def npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


# ---------------------------------------------------------------- raw data
fr = {t: pd.read_parquet(ROOT / f"data/snapshot/{t}.parquet") for t in ASSETS}
irx = pd.read_parquet(ROOT / "data/snapshot/IRX.parquet")
cal = fr["SPY"].index
out["calendar_identical"] = all(fr[t].index.equals(cal) for t in ASSETS)
out["calendar"] = [str(cal[0].date()), str(cal[-1].date()), len(cal)]
out["splits_nonzero"] = {t: int((fr[t]["Stock Splits"] != 0).sum()) for t in ASSETS}
out["dividend_counts"] = {t: int((fr[t]["Dividends"] > 0).sum()) for t in ASSETS}
out["dup_or_unsorted"] = [not cal.is_unique, not cal.is_monotonic_increasing]
# data after cutoff?
out["rows_after_2026-11-13"] = int((cal > pd.Timestamp("2026-11-13")).sum())
# dividends on non-trading rows? (every dividend row must be a calendar row by construction)
close = pd.DataFrame({t: fr[t]["Close"] for t in ASSETS})
opn = pd.DataFrame({t: fr[t]["Open"] for t in ASSETS})
div = pd.DataFrame({t: fr[t]["Dividends"] for t in ASSETS})
r_cc = (close + div) / close.shift(1) - 1
# vendor Adj Close cross-check, annualised
yrs = (cal[-1] - cal[0]).days / 365.25
xc = {}
for t in ASSETS:
    ours = float(np.prod(1 + r_cc[t].iloc[1:]))
    ven = float(fr[t]["Adj Close"].iloc[-1] / fr[t]["Adj Close"].iloc[0])
    xc[t] = abs(ours ** (1 / yrs) - ven ** (1 / yrs))
out["adjclose_crosscheck_annual_abs_diff"] = xc
# suspicious ex-date dividends: dividend/close ratios
out["max_div_over_prevclose"] = {t: float((div[t] / close[t].shift(1)).max()) for t in ASSETS}
# opening gap sanity
out["max_abs_cc_ret"] = {t: float(r_cc[t].abs().max()) for t in ASSETS}
# IRX
irx_c = irx["Close"]
out["irx_range"] = [float(irx_c.min()), float(irx_c.max()), int(irx_c.isna().sum())]
irx_a = irx_c.reindex(irx_c.index.union(cal)).sort_index().ffill().reindex(cal)
out["irx_nan_after_align"] = int(irx_a.isna().sum())
# stale stretch: trading days since last real IRX obs
valid = irx_c.dropna().index
pos = valid.searchsorted(cal, side="right") - 1
last = valid[pos]
stale = np.arange(len(cal)) - cal.searchsorted(last, side="right") + 1
out["irx_max_stale_trading_days"] = int(stale.max())

# ---------------------------------------------------------------- schedule (independent)
iso = cal.isocalendar()
wk = pd.Series(iso.year.astype(int) * 100 + iso.week.astype(int), index=cal)
dow = pd.Series(cal.dayofweek, index=cal)
dec_all = []
for _, g in wk[dow <= 4].groupby(wk[dow <= 4], sort=True):
    dec_all.append(g.index[-1])
dec_all = pd.DatetimeIndex(dec_all)
exec_all = pd.DatetimeIndex(
    [
        cal[cal.searchsorted(d, side="right")]
        if cal.searchsorted(d, side="right") < len(cal)
        else pd.NaT
        for d in dec_all
    ]
)
exit_all = exec_all[1:].append(pd.DatetimeIndex([pd.NaT]))

sd = npz(RUN / "stitched/data.npz")
dec_s = pd.DatetimeIndex(sd["decision"])
exe_s = pd.DatetimeIndex(sd["execution"])
exi_s = pd.DatetimeIndex(sd["exit"])
m = pd.DataFrame({"decision": dec_all, "execution": exec_all, "exit": exit_all}).set_index(
    "decision"
)
mm = m.loc[dec_s]
out["schedule_exec_match"] = bool((mm["execution"].values == exe_s.values).all())
out["schedule_exit_match"] = bool((mm["exit"].values == exi_s.values).all())
out["n_oos_periods"] = len(dec_s)
out["first_exec"] = str(exe_s[0].date())
out["last_exit"] = str(exi_s[-1].date())
out["decision_weekdays"] = sorted(set(dec_s.dayofweek.tolist()))
# are decisions ever not-Friday (holiday weeks)?
out["n_decisions_not_friday"] = int((dec_s.dayofweek != 4).sum())
out["stitched_contiguous"] = bool((exi_s[:-1] == exe_s[1:]).all())
# any evaluable decision skipped inside the OOS stretch?
inside = m.loc[(m.index >= dec_s[0]) & (m.index <= dec_s[-1])]
out["decisions_in_oos_stretch_vs_used"] = [len(inside), len(dec_s)]

# open-to-open R
cumdiv = div.cumsum()
R = np.zeros((len(dec_s), 4))
for i, (e, x) in enumerate(zip(exe_s, exi_s, strict=False)):
    for j, t in enumerate(ASSETS):
        d = cumdiv[t].loc[x] - cumdiv[t].loc[e]
        R[i, j] = (opn[t].loc[x] + d) / opn[t].loc[e] - 1
out["R_max_abs_diff_vs_saved"] = float(np.abs(R - sd["R"]).max())


# ---------------------------------------------------------------- sleeves (independent)
def sleeves(i: int) -> np.ndarray:
    rr = r_cc.iloc[i - 125 : i + 1].to_numpy()  # 126 returns ending at i
    mom = np.prod(1 + rr, axis=0) - 1
    lg = np.log1p(r_cc.iloc[i - 62 : i + 1].to_numpy())
    vol = lg.std(axis=0, ddof=1)
    Q = np.zeros((3, 4))
    act = [k for k in range(3) if mom[k] > mom[3]]
    if act:
        inv = 1 / vol[act]
        w = np.minimum(inv / inv.sum(), 0.6)
        Q[0, act] = w
    Q[0, 3] = max(0.0, 1 - Q[0].sum())
    raw = 1 / vol[:3]
    w = np.zeros(3)
    free = [0, 1, 2]
    while True:
        rem = 1 - w.sum()
        prop = {k: rem * raw[k] / sum(raw[f] for f in free) for k in free}
        over = [k for k in free if prop[k] > 0.6]
        if not over:
            for k in free:
                w[k] = prop[k]
            break
        for k in over:
            w[k] = 0.6
            free.remove(k)
    Q[1, :3] = w
    Q[2, 0] = 1
    return Q


Qm = np.stack([sleeves(cal.get_loc(d)) for d in dec_s])
out["Q_max_abs_diff_vs_saved"] = float(np.abs(Qm - sd["Q"]).max())
out["sleeve_A_eq_B_share"] = float((np.abs(Qm[:, 0] - Qm[:, 1]).max(1) < 1e-12).mean())


# ---------------------------------------------------------------- accounting
def account(p: np.ndarray, R: np.ndarray, kappa: float):
    T = len(p)
    net = np.zeros(T)
    turn = np.zeros(T)
    prev = None
    Rprev = None
    for t in range(T):
        if t == 0:
            pre = p[0]
        else:
            g = prev @ Rprev
            pre = prev * (1 + Rprev) / (1 + g)
        turn[t] = 0.0 if t == 0 else np.abs(p[t] - pre).sum()
        gross = p[t] @ R[t]
        net[t] = (1 - kappa * turn[t]) * (1 + gross) - 1
        prev, Rprev = p[t], R[t]
    return net, turn


folds = [npz(RUN / f"folds/{y}/allocations.npz") for y in range(2013, 2027)]
alloc = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
rep = {}
for name in ("static_optimal", "transformer_ensemble", "ew", "linear_ensemble", "mlp_ensemble"):
    a = alloc[name]
    p = np.einsum("ts,tsa->ta", a, sd["Q"])
    net, turn = account(p, sd["R"], KAPPA)
    saved = npz(RUN / f"stitched/returns/{name}.npz")
    rep[name] = {
        "max_abs_net_diff": float(np.abs(net - saved["net_returns"]).max()),
        "max_abs_turn_diff": float(np.abs(turn - saved["turnover"]).max()),
        "alloc_on_simplex": bool((a >= -1e-15).all() and np.allclose(a.sum(1), 1, atol=1e-12)),
    }
for name, col in (("sleeve_A", 0), ("sleeve_B", 1), ("sleeve_C", 2)):
    p = sd["Q"][:, col]
    net, turn = account(p, sd["R"], KAPPA)
    saved = npz(RUN / f"stitched/returns/{name}.npz")
    rep[name] = {"max_abs_net_diff": float(np.abs(net - saved["net_returns"]).max())}
for name, w in (("spy", [1, 0, 0, 0]), ("60_40", [0.6, 0.4, 0, 0])):
    p = np.tile(np.array(w, float), (len(R), 1))
    net, turn = account(p, sd["R"], KAPPA)
    saved = npz(RUN / f"stitched/returns/{name}.npz")
    rep[name] = {"max_abs_net_diff": float(np.abs(net - saved["net_returns"]).max())}
out["reaccount"] = rep
# ensemble = mean of seeds?
mx = 0.0
for model in ("linear", "mlp", "transformer", "linear_flat"):
    seeds = np.stack([alloc[f"{model}_seed_{s}"] for s in range(10)])
    mx = max(mx, float(np.abs(seeds.mean(0) - alloc[f"{model}_ensemble"]).max()))
out["ensemble_is_mean_of_10_seeds_maxdiff"] = mx
# static allocation constant within fold, equal to anchor.json
mxd = 0.0
for y, f in zip(range(2013, 2027), folds, strict=False):
    anc = np.array(json.loads((RUN / f"folds/{y}/anchor.json").read_text())["allocation"])
    mxd = max(mxd, float(np.abs(f["static_optimal"] - anc).max()))
out["static_equals_anchor_maxdiff"] = mxd

# ---------------------------------------------------------------- metrics
days = (exi_s - exe_s).days.to_numpy().astype(float)
ird = irx_a.reindex(dec_s).to_numpy()
rf = (1 + ird / 100) ** (days / 365) - 1
out["rf_mean_weekly"] = float(rf.mean())


def metrics(r: np.ndarray) -> dict[str, float]:
    ex = r - rf
    w = np.concatenate([[1.0], np.cumprod(1 + r)])
    span = (exi_s[-1] - exe_s[0]).days
    return {
        "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(ANN)),
        "ceq": float(ANN * (r.mean() - LAM * r.var(ddof=1))),
        "cagr": float(w[-1] ** (365.25 / span) - 1),
        "vol": float(r.std(ddof=1) * math.sqrt(ANN)),
        "mdd": float(np.max(1 - w / np.maximum.accumulate(w))),
    }


ret = {
    n: npz(RUN / f"stitched/returns/{n}.npz")["net_returns"]
    for n in alloc.keys() | {"spy", "60_40", "sleeve_A", "sleeve_B", "sleeve_C", "risk_matched"}
}
lad = pd.read_csv(ROOT / "results/final/ladder.csv").set_index("policy")
cmp = {}
for n in (
    "ew",
    "static_optimal",
    "linear_ensemble",
    "mlp_ensemble",
    "transformer_ensemble",
    "linear_flat_ensemble",
    "spy",
    "60_40",
    "sleeve_A",
    "sleeve_B",
    "sleeve_C",
    "risk_matched",
):
    mt = metrics(ret[n])
    cmp[n] = {
        k: float(abs(mt[k] - lad.loc[n, kk]))
        for k, kk in (
            ("sharpe", "sharpe"),
            ("ceq", "ceq"),
            ("cagr", "cagr"),
            ("vol", "volatility"),
            ("mdd", "max_drawdown"),
        )
    }
    cmp[n]["_values"] = {k: round(v, 6) for k, v in mt.items()}
out["metrics_vs_ladder_abs_diff"] = cmp


# ---------------------------------------------------------------- bootstrap
def stat(r: np.ndarray, rf_: np.ndarray) -> np.ndarray:  # last axis
    ex = r - rf_
    sh = ex.mean(-1) / ex.std(-1, ddof=1) * math.sqrt(ANN)
    ceq = ANN * (r.mean(-1) - LAM * r.var(-1, ddof=1))
    return np.stack([sh, ceq], -1)


def sb_idx_code_style(T, draws, mb, seed):
    rng = np.random.default_rng(seed)
    restart = rng.random((draws, T)) < 1 / mb
    starts = rng.integers(0, T, size=(draws, T))
    idx = starts.copy()
    for t in range(1, T):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def sb_idx_pr(T, draws, mb, seed):
    """Textbook Politis-Romano: geometric block lengths (mean mb), circular, built block-wise."""
    rng = np.random.default_rng(seed)
    idx = np.empty((draws, T), dtype=np.int64)
    for b in range(draws):
        pos = 0
        row = idx[b]
        while pos < T:
            s = int(rng.integers(0, T))
            L = int(rng.geometric(1 / mb))
            L = min(L, T - pos)
            row[pos : pos + L] = (s + np.arange(L)) % T
            pos += L
    return idx


def ci(model, bench, idx):
    d = stat(model[idx], rf[idx]) - stat(bench[idx], rf[idx])
    return np.quantile(d, [0.025, 0.975], axis=0)


T = len(rf)
a_, b_ = ret["transformer_ensemble"], ret["static_optimal"]
pt = stat(a_, rf) - stat(b_, rf)
out["primary_point"] = pt.tolist()
c_code = ci(a_, b_, sb_idx_code_style(T, 5000, 8, 12345))
prim = json.loads((ROOT / "results/final/primary.json").read_text())
sh = next(r for r in prim["primary_cis"] if r["block"] == 8 and r["metric"] == "delta_sharpe")
ce = next(r for r in prim["primary_cis"] if r["block"] == 8 and r["metric"] == "delta_ceq")
out["bootstrap_code_style_seed12345"] = {
    "mine": c_code.T.tolist(),
    "published": [[sh["lower"], sh["upper"]], [ce["lower"], ce["upper"]]],
}
c_pr = ci(a_, b_, sb_idx_pr(T, 5000, 8, 777))
c_pr2 = ci(a_, b_, sb_idx_pr(T, 20000, 8, 778))
out["bootstrap_textbook_PR_seed777_5000"] = c_pr.T.tolist()
out["bootstrap_textbook_PR_seed778_20000"] = c_pr2.T.tolist()
# block-length stats of the code-style generator
idc = sb_idx_code_style(T, 2000, 8, 5)
brk = (idc[:, 1:] != (idc[:, :-1] + 1) % T).mean()
out["code_style_effective_restart_rate"] = float(brk)  # expect ~ (1/8)*(1-1/T) ~ 0.125

# ------------------------------------------------ placebo (independent, different seed)
anchors = [
    np.array(json.loads((RUN / f"folds/{y}/anchor.json").read_text())["allocation"])
    for y in range(2013, 2027)
]
tests = [npz(RUN / f"folds/{y}/test.npz") for y in range(2013, 2027)]


def simplex(v):
    u = np.sort(v, axis=-1)[..., ::-1]
    css = np.cumsum(u, -1) - 1
    k = np.arange(1, v.shape[-1] + 1)
    cond = u - css / k > 0
    rho = cond.sum(-1, keepdims=True)
    th = np.take_along_axis(css, rho - 1, -1) / rho
    return np.maximum(v - th, 0)


def placebo(n, seed):
    rng = np.random.default_rng(seed)
    phi, sd_ = 0.9, 0.5
    sig = sd_ * math.sqrt(1 - phi**2)
    parts = []
    for a, te in zip(anchors, tests, strict=False):
        Tn = len(te["Q"])
        u = np.empty((n, Tn, 3))
        u[:, 0] = rng.normal(0, sd_, (n, 3))
        for t in range(1, Tn):
            u[:, t] = phi * u[:, t - 1] + rng.normal(0, sig, (n, 3))
        e = np.exp(u - u.max(-1, keepdims=True))
        sm = e / e.sum(-1, keepdims=True)
        parts.append(simplex(a + (sm - 1 / 3)))
    A = np.concatenate(parts, 1)  # n,T,3
    P = np.einsum("nts,tsa->nta", A, sd["Q"])
    res = np.empty((n, 2))
    for i in range(n):
        net, _ = account(P[i], sd["R"], KAPPA)
        res[i] = stat(net, rf)
    return res


base = stat(b_, rf)
obs = stat(a_, rf) - base
null = placebo(400, 99) - base
out["placebo_independent_n400_percentiles"] = ((null <= obs).mean(0) * 100).tolist()
out["placebo_published_percentiles"] = prim["placebo_percentiles"]
pub = pd.read_csv(ROOT / "results/final/placebo.csv")
out["placebo_published_null_mean_sd"] = [pub.mean().tolist(), pub.std().tolist()]
out["placebo_mine_null_mean_sd"] = [null.mean(0).tolist(), null.std(0, ddof=1).tolist()]

print(json.dumps(out, indent=1, default=str))
(ROOT / "scripts/audit_claude_full/out_a_study1.json").write_text(
    json.dumps(out, indent=1, default=str)
)
