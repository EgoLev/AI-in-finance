"""Independent re-check of Study-1 robustness artifacts (cost levels, weekday non-neural paths,
placebo/transformer intensity, claims.json style numbers). numpy/pandas only; read-only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/runs/20261120T214021068584Z_3b073a5"
FIN = ROOT / "results/final"
ASSETS = ["SPY", "IEF", "GLD", "SHY"]
out: dict[str, object] = {}

fr = {t: pd.read_parquet(ROOT / f"data/snapshot/{t}.parquet") for t in ASSETS}
irx = pd.read_parquet(ROOT / "data/snapshot/IRX.parquet")["Close"]
cal = fr["SPY"].index
close = pd.DataFrame({t: fr[t]["Close"] for t in ASSETS})
opn = pd.DataFrame({t: fr[t]["Open"] for t in ASSETS})
div = pd.DataFrame({t: fr[t]["Dividends"] for t in ASSETS})
cumdiv = div.cumsum()
r_cc = (close + div) / close.shift(1) - 1
irx_a = irx.reindex(irx.index.union(cal)).sort_index().ffill().reindex(cal)
iso = cal.isocalendar()
wk = pd.Series(iso.year.astype(int) * 100 + iso.week.astype(int), index=cal)
dow = pd.Series(cal.dayofweek, index=cal)


def sleeve(i):
    rr = r_cc.iloc[i - 125 : i + 1].to_numpy()
    mom = np.prod(1 + rr, 0) - 1
    vol = np.log1p(r_cc.iloc[i - 62 : i + 1].to_numpy()).std(0, ddof=1)
    Q = np.zeros((3, 4))
    act = [k for k in range(3) if mom[k] > mom[3]]
    if act:
        inv = 1 / vol[act]
        Q[0, act] = np.minimum(inv / inv.sum(), 0.6)
    Q[0, 3] = max(0, 1 - Q[0].sum())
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


def account(p, R, kappa):
    T = len(p)
    net = np.zeros(T)
    turn = np.zeros(T)
    for t in range(T):
        if t:
            g = p[t - 1] @ R[t - 1]
            pre = p[t - 1] * (1 + R[t - 1]) / (1 + g)
            turn[t] = np.abs(p[t] - pre).sum()
        net[t] = (1 - kappa * turn[t]) * (1 + p[t] @ R[t]) - 1
    return net, turn


def weekday_paths(k):
    e = dow <= k
    dec = pd.DatetimeIndex([g.index[-1] for _, g in wk[e].groupby(wk[e], sort=True)])
    pos = cal.searchsorted(dec, side="right")
    ok = pos < len(cal)
    dec, pos = dec[ok], pos[ok]
    ex = cal[pos]
    exi = ex[1:]
    dec, ex = dec[:-1], ex[:-1]  # evaluable
    keep = (ex.year >= 2013) & (cal.searchsorted(dec, side="right") > 126)
    dec, ex, exi = dec[keep], ex[keep], exi[keep]
    R = np.array(
        [
            [
                (opn[t].loc[x] + cumdiv[t].loc[x] - cumdiv[t].loc[s]) / opn[t].loc[s] - 1
                for t in ASSETS
            ]
            for s, x in zip(ex, exi, strict=False)
        ]
    )
    Q = np.stack([sleeve(cal.get_loc(d)) for d in dec])
    return dec, ex, exi, R, Q


def sharpe(r, rf):
    ex = r - rf
    return ex.mean() / ex.std(ddof=1) * math.sqrt(52)


res = {}
for k in range(5):
    dec, ex, exi, R, Q = weekday_paths(k)
    rf = (1 + irx_a.reindex(dec).to_numpy() / 100) ** ((exi - ex).days.to_numpy() / 365) - 1
    saved = (
        pd.read_csv(FIN / f"weekday_{k}_returns.csv", parse_dates=["decision", "execution", "exit"])
        if (FIN / f"weekday_{k}_returns.csv").exists()
        else None
    )
    pol = {
        "ew": np.tile(np.array([1 / 3] * 3), (len(Q), 1)),
    }
    P = {
        "ew": np.einsum("ts,tsa->ta", pol["ew"], Q),
        "sleeve_A": Q[:, 0],
        "sleeve_B": Q[:, 1],
        "sleeve_C": Q[:, 2],
        "spy": np.tile([1.0, 0, 0, 0], (len(Q), 1)),
        "60_40": np.tile([0.6, 0.4, 0, 0], (len(Q), 1)),
    }
    row = {"n": len(dec)}
    if saved is not None:
        row["saved_n"] = len(saved)
        row["dates_match"] = (
            bool((saved["execution"].values == ex.values).all()) if len(saved) == len(ex) else False
        )
    for n, p in P.items():
        net, _ = account(p, R, 5e-4)
        row[n + "_sharpe"] = float(sharpe(net, rf))
        if saved is not None and n in saved and len(saved) == len(net):
            row[n + "_maxdiff_vs_saved"] = float(np.abs(net - saved[n].to_numpy()).max())
    res[k] = row
out["weekday"] = res

# cost sensitivity for saved policies at 2 and 10 bp, using saved positions (stitched)
sd = np.load(RUN / "stitched/data.npz")
R = sd["R"]
dec = pd.DatetimeIndex(sd["decision"])
ex = pd.DatetimeIndex(sd["execution"])
exi = pd.DatetimeIndex(sd["exit"])
rf = (1 + irx_a.reindex(dec).to_numpy() / 100) ** ((exi - ex).days.to_numpy() / 365) - 1
pos = np.load(RUN / "stitched/positions.npz")
cs = pd.read_csv(FIN / "cost_sensitivity.csv")
cmp = {}
for bps in (2.0, 10.0):
    for n in ("static_optimal", "transformer_ensemble", "ew", "linear_ensemble"):
        net, _ = account(pos[n], R, bps / 1e4)
        s = float(sharpe(net, rf))
        ref = float(cs[(cs.bps == bps) & (cs.policy == n)].sharpe.iloc[0])
        cmp[f"{bps}_{n}"] = [s, ref, abs(s - ref)]
out["cost_sensitivity"] = cmp

# Transformer L1 intensity (mean |a_t - a*|_1 per week) and placebo level claim
folds = [np.load(RUN / f"folds/{y}/allocations.npz") for y in range(2013, 2027)]
l1 = np.concatenate([np.abs(f["transformer_ensemble"] - f["static_optimal"]).sum(1) for f in folds])
out["transformer_mean_L1_vs_static"] = float(l1.mean())
l1s = {
    m: float(
        np.concatenate(
            [np.abs(f[f"{m}_ensemble"] - f["static_optimal"]).sum(1) for f in folds]
        ).mean()
    )
    for m in ("linear", "mlp", "transformer", "linear_flat")
}
out["ensemble_L1_by_model"] = l1s
# vertex share and seed std for linear
out["linear_seed_spread_maxabs"] = float(
    max(
        np.abs(
            np.concatenate([f["linear_seed_0"] for f in folds])
            - np.concatenate([f[f"linear_seed_{s}"] for f in folds])
        ).max()
        for s in range(10)
    )
)
out["transformer_seed_spread_maxabs"] = float(
    max(
        np.abs(
            np.concatenate([f["transformer_seed_0"] for f in folds])
            - np.concatenate([f[f"transformer_seed_{s}"] for f in folds])
        ).max()
        for s in range(10)
    )
)
out["mlp_seed_spread_maxabs"] = float(
    max(
        np.abs(
            np.concatenate([f["mlp_seed_0"] for f in folds])
            - np.concatenate([f[f"mlp_seed_{s}"] for f in folds])
        ).max()
        for s in range(10)
    )
)
# static-optimal weights per fold
out["static_alloc_by_fold"] = {
    str(y): np.round(f["static_optimal"][0], 4).tolist()
    for y, f in zip(range(2013, 2027), folds, strict=False)
}
print(json.dumps(out, indent=1, default=str))
(ROOT / "scripts/audit_claude_full/out_a_robustness.json").write_text(
    json.dumps(out, indent=1, default=str)
)
