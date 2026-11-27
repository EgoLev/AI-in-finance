"""B6: Study-1 seed-0..4 ensemble vs the published 10-seed ensemble, from committed final tables
only (results/final/allocations.csv + weekly_returns.csv) plus the committed snapshot. Study 1 data
is public, so computing statistics on its 2013+ paths is allowed. numpy/pandas only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/runs/20261120T214021068584Z_3b073a5"
fin = ROOT / "results/final"
alloc = pd.read_csv(fin / "allocations.csv", parse_dates=["execution"])
wk = pd.read_csv(fin / "weekly_returns.csv", parse_dates=["decision", "execution", "exit"])
sd = np.load(RUN / "stitched/data.npz")  # only Q, R, dates (public Study 1)
Q, R = sd["Q"], sd["R"]
rf = wk["risk_free"].to_numpy()
ex = pd.DatetimeIndex(sd["execution"])


def simulate(p, R, kappa=5e-4):
    net = np.zeros(len(p))
    for t in range(len(p)):
        turn = 0.0
        if t:
            g = p[t - 1] @ R[t - 1]
            turn = np.abs(p[t] - p[t - 1] * (1 + R[t - 1]) / (1 + g)).sum()
        net[t] = (1 - kappa * turn) * (1 + p[t] @ R[t]) - 1
    return net


def stats(r):
    e = r - rf
    return e.mean() / e.std(ddof=1) * math.sqrt(52), 52 * (r.mean() - 0.5 * r.var(ddof=1))


def arr(policy):
    a = alloc[alloc.policy == policy].set_index("execution").loc[ex, ["A", "B", "C"]].to_numpy()
    return a


out = {}
for m in ("linear", "mlp", "transformer", "linear_flat"):
    seeds = [arr(f"{m}_seed_{s}") for s in range(10)]
    ens10 = np.mean(seeds, 0)
    ens5 = np.mean(seeds[:5], 0)
    res = {}
    for tag, a in (("ens10", ens10), ("ens5_seeds0-4", ens5)):
        p = np.einsum("ts,tsa->ta", a, Q)
        net = simulate(p, R)
        res[tag] = stats(net)
    # check ens10 reproduces committed weekly return exactly
    chk = np.abs(
        simulate(np.einsum("ts,tsa->ta", ens10, Q), R) - wk[f"{m}_ensemble"].to_numpy()
    ).max()
    res["ens10_vs_committed_maxdiff"] = float(chk)
    out[m] = res
    print(m, res, flush=True)
# static for reference
st = stats(wk["static_optimal"].to_numpy())
out["static_optimal"] = st
out["ew"] = stats(wk["ew"].to_numpy())
(ROOT / "scripts/audit_claude_full/out_b_study1_five_seed.json").write_text(
    json.dumps(out, indent=1)
)
