"""Study-1 leakage probes (audit).

Covers future poisoning of fold inputs, anchor reproduction and fold bookkeeping.

Read-only: uses aatc code on the committed snapshot + saved run; writes only a JSON next to itself.
Run from repo root:  .venv/Scripts/python.exe scripts/audit_claude_full/a_study1_leakage.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aatc.config import load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.data.view import MarketData
from aatc.models.static import fit_static
from aatc.walkforward import prepare_fold, prepare_market, read_npz

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/runs/20261120T214021068584Z_3b073a5"
cfg = load_protocol(ROOT / "configs/protocol.yaml")
market = load_snapshot(ROOT / "data/snapshot")
out: dict[str, object] = {}


def poison(m: MarketData, after: pd.Timestamp, seed: int) -> MarketData:
    rng = np.random.default_rng(seed)
    frames = {}
    for t in m.tickers:
        f = m.frame(t)
        mask = f.index > after
        n = int(mask.sum())
        if t != "^IRX" and "Close" in f:
            fac = np.exp(rng.normal(0, 0.05, n).cumsum())
            for c in ("Open", "High", "Low", "Close", "Adj Close"):
                if c in f:
                    f.loc[mask, c] = f.loc[mask, c].to_numpy() * fac
            if "Dividends" in f:
                f.loc[mask, "Dividends"] = (
                    rng.uniform(0, 0.5, n)
                    * (rng.random(n) < 0.05)
                    * f.loc[mask, "Close"].to_numpy()
                    * 0.01
                )
        frames[t] = f
    return MarketData(frames)


prep = prepare_market(market, cfg)
for year in (2013, 2020):
    train_end_prev = pd.Timestamp(f"{year - 1}-12-31")
    fold = prepare_fold(prep, cfg, year)
    pm = poison(market, fold.train_end, 11 + year)
    # keep the cutoff-bounded construction identical
    pprep = prepare_market(pm, cfg)
    pfold = prepare_fold(pprep, cfg, year)
    same_x = torch.equal(fold.train[0], pfold.train[0])
    same_Q = torch.equal(fold.train[1], pfold.train[1])
    same_R = torch.equal(fold.train[2], pfold.train[2])
    same_norm = fold.normalizer.mean.equals(pfold.normalizer.mean) and fold.normalizer.std.equals(
        pfold.normalizer.std
    )
    test_changed = not torch.equal(fold.test[2], pfold.test[2])
    out[f"fold{year}_poison_after_train_end"] = {
        "train_end": str(fold.train_end.date()),
        "train_x_equal": same_x,
        "train_Q_equal": same_Q,
        "train_R_equal": same_R,
        "normalizer_equal": same_norm,
        "poison_actually_changed_test_R": test_changed,
        "train_rows": len(fold.train[0]),
        "train_last_exit": str(fold.train_schedule["exit"].max().date()),
        "train_end_le_Dec31": str(fold.train_end.date()) <= str(train_end_prev.date()),
    }

# anchor reproduction on three folds
for year in (2013, 2018, 2026):
    fold = prepare_fold(prep, cfg, year)
    b = fit_static(fold.train[1], fold.train[2], cfg, cfg.training.lambda_)
    saved = json.loads((RUN / f"folds/{year}/anchor.json").read_text())["logits"]
    out[f"anchor_refit_{year}_max_abs_diff"] = float(np.abs(b.numpy() - np.array(saved)).max())

# bookkeeping of every saved fold
rows = []
for year in range(2013, 2027):
    c = json.loads((RUN / f"folds/{year}/complete.json").read_text())
    te = read_npz(RUN / f"folds/{year}/test.npz")
    ex = pd.DatetimeIndex(te["execution"])
    rows.append(
        {
            "year": year,
            "train_end": c["train_end"],
            "train_last_exit": c["train_last_exit"],
            "purge_ok": c["train_last_exit"] <= c["train_end"],
            "test_exec_all_in_year": bool((ex.year == year).all()),
            "train_rows": c["train_rows"],
            "test_rows": c["test_rows"],
            "workers": c["execution"]["workers"],
        }
    )
out["folds"] = rows
print(json.dumps(out, indent=1, default=str))
(ROOT / "scripts/audit_claude_full/out_a_leakage.json").write_text(
    json.dumps(out, indent=1, default=str)
)
