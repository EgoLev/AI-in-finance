"""Dev-only (<= 2012-12-31) check of the REAL calibrated forecaster checkpoints vs EWMA / HAR / constant.

Reads the saved forecaster-calibration weights (read-only) and the repo's own loader, which truncates
all frames at `until` = 2012-12-31 before any computation. No statistic is computed on 2013+ rows.
Run:  .venv/Scripts/python.exe scripts/audit_claude/forecaster_dev_check.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from aatc.study2 import forecaster as F  # noqa: E402
from aatc.study2 import workflow as W  # noqa: E402
from aatc.study2.inputs import draft, load_pool  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
FLOOR = 1e-12


def qlike(y, f):
    r = np.maximum(y, FLOOR) / np.maximum(f, FLOOR)
    return r - np.log(r) - 1


def main() -> None:
    spec = draft(ROOT)
    fs = W.forecast_spec(spec)
    train_end = pd.Timestamp(spec["calibration"]["dev_train_end"])
    dev_end = pd.Timestamp(spec["calibration"]["dev_end"])
    series = load_pool(ROOT, dev_end)
    assert max(s.index.max() for s in series.values()) <= dev_end
    z = np.load(ROOT / "results/study2/runs/forecaster-calibration/units/dev-through-2010/arrays.npz")
    mean, std = z["mean"], z["std"]
    val = F.Pool(series, dev_end, replace(fs, stride=1), normalizer=(mean, std))
    assets = spec["data"]["primary_risky_assets"]
    # training pool statistics (re-built, to compare mean log target and window counts)
    tr = F.Pool(series, train_end, fs)
    out: dict = dict(train_windows=len(tr), train_mean_log_target=float(np.mean([o[2] for o in tr.offsets])),
                     normalizer_equal_saved=bool(np.allclose(tr.mean, mean) and np.allclose(tr.std, std)),
                     steps_per_epoch=int(np.ceil(len(tr) / fs.batch_size)))
    rows = {a: [i for i, (g, t, _) in enumerate(val.offsets)
                if val.names[g] == a and val.dates[g][t] > train_end] for a in assets}
    # constant benchmark: exp(mean train log target) pooled over training windows
    const = float(np.exp(out["train_mean_log_target"]))
    result = {}
    for name in ["lstm5", "lstm10", "lstm20", "ewma", "har", "const"]:
        result[name] = dict(qlike={}, ratio={})
    for a in assets:
        g = val.names.index(a)
        ret = series[a]
        r = ret.to_numpy()
        n = len(r)
        sq = r**2
        idx = rows[a]
        t_idx = np.array([val.offsets[i][1] for i in idx])
        y = np.array([np.exp(val.offsets[i][2]) for i in idx])
        # independent check of target alignment
        y_ind = np.array([sq[t + 1 : t + 6].sum() for t in t_idx])
        assert np.allclose(np.maximum(y_ind, FLOOR), y, rtol=1e-10)
        preds = {}
        x = torch.stack([val[i][0] for i in idx])
        for ep in (5, 10, 20):
            m = F.Volatility(fs)
            m.load_state_dict({k.split("::", 1)[1]: torch.from_numpy(z[k]) for k in z.files
                               if k.startswith(f"epoch{ep}::")})
            m.eval()
            with torch.no_grad():
                preds[f"lstm{ep}"] = m(x).double().exp().numpy()
        # EWMA
        v = np.full(n, np.nan)
        f0 = int(np.flatnonzero(np.isfinite(sq))[0])
        v[f0] = sq[f0]
        for t in range(f0 + 1, n):
            v[t] = 0.94 * v[t - 1] + 0.06 * sq[t]
        preds["ewma"] = 5 * v[t_idx]
        # HAR fitted on labels settled by train_end
        dates = ret.index
        last = int(np.searchsorted(dates, train_end, side="right") - 1)
        X = np.full((n, 4), np.nan)
        for t in range(21, n):
            X[t] = [1, sq[t], sq[t - 4 : t + 1].mean(), sq[t - 21 : t + 1].mean()]
        yy = np.array([sq[t + 1 : t + 6].sum() if t + 5 < n else np.nan for t in range(n)])
        rowsfit = [t for t in range(21, last + 1)
                   if t + 5 <= last and np.isfinite(X[t]).all() and np.isfinite(yy[t])]
        beta = np.linalg.lstsq(X[rowsfit], yy[rowsfit], rcond=None)[0]
        preds["har"] = np.maximum(X[t_idx] @ beta, FLOOR)
        preds["const"] = np.full(len(y), const)
        for k, f in preds.items():
            result[k]["qlike"][a] = float(qlike(y, f).mean())
            result[k]["ratio"][a] = [float(q) for q in np.quantile(f / y, [0.05, 0.25, 0.5, 0.75, 0.95])]
        result.setdefault("n_val", {})[a] = len(y)
    for k in ["lstm5", "lstm10", "lstm20", "ewma", "har", "const"]:
        result[k]["qlike_equal_asset"] = float(np.mean(list(result[k]["qlike"].values())))
    out["dev_validation_2011_2012"] = result
    out["saved_checkpoint_qlike"] = json.loads(
        (ROOT / "results/study2/runs/forecaster-calibration/units/dev-through-2010/complete.json").read_text())[
        "metrics"]["checkpoints"]
    (OUT / "forecaster_dev_check.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    print(json.dumps({k: (v if k != "dev_validation_2011_2012" else {kk: vv for kk, vv in v.items()})
                      for k, v in out.items() if k != "x"}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
