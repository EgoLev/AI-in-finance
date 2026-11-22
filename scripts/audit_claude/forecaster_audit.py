"""Independent audit of the failed nonlinear-GARCH LSTM forecaster control (Task A).

Synthetic data only (seeds 2000-2019, as registered). Nothing here imports real test-period data.
The repo's own Pool / fit_volatility / qlike are re-used ONLY to reproduce its numbers; the oracle,
EWMA, HAR, realized targets, QLIKE and log-MSE below are re-implemented independently.

Run:  .venv/Scripts/python.exe scripts/audit_claude/forecaster_audit.py
Out:  scripts/audit_claude/out/forecaster_audit.json
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study2 import forecaster as F  # noqa: E402
from aatc.study2 import workflow as W  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
SPEC = yaml.safe_load((ROOT / "configs/study2/protocol.yaml").read_text("utf-8"))
C = SPEC["forecaster_control"]
FLOOR = 1e-12
H = 5


# ---------------------------------------------------------------- independent generator
def generate(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r, h, h_next) after burn-in. h[t] is the conditional variance of r[t].

    Own implementation of the registered GJR-GARCH; draws are taken one normal() at a time so the
    RNG stream is the same as the repo's (verified against W.garch_series below).
    """
    omega, a, b, g = C["omega"], C["alpha"], C["beta"], C["nonlinear_gamma"]
    n = C["burn_in_days"] + C["training_days"] + C["test_days"]
    rng = np.random.default_rng(seed)
    h = omega / (1 - a - b - g / 2)
    r_all = np.empty(n)
    h_all = np.empty(n)
    for t in range(n):
        h_all[t] = h
        r_all[t] = np.sqrt(h) * rng.normal()
        h = omega + a * r_all[t] ** 2 + b * h + g * (r_all[t] < 0) * r_all[t] ** 2
    h_next = np.append(h_all[1:], h)  # h_next[t] = h[t+1] (last one is the post-sample value)
    k = C["burn_in_days"]
    return r_all[k:], h_all[k:], h_next[k:]


def oracle_five_day(h_next: np.ndarray) -> np.ndarray:
    """E_t[sum_{k=1..5} r_{t+k}^2] = sum_k E_t[h_{t+k}]; persistence a+b+g/2, known h_{t+1}."""
    omega, a, b, g = C["omega"], C["alpha"], C["beta"], C["nonlinear_gamma"]
    p = a + b + g / 2
    unc = omega / (1 - p)
    total = np.zeros_like(h_next)
    e = h_next.copy()  # E_t h_{t+1}
    for _ in range(H):
        total += e
        e = omega + p * e
    assert np.isfinite(unc)
    return total


# ---------------------------------------------------------------- scoring (independent)
def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    ratio = np.maximum(y, FLOOR) / np.maximum(f, FLOOR)
    return ratio - np.log(ratio) - 1


def logmse(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (np.log(np.maximum(y, FLOOR)) - np.log(np.maximum(f, FLOOR))) ** 2


def targets_five(r: np.ndarray) -> np.ndarray:
    """y[t] = sum r[t+1..t+5]^2, NaN where not settled."""
    sq = r**2
    y = np.full(len(r), np.nan)
    for t in range(len(r) - H):
        y[t] = sq[t + 1 : t + 1 + H].sum()
    return y


def ewma_five(r: np.ndarray, lam: float) -> np.ndarray:
    v = np.empty(len(r))
    v[0] = r[0] ** 2
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t] ** 2
    return H * v


def har_five(r: np.ndarray, train_last: int) -> np.ndarray:
    """OLS on [1, r^2_t, mean5, mean22] -> next-5 sum; labels settled by train_last."""
    sq = r**2
    x = np.full((len(r), 4), np.nan)
    for t in range(21, len(r)):
        x[t] = [1, sq[t], sq[t - 4 : t + 1].mean(), sq[t - 21 : t + 1].mean()]
    y = targets_five(r)
    rows = [t for t in range(21, train_last + 1) if t + H <= train_last]
    beta = np.linalg.lstsq(x[rows], y[rows], rcond=None)[0]
    return np.maximum(x @ beta, FLOOR), beta


# ---------------------------------------------------------------- LSTM re-fit with trace
def fit_trace(pool: F.Pool, val: F.Pool, val_idx: list[int], epochs: int, *, trace_every: int = 1,
              bias_init: bool = False, lr: float | None = None):
    """Replicates F.fit_volatility's loop (CPU, float32) and records train/val loss per epoch."""
    spec = pool.spec
    model = F.initialize(spec, "cpu")
    if bias_init:  # diagnostic only: output bias at the training-target mean
        with torch.no_grad():
            model.head.bias.fill_(float(np.mean([o[2] for o in pool.offsets])))
    opt = torch.optim.AdamW(model.parameters(), lr=lr or spec.lr, weight_decay=spec.decay)
    loader = torch.utils.data.DataLoader(pool, batch_size=spec.batch_size, shuffle=False)
    vx = torch.stack([val[i][0] for i in val_idx])
    vy = torch.tensor([val.offsets[i][2] for i in val_idx], dtype=torch.float32)
    rows, steps = [], 0
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in loader:
            opt.zero_grad()
            loss = (model(x) - y).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.clip)
            opt.step()
            steps += 1
            tot += float(loss) * len(y)
            n += len(y)
        if ep % trace_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pred = model(vx)
            vmse = float((pred - vy).square().mean())
            f = np.exp(pred.double().numpy())
            yv = np.exp(vy.double().numpy())
            rows.append(dict(epoch=ep, steps=steps, train_loss=tot / n, val_mse_logvar=vmse,
                             val_qlike=float(qlike(yv, f).mean()),
                             mean_pred_logvar=float(pred.double().mean())))
    model.eval()
    return model, rows


def predict(model, val: F.Pool, idx: list[int]) -> np.ndarray:
    x = torch.stack([val[i][0] for i in idx])
    with torch.no_grad():
        return model(x).double().exp().numpy()


def summarize_ratio(f: np.ndarray, y: np.ndarray) -> dict[str, float]:
    q = np.quantile(f / y, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4])


def main() -> None:
    torch.manual_seed(0)
    spec_all = SPEC
    fspec = W.forecast_spec(spec_all)
    seeds = list(range(C["seeds"][0], C["seeds"][1] + 1))
    train_days = C["training_days"]
    per = {}
    ratios_pool: dict[str, list[np.ndarray]] = {k: [] for k in
                                                ["oracle", "ewma", "har", "lstm5"]}
    gen_equal = []
    ratio_to_target = {k: [] for k in ratios_pool}
    t0 = time.time()
    for seed in seeds:
        r, h, h_next = generate(seed)
        # (1) independent generator == repo generator
        repo = W.garch_series(spec_all, seed)
        gen_equal.append(bool(np.array_equal(repo.to_numpy(), r)))
        n = len(r)
        train_last = train_days - 1  # index of train_end in repo (returns.index[2499])
        y = targets_five(r)
        test_t = np.arange(train_days, n - H)  # repo: index > train_end, up to n-H-1
        f_oracle = oracle_five_day(h_next)
        f_ewma = ewma_five(r, SPEC["risk"]["ewma_lambda"])
        f_har, beta = har_five(r, train_last)

        # LSTM exactly as the repo's forecaster_control does it (CPU instead of CUDA)
        idx_s = pd.Series(r, index=pd.bdate_range("1900-01-01", periods=n))
        train_end = idx_s.index[train_days - 1]
        pool = F.Pool({"synthetic": idx_s}, train_end, fspec)
        val = F.Pool({"synthetic": idx_s}, idx_s.index[-1], F.ForecastSpec(**{**asdict(fspec), "stride": 1}),
                     normalizer=(pool.mean, pool.std))
        val_idx = [i for i, (_, t, _) in enumerate(val.offsets) if idx_s.index[t] > train_end]
        val_t = np.array([val.offsets[i][1] for i in val_idx])
        assert np.array_equal(val_t, test_t), "evaluation windows differ from independent set"
        # alignment: pool target == independent target
        tgt_pool = np.exp([val.offsets[i][2] for i in val_idx])
        align_ok = bool(np.allclose(tgt_pool, np.maximum(y[val_t], FLOOR), rtol=1e-12, atol=0))

        # reference run through the repo's own function (CPU) for exact reproduction
        repo_model, _ = F.fit_volatility(pool, epochs=5, device="cpu")
        f_lstm_repo = predict(repo_model, val, val_idx)
        # own loop (identical algorithm) with trace
        model5, trace = fit_trace(pool, val, val_idx, 5)
        f_lstm = predict(model5, val, val_idx)
        same_state = all(torch.equal(a, b) for a, b in zip(repo_model.state_dict().values(),
                                                           model5.state_dict().values()))
        # repo's headline statistic on CPU
        repo_stat = W.forecaster_control(ROOT, dict(seed=seed, device="cpu", epochs=5))[1][
            "QLIKE_improvement"]

        yt = y[val_t]
        fs = {"oracle": f_oracle[val_t], "ewma": f_ewma[val_t], "har": f_har[val_t], "lstm5": f_lstm}
        rec = dict(n_train_windows=len(pool), steps_5_epochs=5 * int(np.ceil(len(pool) / 256)),
                   n_test=len(val_t), generator_equal=gen_equal[-1], target_alignment=align_ok,
                   lstm_state_equal_repo_fit=same_state, har_beta=beta.tolist(),
                   repo_stat_cpu=repo_stat,
                   headline_independent=float((qlike(yt, fs["ewma"]) - qlike(yt, fs["lstm5"])).mean()),
                   target_mean=float(yt.mean()), target_median=float(np.median(yt)),
                   mean_logtarget_train=float(np.mean([o[2] for o in pool.offsets])),
                   lstm_mean_pred_logvar_test=float(np.log(f_lstm).mean()))
        for k, f in fs.items():
            rec[f"qlike_{k}"] = float(qlike(yt, f).mean())
            rec[f"logmse_{k}"] = float(logmse(yt, f).mean())
            ratios_pool[k].append(f / yt)
        rec["lstm_repo_vs_own_maxrel"] = float(np.max(np.abs(f_lstm_repo / f_lstm - 1)))
        # forecast/oracle ratio too
        rec["ratio_to_oracle_median"] = {k: float(np.median(fs[k] / fs["oracle"])) for k in fs}
        per[seed] = rec
        if seed == seeds[0]:
            per[seed]["trace_5ep"] = trace
            # longer trace on the first dataset (diagnostic, NOT the registered recipe)
            _, tr_long = fit_trace(pool, val, val_idx, 300, trace_every=10)
            per[seed]["trace_300ep"] = tr_long
        print(seed, f"{rec['headline_independent']:.4f} repo={repo_stat:.4f}", f"{time.time()-t0:.0f}s",
              flush=True)

    # (2) diagnostics (not retries): other budgets on all 20 datasets
    variants = {}
    for name, kw in {"ep20": dict(epochs=20), "ep100": dict(epochs=100), "ep300": dict(epochs=300),
                     "ep1000": dict(epochs=1000),
                     "bias_init_ep5": dict(epochs=5, bias_init=True),
                     "bias_init_ep20": dict(epochs=20, bias_init=True)}.items():
        rows = []
        for seed in seeds:
            r, h, h_next = generate(seed)
            idx_s = pd.Series(r, index=pd.bdate_range("1900-01-01", periods=len(r)))
            te = idx_s.index[train_days - 1]
            pool = F.Pool({"synthetic": idx_s}, te, fspec)
            val = F.Pool({"synthetic": idx_s}, idx_s.index[-1],
                         F.ForecastSpec(**{**asdict(fspec), "stride": 1}), normalizer=(pool.mean, pool.std))
            vi = [i for i, (_, t, _) in enumerate(val.offsets) if idx_s.index[t] > te]
            vt = np.array([val.offsets[i][1] for i in vi])
            y = targets_five(r)[vt]
            m, _ = fit_trace(pool, val, vi, kw["epochs"], trace_every=10_000, bias_init=kw.get("bias_init", False))
            f = predict(m, val, vi)
            e = ewma_five(r, SPEC["risk"]["ewma_lambda"])[vt]
            rows.append(dict(seed=seed, qlike_lstm=float(qlike(y, f).mean()),
                             qlike_ewma=float(qlike(y, e).mean()),
                             improvement=float((qlike(y, e) - qlike(y, f)).mean()),
                             logmse_lstm=float(logmse(y, f).mean()),
                             median_ratio=float(np.median(f / y))))
        imp = np.array([x["improvement"] for x in rows])
        variants[name] = dict(mean_improvement=float(imp.mean()),
                              se=float(imp.std(ddof=1) / np.sqrt(len(imp))),
                              mean_qlike_lstm=float(np.mean([x["qlike_lstm"] for x in rows])),
                              mean_logmse_lstm=float(np.mean([x["logmse_lstm"] for x in rows])),
                              median_ratio_mean=float(np.mean([x["median_ratio"] for x in rows])))
        print(name, variants[name], flush=True)

    # aggregates
    def agg(key):
        v = np.array([per[s][key] for s in seeds])
        return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))))

    summary = {k: agg(f"qlike_{k}") for k in ["oracle", "ewma", "har", "lstm5"]}
    summary_log = {k: agg(f"logmse_{k}") for k in ["oracle", "ewma", "har", "lstm5"]}
    imp = np.array([per[s]["headline_independent"] for s in seeds])
    pooled_ratio = {k: summarize_ratio(np.concatenate(v), np.ones(1)) for k, v in ratios_pool.items()}
    # summarize_ratio divides by y; here already f/y so pass ones -> recompute directly
    pooled_ratio = {k: dict(zip(["p05", "p25", "median", "p75", "p95"],
                                np.quantile(np.concatenate(v), [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()))
                    for k, v in ratios_pool.items()}
    out = dict(
        seeds=seeds, generator_equal_all=all(gen_equal),
        qlike=summary, logmse=summary_log,
        headline_independent=dict(mean=float(imp.mean()), se=float(imp.std(ddof=1) / np.sqrt(len(imp)))),
        headline_repo_cpu=agg("repo_stat_cpu"),
        pooled_forecast_over_target_ratio=pooled_ratio,
        diagnostics_other_budgets=variants,
        per_dataset=per,
        python=sys.version, torch=torch.__version__)
    (OUT / "forecaster_audit.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    print(json.dumps({k: out[k] for k in ["qlike", "logmse", "headline_independent", "headline_repo_cpu",
                                          "pooled_forecast_over_target_ratio"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
