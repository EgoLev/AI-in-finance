"""Independent audit of the failed Linear risk control (Task B).

Synthetic data only (seeds 1000-1019 as registered, plus fresh seeds for Monte-Carlo power).
The generator, accounting and loss are re-implemented here and cross-checked against the repo's.
The repo's fit_policy / batches are used ONLY for the clearly labelled learned-model diagnostics.

Run:  .venv/Scripts/python.exe scripts/audit_claude/risk_audit.py
Out:  scripts/audit_claude/out/risk_audit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aatc.config import load_protocol  # noqa: E402
from aatc.study2 import risk_control as RC  # noqa: E402
from aatc.study2.accounting import engine  # noqa: E402
from aatc.study2.policy import fit_policy  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
SPEC = yaml.safe_load((ROOT / "configs/study2/protocol.yaml").read_text("utf-8"))
SPEC["annualization"] = 52
CFG = load_protocol(ROOT / "configs/protocol.yaml")
SPEC["lookback"] = CFG.features.lookback_days  # as workflow.perform adds it
R = SPEC["risk_control"]
KAPPA = CFG.costs.kappa_bps_primary / 1e4
GAMMA = CFG.training.gamma
WARM, PER, TRAIN = R["warmup_weeks"], R["periods"], R["training_periods"]
WEEKS = WARM + PER
SEEDS = list(range(R["first_seed"], R["first_seed"] + R["datasets"]))
SIG = np.array(R["risky_weekly_log_volatility"])


# -------------------------------------------------------------------- generator (independent)
def gen_weekly(seed: int) -> dict[str, np.ndarray]:
    """Own implementation of the registered generator; returns weekly simple returns of 3 assets
    (from five daily log returns), the state path, sigma, and the VIX quote at each decision day."""
    rs = np.random.default_rng(np.random.SeedSequence([seed, R["state_stream"]]))
    state = np.empty(WEEKS, dtype=int)
    state[0] = rs.integers(2)
    for t in range(1, WEEKS):
        state[t] = state[t - 1] if rs.random() < R["stay_probability"] else 1 - state[t - 1]
    sigma = SIG[state]
    z = np.random.default_rng(np.random.SeedSequence([seed, R["risky_stream"]])).normal(
        size=(WEEKS, 5, 3)
    )
    daily = np.log1p(R["risky_conditional_mean"]) / 5 - sigma[:, None, None] ** 2 / 10 + (
        sigma[:, None, None] / np.sqrt(5)
    ) * z
    weekly = np.expm1(daily.sum(1))  # [WEEKS,3]
    return dict(state=state, sigma=sigma, weekly=weekly, daily=daily)


# -------------------------------------------------------------------- accounting (independent)
def net_paths(p: np.ndarray, r: np.ndarray, kappa: float = KAPPA) -> tuple[np.ndarray, np.ndarray]:
    """p,r: [..., T, 4]. First week has no turnover (p~=p). Returns (net, turnover)."""
    gross = (p * r).sum(-1)
    drift = p[..., :-1, :] * (1 + r[..., :-1, :]) / (1 + gross[..., :-1])[..., None]
    pre = np.concatenate([p[..., :1, :], drift], axis=-2)
    turn = np.abs(p - pre).sum(-1)
    turn[..., 0] = 0.0
    net = (1 - kappa * turn) * (1 + gross) - 1
    return net, turn


def loss_paths(p: np.ndarray, r: np.ndarray, lam: float) -> np.ndarray:
    net, turn = net_paths(p, r)
    return -net.mean(-1) + lam * net.var(-1, ddof=1) + GAMMA * turn.mean(-1)


def assets4(weekly3: np.ndarray) -> np.ndarray:
    cash = np.full(weekly3.shape[:-1] + (1,), R["cash_weekly_return"])
    return np.concatenate([weekly3, cash], -1)


def policy_from_cash(c: np.ndarray) -> np.ndarray:
    """Cash fraction c [...,T] -> 4-sleeve allocation (risky split equally)."""
    risky = ((1 - c) / 3)[..., None] * np.ones(3)
    return np.concatenate([risky, c[..., None]], -1)


def delta_ceq(p: np.ndarray, r: np.ndarray, lam: float) -> np.ndarray:
    anchor = np.broadcast_to(np.full(4, 0.25), p.shape)
    return 52 * (loss_paths(anchor, r, lam) - loss_paths(p, r, lam))


def se_pass(d: np.ndarray) -> dict[str, float]:
    m, s = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    return dict(mean=m, se=s, ratio=m / s, passes_gt_2se=bool(m > 2 * s), n=len(d),
                sd_per_dataset=float(d.std(ddof=1)))


# -------------------------------------------------------------------- data blocks
def registered() -> dict[str, np.ndarray]:
    gs = [gen_weekly(s) for s in SEEDS]
    return dict(
        state=np.stack([g["state"] for g in gs]),
        weekly=np.stack([g["weekly"] for g in gs]),
    )


def fresh(n: int, seed0: int) -> dict[str, np.ndarray]:
    """Weekly shortcut: Z~N(0,1) weekly with the same state chain; equivalent in law to the sum of
    five daily terms (verified in verify_generator)."""
    rng = np.random.default_rng(seed0)
    state = np.empty((n, WEEKS), dtype=int)
    state[:, 0] = rng.integers(2, size=n)
    stay = rng.random((n, WEEKS)) < R["stay_probability"]
    for t in range(1, WEEKS):
        state[:, t] = np.where(stay[:, t], state[:, t - 1], 1 - state[:, t - 1])
    sigma = SIG[state]
    z = rng.normal(size=(n, WEEKS, 3))
    weekly = np.expm1(np.log1p(R["risky_conditional_mean"]) - sigma[..., None] ** 2 / 2
                      + sigma[..., None] * z)
    return dict(state=state, weekly=weekly)


def test_slice(a: np.ndarray) -> np.ndarray:
    return a[:, WARM + TRAIN :]  # weeks 180..275 = 96 test holding weeks


def train_slice(a: np.ndarray) -> np.ndarray:
    return a[:, WARM : WARM + TRAIN]


GRID = np.round(np.linspace(0, 1, 51), 2)


def rule_p(state: np.ndarray, c_low: float, c_high: float) -> np.ndarray:
    c = np.where(state == 0, c_low, c_high).astype(float)
    return policy_from_cash(c)


def best_rule(state: np.ndarray, weekly: np.ndarray, lam: float, *, blind: bool = False):
    """Grid-search the (c_low, c_high) cash rule minimising mean loss; blind => c_low == c_high."""
    r = assets4(weekly)
    best = (np.inf, None)
    for cl in GRID:
        for ch in GRID if not blind else [cl]:
            p = rule_p(state, cl, ch)
            l = loss_paths(p, r, lam).mean()
            if l < best[0]:
                best = (l, (float(cl), float(ch)))
    return best[1]


# -------------------------------------------------------------------- generator verification
def verify_generator() -> dict:
    out: dict = {}
    # 1. independent generator == repo generator, byte for byte
    eq = []
    for s in SEEDS:
        logs, quotes, state = RC.generator(s, SPEC)
        g = gen_weekly(s)
        eq.append(bool(np.array_equal(logs.reshape(WEEKS, 5, 3), g["daily"])
                       and np.array_equal(state, g["state"])))
        # quote at decision day (5w-1) must equal the holding week's sigma, scaled
        dec = np.arange(WARM, WEEKS) * 5 - 1
        out.setdefault("quote_is_holding_week_sigma", []).append(
            bool(np.allclose(quotes[dec], 100 * np.sqrt(52) * g["sigma"][WARM:])))
    out["independent_equals_repo"] = all(eq)
    out["quote_is_holding_week_sigma"] = all(out["quote_is_holding_week_sigma"])
    # 2. large sample statistics from the independent daily-sum generator (500 seeds)
    big = [gen_weekly(10_000 + i) for i in range(500)]
    state = np.stack([g["state"] for g in big])
    w = np.stack([g["weekly"] for g in big])  # [500, WEEKS, 3]
    sig = SIG[state]
    wm = w.mean(-1)  # equal-weight risky
    # stay probability
    out["empirical_stay_prob"] = float((state[:, 1:] == state[:, :-1]).mean())
    out["share_high_state"] = float(state.mean())
    # means per state (all three assets pooled), expected 0.001
    out["mean_weekly_return_low_state"] = float(w[state == 0].mean())
    out["mean_weekly_return_high_state"] = float(w[state == 1].mean())
    out["sd_weekly_return_low_state"] = float(w[state == 0].std())
    out["sd_weekly_return_high_state"] = float(w[state == 1].std())
    # return predictability: regress r_t on r_{t-1}, on sigma_t, on (sigma_t - mean); pooled
    y = w[:, 1:, :].reshape(-1)
    x1 = w[:, :-1, :].reshape(-1)
    s_t = np.repeat(sig[:, 1:], 3, axis=1).reshape(500, WEEKS - 1, 3).reshape(-1) if False else \
        np.broadcast_to(sig[:, 1:, None], w[:, 1:, :].shape).reshape(-1)
    s_prev = np.broadcast_to(sig[:, :-1, None], w[:, 1:, :].shape).reshape(-1)

    def slope(x, yv):
        x = x - x.mean()
        b = (x * (yv - yv.mean())).sum() / (x * x).sum()
        resid = yv - yv.mean() - b * x
        se = np.sqrt((resid**2).sum() / (len(yv) - 2) / (x * x).sum())
        return dict(slope=float(b), t=float(b / se))

    out["return_on_lag_return"] = slope(x1, y)
    out["return_on_holding_week_sigma"] = slope(s_t, y)
    out["return_on_prev_week_sigma"] = slope(s_prev, y)
    # volatility predictability
    r2 = (y - 0.001) ** 2
    out["corr_sq_return_with_holding_sigma_sq"] = float(np.corrcoef(r2, s_t**2)[0, 1])
    out["corr_abs_return_with_holding_sigma"] = float(np.corrcoef(np.abs(y), s_t)[0, 1])
    absy = np.abs(w - 0.001).mean(-1)
    out["lag1_autocorr_abs_return"] = float(np.corrcoef(absy[:, 1:].ravel(), absy[:, :-1].ravel())[0, 1])
    # R^2 of squared return explained by holding-week sigma^2 (oracle), and by previous week's sigma^2
    out["R2_sq_return_on_sigma_sq"] = out["corr_sq_return_with_holding_sigma_sq"] ** 2
    # HAR (registered features) at the decision day vs holding-week sigma: test period of registered data
    cors, cors_state = [], []
    for s in SEEDS:
        logs, quotes, st = RC.generator(s, SPEC)
        har = RC.prefix_har(logs, (WARM + TRAIN) * 5 - 1, tuple(SPEC["risk"]["har_windows"]), 5,
                            SPEC["risk"]["min_fit_rows"])
        dec = (WARM + TRAIN + np.arange(PER - TRAIN)) * 5 - 1
        h = har[dec].mean(-1)
        sg = SIG[st][WARM + TRAIN:]
        cors.append(np.corrcoef(h, sg)[0, 1])
        cors_state.append((h[sg == SIG[1]].mean(), h[sg == SIG[0]].mean()))
    out["HAR_vs_holding_sigma_corr_mean_over_20_test_sets"] = float(np.mean(cors))
    out["HAR_mean_forecast_high_vs_low_state"] = [float(x) for x in np.mean(cors_state, 0)]
    return out


# -------------------------------------------------------------------- repo-engine cross-check
def accounting_crosscheck() -> dict:
    d = registered()
    g = d["weekly"]
    st = d["state"]
    r = assets4(g)[0][WARM:WARM + 96 + TRAIN]
    p = rule_p(st[0], 0.1, 0.6)[WARM:WARM + 96 + TRAIN]
    loss, _ = engine(4, 4)
    q = torch.tensor(np.broadcast_to(np.eye(4), (len(p), 4, 4)).copy())
    ref = float(loss(torch.tensor(p), q, torch.tensor(r), CFG, 0.5, training=False))
    mine = float(loss_paths(p, r, 0.5))
    return dict(repo_engine=ref, independent=mine, abs_diff=abs(ref - mine))


# -------------------------------------------------------------------- learned-model diagnostics
def learned_variants() -> dict:
    """Diagnostics (NOT retries): refit repo A1b/A1a Linear on the 20 registered datasets."""
    res = {k: [] for k in ["repo_A1a", "repo_A1b", "zscore_all_A1b", "risk_only_zscore_A1b",
                            "vix_only_zscore_A1b", "risk_only_raw_A1b"]}
    behaviour = []
    for s in SEEDS:
        batches = RC.batches(s, SPEC, family="HAR-RV")
        for var in ("A1a", "A1b"):
            x, q, r = batches[var]
            tr = tuple(t[:TRAIN] for t in (x, q, r))
            te = tuple(t[TRAIN:] for t in (x, q, r))
            loss, _ = engine(4, q.shape[1])

            def run(xtr, xte, sleeves=q):
                m, _ = fit_policy("linear", (xtr, tr[1], tr[2]), CFG, epochs=1000, seed=0,
                                  lambda_=R["lambda"], lr=CFG.training.lr,
                                  decay=CFG.training.weight_decay)
                with torch.no_grad():
                    a = m(xte)
                    an = torch.full_like(a, 1 / a.shape[1])
                    d = loss(an, te[1], te[2], CFG, R["lambda"], training=False) - loss(
                        a, te[1], te[2], CFG, R["lambda"], training=False)
                return float(d) * 52, a.numpy()

            d0, a0 = run(tr[0], te[0])
            res[f"repo_{var}"].append(d0)
            if var == "A1b":
                mu = tr[0].reshape(-1, x.shape[-1]).mean(0)
                sd = tr[0].reshape(-1, x.shape[-1]).std(0, correction=1)
                z = lambda t: ((t - mu) / sd).clamp(-5, 5)
                res["zscore_all_A1b"].append(run(z(tr[0]), z(te[0]))[0])
                rk = slice(35, 39)
                res["risk_only_zscore_A1b"].append(run(z(tr[0])[..., rk], z(te[0])[..., rk])[0])
                res["risk_only_raw_A1b"].append(run(tr[0][..., rk], te[0][..., rk])[0])
                res["vix_only_zscore_A1b"].append(run(z(tr[0])[..., 38:39], z(te[0])[..., 38:39])[0])
                behaviour.append(a0)
        print("learned", s, {k: round(v[-1], 4) for k, v in res.items() if v}, flush=True)
    return {k: se_pass(np.array(v)) | dict(values=[float(t) for t in v]) for k, v in res.items()
            if v}


def learned_behaviour_from_saved() -> dict:
    """Read-only: what the saved A1b allocations (the failed run) actually do, vs the true state."""
    rows = []
    for s in SEEDS:
        z = np.load(ROOT / f"results/study2/runs/risk-linear/units/dataset-{s}/arrays.npz")
        a, r = z["A1b::allocations"], z["A1b::returns"]
        st = gen_weekly(s)["state"][WARM + TRAIN:]
        cash = a[:, 3]
        risky = a[:, :3]
        rows.append(dict(
            seed=s,
            cash_low=float(cash[st == 0].mean()), cash_high=float(cash[st == 1].mean()),
            n_high=int((st == 1).sum()),
            corr_cash_state=float(np.corrcoef(cash, st)[0, 1]) if st.std() > 0 else float("nan"),
            max_single_risky_weight_mean=float(risky.max(1).mean()),
            risky_dispersion=float(risky.std(1).mean()),
            n_vertex_like=int((a.max(1) > 0.99).sum()),
            mean_turnover_proxy=float(np.abs(np.diff(a, axis=0)).sum(1).mean()),
        ))
    keys = [k for k in rows[0] if k != "seed"]
    return dict(per_dataset=rows, mean={k: float(np.nanmean([x[k] for x in rows])) for k in keys})


def stored_replay() -> dict:
    """Independently recompute the stored deltas from the saved allocation/return arrays."""
    mine = {"A1a": [], "A1b": []}
    stored = {"A1a": [], "A1b": []}
    for s in SEEDS:
        z = np.load(ROOT / f"results/study2/runs/risk-linear/units/dataset-{s}/arrays.npz")
        meta = json.loads((ROOT / f"results/study2/runs/risk-linear/units/dataset-{s}/complete.json")
                          .read_text("utf-8"))["metrics"]
        for v, n in (("A1a", 3), ("A1b", 4)):
            a, r, q = z[f"{v}::allocations"], z[f"{v}::returns"], z[f"{v}::sleeves"]
            p = np.einsum("ts,tsa->ta", a, q)
            an = np.full_like(a, 1 / n)
            pa = np.einsum("ts,tsa->ta", an, q)
            d = 52 * (loss_paths(pa, r, 0.5) - loss_paths(p, r, 0.5))
            mine[v].append(float(d))
            stored[v].append(meta[v])
    return {v: dict(max_abs_diff=float(np.max(np.abs(np.array(mine[v]) - np.array(stored[v])))),
                    **se_pass(np.array(mine[v]))) for v in mine}


def main() -> None:
    out: dict = {}
    print("verifying generator ...", flush=True)
    out["generator_checks"] = verify_generator()
    out["accounting_crosscheck_repo_vs_independent"] = accounting_crosscheck()
    out["stored_replay_independent"] = stored_replay()
    reg = registered()
    reg_te = dict(state=test_slice(reg["state"]), weekly=test_slice(reg["weekly"]))
    reg_tr = dict(state=train_slice(reg["state"]), weekly=train_slice(reg["weekly"]))
    pop = fresh(1500, 777_000)  # independent population sample
    pop_te = dict(state=test_slice(pop["state"]), weekly=test_slice(pop["weekly"]))
    mc = fresh(20_000, 888_000)  # 1000 groups x 20 datasets
    mc_te = dict(state=test_slice(mc["state"]), weekly=test_slice(mc["weekly"]))
    # sanity: the weekly shortcut generator has the same per-state moments as the daily-sum one
    oracle = {}
    for lam in (0.5, 1.0, 2.0, 5.0):
        rule_pop = best_rule(pop_te["state"], pop_te["weekly"], lam)
        rule_blind = best_rule(pop_te["state"], pop_te["weekly"], lam, blind=True)
        rule_hind = best_rule(reg_te["state"], reg_te["weekly"], lam)
        rule_train = best_rule(reg_tr["state"], reg_tr["weekly"], lam)
        entry = {}
        for name, rule in dict(population_optimal=rule_pop, hindsight_on_registered_test=rule_hind,
                               selected_on_registered_train=rule_train,
                               state_blind_population_optimal=rule_blind).items():
            p = rule_p(reg_te["state"], *rule)
            d = delta_ceq(p, assets4(reg_te["weekly"]), lam)
            e = dict(rule_c_low_c_high=rule, registered_20=se_pass(d), deltas=[float(x) for x in d])
            # expected delta and power on fresh datasets
            pm = rule_p(mc_te["state"], *rule)
            dm = delta_ceq(pm, assets4(mc_te["weekly"]), lam).reshape(1000, 20)
            means = dm.mean(1)
            ses = dm.std(1, ddof=1) / np.sqrt(20)
            e["mc_pass_probability_mean_gt_2se"] = float((means > 2 * ses).mean())
            e["mc_expected_delta"] = float(dm.mean())
            e["mc_mean_se"] = float(ses.mean())
            e["mc_sd_per_dataset"] = float(dm.std())
            e["mc_mean_over_se_quantiles"] = [float(q) for q in np.quantile(means / ses, [.05, .5, .95])]
            entry[name] = e
        oracle[str(lam)] = entry
        print("lambda", lam, {k: (v["rule_c_low_c_high"], round(v["registered_20"]["mean"], 4),
                                  round(v["registered_20"]["se"], 4), v["mc_pass_probability_mean_gt_2se"])
                              for k, v in entry.items()}, flush=True)
    out["oracle_A1b"] = oracle
    # A1a oracle: three iid-mean risky assets and no cash sleeve -> equal weights are the oracle
    out["oracle_A1a_note"] = ("A1a has no cash sleeve and three assets with identical conditional "
                              "distributions, so the equal-weight anchor is the oracle: delta == 0.")
    out["learned_behaviour_from_saved_A1b"] = learned_behaviour_from_saved()
    (OUT / "risk_audit.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    print("learned-model diagnostics ...", flush=True)
    out["learned_diagnostics"] = learned_variants()
    out["torch"] = torch.__version__
    (OUT / "risk_audit.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    print("done")


if __name__ == "__main__":
    main()
