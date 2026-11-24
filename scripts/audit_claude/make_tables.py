"""Render the markdown tables used in docs/study2/audit-claude.md from the saved JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
fa = json.loads((OUT / "forecaster_audit.json").read_text())
ra = json.loads((OUT / "risk_audit.json").read_text())
pg = json.loads((OUT / "risk_power_grid.json").read_text())
dv = json.loads((OUT / "forecaster_dev_check.json").read_text())
lines: list[str] = []


def p(s: str = "") -> None:
    lines.append(s)


p("### T-A1 QLIKE and log-MSE vs the same realized 5-day target (20 datasets, 995 test windows each)")
p("| Forecaster | mean QLIKE | SE | mean log-MSE | SE |")
p("|---|---:|---:|---:|---:|")
for k, n in (("oracle", "Oracle (true conditional variance)"), ("ewma", "EWMA 0.94"),
             ("har", "HAR-RV (1/5/22 OLS, fit on training only)"), ("lstm5", "LSTM, registered recipe (5 epochs)")):
    p(f"| {n} | {fa['qlike'][k]['mean']:.4f} | {fa['qlike'][k]['se']:.4f} | "
      f"{fa['logmse'][k]['mean']:.4f} | {fa['logmse'][k]['se']:.4f} |")
p()
p("### T-A2 forecast / realized-target ratio, pooled over 20 x 995 windows")
p("| Forecaster | p05 | p25 | median | p75 | p95 |")
p("|---|---:|---:|---:|---:|---:|")
for k, v in fa["pooled_forecast_over_target_ratio"].items():
    p(f"| {k} | {v['p05']:.3f} | {v['p25']:.3f} | {v['median']:.3f} | {v['p75']:.3f} | {v['p95']:.1f} |")
p()
p("### T-A3 headline statistic (EWMA minus LSTM QLIKE)")
p(f"Independent: {fa['headline_independent']['mean']:.6f} (SE {fa['headline_independent']['se']:.6f}); "
  f"repo handler re-run on CPU: {fa['headline_repo_cpu']['mean']:.6f} (SE {fa['headline_repo_cpu']['se']:.6f}); "
  "stored CUDA run: -7.506611 (SE 0.026249).")
p()
p("### T-A4 diagnostic budgets (NOT retries; all 20 datasets; improvement = QLIKE(EWMA)-QLIKE(LSTM))")
p("| Variant | mean improvement | SE | LSTM QLIKE | LSTM log-MSE | mean of per-dataset median(f/y) |")
p("|---|---:|---:|---:|---:|---:|")
p(f"| registered: 5 epochs (10 steps) | {fa['headline_independent']['mean']:.4f} | "
  f"{fa['headline_independent']['se']:.4f} | {fa['qlike']['lstm5']['mean']:.4f} | "
  f"{fa['logmse']['lstm5']['mean']:.4f} | {fa['pooled_forecast_over_target_ratio']['lstm5']['median']:.0f} (pooled median) |")
for k, v in fa["diagnostics_other_budgets"].items():
    p(f"| {k} | {v['mean_improvement']:.4f} | {v['se']:.4f} | {v['mean_qlike_lstm']:.4f} | "
      f"{v['mean_logmse_lstm']:.4f} | {v['median_ratio_mean']:.3f} |")
q = np.array([[v["qlike_oracle"], v["qlike_ewma"], v["qlike_har"]] for v in fa["per_dataset"].values()])
p()
p(f"Headroom: EWMA - oracle QLIKE = {np.mean(q[:,1]-q[:,0]):.4f} (SE {np.std(q[:,1]-q[:,0],ddof=1)/np.sqrt(20):.4f}); "
  f"EWMA - HAR = {np.mean(q[:,1]-q[:,2]):.4f} (SE {np.std(q[:,1]-q[:,2],ddof=1)/np.sqrt(20):.4f}).")
p()
s0 = fa["per_dataset"]["2000"]
p("### T-A5 LSTM losses per epoch, dataset 2000, registered recipe (483 windows = 2 batches/epoch)")
p("| epoch | optimizer steps | train MSE(log var) | test MSE(log var) | test QLIKE | mean predicted log-var |")
p("|---:|---:|---:|---:|---:|---:|")
for r in s0["trace_5ep"]:
    p(f"| {r['epoch']} | {r['steps']} | {r['train_loss']:.3f} | {r['val_mse_logvar']:.3f} | {r['val_qlike']:.3f} | {r['mean_pred_logvar']:.3f} |")
p("")
p("Same dataset, same code, longer (diagnostic):")
p("| epoch | steps | train MSE | test MSE | test QLIKE | mean pred log-var |")
p("|---:|---:|---:|---:|---:|---:|")
for r in s0["trace_300ep"]:
    if r["epoch"] in (10, 20, 30, 50, 80, 100, 150, 200, 300):
        p(f"| {r['epoch']} | {r['steps']} | {r['train_loss']:.3f} | {r['val_mse_logvar']:.3f} | {r['val_qlike']:.3f} | {r['mean_pred_logvar']:.3f} |")
p(f"\nTarget: mean train log-target {s0['mean_logtarget_train']:.3f}; mean realized 5-day target {s0['target_mean']:.2e}.")
p()
p("### T-A6 real dev data (<= 2012-12-31) with the saved calibration checkpoints; validation 2011-2012, SPY/IEF/GLD, 497 days each")
p("| model | QLIKE equal-asset | SPY | IEF | GLD | median f/y SPY | IEF | GLD |")
p("|---|---:|---:|---:|---:|---:|---:|---:|")
r = dv["dev_validation_2011_2012"]
for k in ("lstm5", "lstm10", "lstm20", "ewma", "har", "const"):
    p(f"| {k} | {r[k]['qlike_equal_asset']:.4f} | {r[k]['qlike']['SPY']:.3f} | {r[k]['qlike']['IEF']:.3f} | "
      f"{r[k]['qlike']['GLD']:.3f} | {r[k]['ratio']['SPY'][2]:.2f} | {r[k]['ratio']['IEF'][2]:.2f} | {r[k]['ratio']['GLD'][2]:.2f} |")
p(f"\nTraining windows {dv['train_windows']}, steps/epoch {dv['steps_per_epoch']}, mean log-target {dv['train_mean_log_target']:.3f}.")
p()
p("### T-B1 generator checks (500 independent daily-sum datasets unless noted)")
g = ra["generator_checks"]
for k, v in g.items():
    p(f"- {k}: {v}")
p()
p("### T-B2 oracle A1b policy (cash fraction rule c_low/c_high by true holding-week state; risky split equally)")
p("Registered 20 datasets, 96 test weeks. MC = 1000 fresh groups of 20 datasets.")
p("| lambda | rule | (c_low,c_high) | mean dCEQ (reg-20) | SE | mean/SE | passes >2SE | MC E[d] | MC SD/dataset | MC P(pass) |")
p("|---:|---|---|---:|---:|---:|:--:|---:|---:|---:|")
names = {"population_optimal": "loss-optimal (pop., 1500 datasets)", "hindsight_on_registered_test": "hindsight on the 20 test sets",
         "selected_on_registered_train": "selected on 20 training periods", "state_blind_population_optimal": "state-blind constant cash"}
for lam, e in ra["oracle_A1b"].items():
    for n, v in e.items():
        r_ = v["registered_20"]
        p(f"| {lam} | {names[n]} | {tuple(v['rule_c_low_c_high'])} | {r_['mean']:.4f} | {r_['se']:.4f} | {r_['ratio']:.2f} | "
          f"{'yes' if r_['passes_gt_2se'] else 'no'} | {v['mc_expected_delta']:.4f} | {v['mc_sd_per_dataset']:.4f} | {v['mc_pass_probability_mean_gt_2se']:.3f} |")
p()
p("### T-B3 power map, lambda 0.5 (c_low = 0 row; 1000 groups x 20 datasets)")
p("| c_high | E[d] | SD/dataset | P(mean > 2SE) |")
p("|---:|---:|---:|---:|")
for row in pg["0.5"]["grid"]:
    if row["c_low"] == 0.0:
        p(f"| {row['c_high']:.1f} | {row['expected']:.4f} | {row['sd']:.4f} | {row['p_pass']:.3f} |")
p()
p("Best-power rule by lambda (grid step 0.1): " + "; ".join(
    f"lambda {l}: ({v['max_power_rule']['c_low']},{v['max_power_rule']['c_high']}) E={v['max_power_rule']['expected']:.4f} "
    f"SD={v['max_power_rule']['sd']:.4f} P={v['max_power_rule']['p_pass']:.3f}" for l, v in pg.items()))
p()
p("### T-B4 learned Linear controllers on the same 20 datasets (refits with repo fit_policy; diagnostics)")
p("| variant | mean dCEQ | SE | mean/SE | SD/dataset |")
p("|---|---:|---:|---:|---:|")
for k, v in ra["learned_diagnostics"].items():
    p(f"| {k} | {v['mean']:.4f} | {v['se']:.4f} | {v['ratio']:.2f} | {v['sd_per_dataset']:.4f} |")
p()
p("Independent replay of the stored allocations: " + "; ".join(
    f"{k}: mean {v['mean']:.6f}, SE {v['se']:.6f}, max|diff vs stored| {v['max_abs_diff']:.1e}"
    for k, v in ra["stored_replay_independent"].items()))
p()
p("### T-B5 what the stored A1b allocations do (test weeks, by true state)")
p("| seed | mean cash, low-vol weeks | mean cash, high-vol weeks | corr(cash, high-vol) | mean max single-asset weight | weeks with max weight > 0.99 |")
p("|---:|---:|---:|---:|---:|---:|")
for r_ in ra["learned_behaviour_from_saved_A1b"]["per_dataset"]:
    p(f"| {r_['seed']} | {r_['cash_low']:.3f} | {r_['cash_high']:.3f} | {r_['corr_cash_state']:.2f} | "
      f"{r_['max_single_risky_weight_mean']:.2f} | {r_['n_vertex_like']} |")
(OUT / "tables.md").write_text("\n".join(lines), "utf-8")
print("\n".join(lines))
