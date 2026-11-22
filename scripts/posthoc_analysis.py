"""Post-hoc exploratory (not pre-registered). No training; original artifacts remain immutable."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aatc.data.snapshot import load_snapshot
from aatc.evaluation.inference import bootstrap_pair
from aatc.evaluation.metrics import paired_estimands
from aatc.evaluation.posthoc import (
    case_moves,
    decomposition,
    fold_means,
    hac_attribution,
    intensity,
    placebo_intensities,
    replay,
)
from aatc.evaluation.primary import check_deltas, load_run, risk_free, write_json
from aatc.walkforward import prepare_market, read_npz

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/final"
OUT = FINAL / "posthoc"
LABEL = "Post-hoc exploratory (not pre-registered)"


def csv(name: str, rows: list[dict] | pd.DataFrame) -> None:
    table = pd.DataFrame(rows)
    table.insert(0, "analysis_status", LABEL)
    table.to_csv(OUT / name, index=False, lineterminator="\n")


def main() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if (OUT / "analysis.json").exists():
        raise FileExistsError("post-hoc analysis already archived")
    original = json.loads((FINAL / "artifacts.json").read_text("utf-8"))["sha256"]
    for name, digest in original.items():
        assert hashlib.sha256((FINAL / name).read_bytes()).hexdigest() == digest
    primary = json.loads((FINAL / "primary.json").read_text("utf-8"))
    folder = ROOT / "results/runs" / primary["run_id"]
    config, _, completion, data = load_run(folder)
    assert config.training.lambda_ is not None
    ann, lam = config.evaluation.annualization, config.training.lambda_
    weekly = pd.read_csv(FINAL / "weekly_returns.csv")
    rf = weekly.risk_free.to_numpy()
    ladder = pd.read_csv(FINAL / "ladder.csv")
    names = [
        "spy",
        "60_40",
        "risk_matched",
        "ew",
        "static_optimal",
        "linear_ensemble",
        "mlp_ensemble",
        "transformer_ensemble",
        "linear_flat_ensemble",
    ]
    assert set(names) <= set(ladder.policy)
    csv("benchmarks.csv", ladder.set_index("policy").loc[names].reset_index())
    wealth = pd.read_csv(FINAL / "wealth.csv")
    csv("wealth.csv", wealth[["date", *names]])
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for name in names:
        ax.plot(pd.to_datetime(wealth.date), wealth[name], label=name.replace("_", " "))
    ax.set(title=LABEL, ylabel="Net wealth (initial = 1)")
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "wealth.png", dpi=180)
    plt.close(fig)
    rows = []
    # The additional same-static pairs support the presentation's comparison of all complexities.
    pairs = [("transformer_ensemble", "spy"), ("static_optimal", "spy")]
    pairs += [(n, "static_optimal") for n in names if n not in ("spy", "static_optimal")]
    for model, benchmark in pairs:
        a, b = weekly[model].to_numpy(), weekly[benchmark].to_numpy()
        ci, _ = bootstrap_pair(a, b, rf, config, config.evaluation.bootstrap.mean_block)
        point = paired_estimands(a, rf, ann, lam) - paired_estimands(b, rf, ann, lam)
        for i, metric in enumerate(("sharpe", "ceq")):
            rows.append(
                dict(
                    model=model,
                    benchmark=benchmark,
                    metric=metric,
                    estimate=point[i],
                    lower=ci[0, i],
                    upper=ci[1, i],
                )
            )
    csv("benchmark_cis.csv", rows)
    rows = []
    for name in ("transformer_ensemble", "linear_ensemble"):
        rows.append(
            dict(
                policy=name,
                **hac_attribution(
                    (weekly[name] - weekly.static_optimal).to_numpy(),
                    (weekly.spy - weekly.risk_free).to_numpy(),
                    8,
                    ann,
                ),
            )
        )
    csv("attribution.csv", rows)
    years = pd.to_datetime(weekly.execution).dt.year.to_numpy(dtype=np.int64)
    folds = [folder / f"folds/{y}" for y in completion["years"]]
    anchors = [
        np.asarray(json.loads((f / "anchor.json").read_text("utf-8"))["allocation"]) for f in folds
    ]
    allocations = [read_npz(f / "allocations.npz") for f in folds]
    learned = np.concatenate([a["transformer_ensemble"] for a in allocations])
    anchor_path = np.concatenate([a["static_optimal"] for a in allocations])
    fixed = fold_means(learned, years)
    mean_net = replay(fixed, data["Q"], data["R"], config.costs.kappa_bps_primary / 10000)
    base = paired_estimands(weekly.static_optimal.to_numpy(), rf, ann, lam)
    fixed_score = paired_estimands(mean_net, rf, ann, lam)
    check_deltas({"descriptive_fold_mean": float(fixed_score[0] - base[0])})
    decomp = decomposition(
        weekly.transformer_ensemble.to_numpy(),
        mean_net,
        weekly.static_optimal.to_numpy(),
        rf,
        ann,
        lam,
    )
    csv(
        "timing_tilt.csv",
        [dict(scope="full_path", **decomp)]
        + [
            dict(
                scope=str(y),
                **decomposition(
                    weekly.transformer_ensemble.to_numpy()[years == y],
                    mean_net[years == y],
                    weekly.static_optimal.to_numpy()[years == y],
                    rf[years == y],
                    ann,
                    lam,
                ),
            )
            for y in completion["years"]
        ],
    )
    csv(
        "fold_mean_path.csv",
        pd.DataFrame(
            dict(
                execution=weekly.execution,
                net_return=mean_net,
                A=fixed[:, 0],
                B=fixed[:, 1],
                C=fixed[:, 2],
            )
        ),
    )
    null = placebo_intensities(anchors, [len(a["static_optimal"]) for a in allocations], config)
    observed = float(intensity(learned, anchor_path))
    csv("placebo_intensity.csv", pd.DataFrame(dict(draw=np.arange(len(null)), mean_l1=null)))
    case_rows = []
    for name in ("transformer_ensemble", "static_optimal", "linear_ensemble"):
        a = np.concatenate([f[name] for f in allocations])
        case_rows.append(dict(policy=name, **case_moves(a[years == 2022])))
    csv("case2022.csv", case_rows)
    # No normalizer fitting or static optimization: only reconstruct causal sleeves and schedules.
    market = prepare_market(load_snapshot(config.data.snapshot_dir), config)
    rows = []
    fold_metrics = pd.read_csv(FINAL / "fold_metrics.csv")
    for year, f, anchor in zip(completion["years"], folds, anchors, strict=True):
        record = json.loads((f / "complete.json").read_text("utf-8"))
        mask = (market.schedule.exit <= pd.Timestamp(record["train_end"])).to_numpy()
        schedule = market.schedule.loc[mask]
        assert int(mask.sum()) == record["train_rows"]
        train = replay(
            np.tile(anchor, (int(mask.sum()), 1)),
            market.Q.numpy()[mask],
            market.R.numpy()[mask],
            config.costs.kappa_bps_primary / 10000,
        )
        trf = risk_free(
            {k: schedule[k].to_numpy() for k in ("decision", "execution", "exit")}, config
        )
        oos = fold_metrics.query("policy == 'static_optimal' and year == @year").iloc[0]
        rows.append(
            dict(
                year=year,
                A=anchor[0],
                B=anchor[1],
                C=anchor[2],
                train_rows=int(mask.sum()),
                train_sharpe=paired_estimands(train, trf, ann, lam)[0],
                oos_sharpe=oos.sharpe,
            )
        )
    csv("static_anchor.csv", rows)
    write_json(
        OUT / "analysis.json",
        dict(
            analysis_status=LABEL,
            run_id=primary["run_id"],
            bootstrap=primary["bootstrap"],
            hac_lag=8,
            hac_small_sample_correction=False,
            timing_tilt=decomp,
            transformer_intensity=observed,
            placebo_intensity_mean=float(null.mean()),
            intensity_percentile=float((null <= observed).mean() * 100),
            fold_mean_warning="Uses each fold's OOS mean weights: descriptive and not tradable.",
            original_inventory_sha256=hashlib.sha256(
                (FINAL / "artifacts.json").read_bytes()
            ).hexdigest(),
        ),
    )


if __name__ == "__main__":
    main()
