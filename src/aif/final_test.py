"""Locked one-time evaluation, fixed-horizon training and paired inference."""

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

# Pytest also imports this filename as a top-level module in a src-layout checkout.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aif import ladder, metrics, train, tune
from aif.data import build_calendar, build_dataset, load_daily
from aif.folds import final_split, make_folds


def stationary_bootstrap(champion, benchmark, *, gamma, expected_block_weeks, n_resamples, seed,
                         periods_per_year=52):
    """Resample paired weeks, with circular geometric blocks common to every policy.

    For a non-ensemble champion, the statistic is the median of individual seed
    CEs minus the benchmark CE. Each seed retains its own portfolio and costs.
    """
    series = np.atleast_2d(np.asarray(champion, dtype=np.float64))
    base = np.asarray(benchmark, dtype=np.float64)
    if (series.ndim != 2 or base.ndim != 1 or series.shape[1] != len(base) or len(base) < 2
            or not np.isfinite(series).all() or not np.isfinite(base).all()
            or expected_block_weeks < 1 or n_resamples < 1):
        raise ValueError("Expected aligned finite weekly series and a positive bootstrap budget")
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples)
    n = len(base)
    def ce(values):
        return periods_per_year * (values.mean(axis=-1) - gamma / 2 * values.var(axis=-1, ddof=1))
    for first in range(0, n_resamples, 128):
        size = min(128, n_resamples - first)
        starts = rng.integers(n, size=(size, n))
        restart = rng.random((size, n)) < 1 / expected_block_weeks
        restart[:, 0] = True
        positions = np.arange(n)
        last = np.maximum.accumulate(np.where(restart, positions, 0), axis=1)
        indices = (np.take_along_axis(starts, last, axis=1) + positions - last) % n
        samples[first:first+size] = np.median([ce(s[indices]) for s in series], axis=0) - ce(base[indices])
    lower, upper = np.quantile(samples, [.05, .95])
    return dict(mean=float(samples.mean()), lower_90=float(lower), upper_90=float(upper),
                share_nonpositive=float(np.mean(samples <= 0)))


def interpret(ce_difference, share_nonpositive, share_max):
    """Pre-registered reading of the final test (docs/PROTOCOL.md, rule a)."""
    if not ce_difference > 0:
        return "no out-of-sample edge"
    return "statistically supported edge" if share_nonpositive < share_max else "suggestive but inconclusive"


def _train_seed(spec, config, x, development, updates, seed, fee, gamma):
    """Take exactly the prescribed AdamW steps. No test batch enters training."""
    k, _ = tune._strategy(spec, config)
    batch = tune._batch(x, development)
    model = tune._model(spec, config, x.shape[-1], seed)
    groups = [{"params": [v for n, v in model.named_parameters() if not n.endswith("bias")],
               "weight_decay": config["weight_decay"]},
              {"params": [v for n, v in model.named_parameters() if n.endswith("bias")], "weight_decay": 0.}]
    optimizer = torch.optim.AdamW(groups, lr=config["lr"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.train()
        for _ in range(updates):
            loss = train._loss(model, batch, gamma, fee, k)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite final training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval().requires_grad_(False)


def check_final_lock(lock):
    """Raise if results/final/LOCK exists, whether the earlier run finished or crashed."""
    try:
        content = lock.read_bytes()
    except FileNotFoundError:
        return
    try:
        record = json.loads(content)
    except ValueError:
        record = {}
    status = record.get("status") if isinstance(record, dict) else None
    if status == "done":
        raise RuntimeError("Final evaluation already locked (done): the final results have been published.")
    raise RuntimeError(f"Final evaluation already locked ({status or 'unknown status'}). "
                       "An earlier run may have crashed. Manual recovery requires a dated entry in "
                       "docs/DECISIONS.md before deleting results/final/.")


def run_final(final: bool, *, rehearse=False, workers=1):
    """Run the one-time final test (or the development-data rehearsal) and return the summary rows."""
    if final and rehearse:
        raise ValueError("--rehearse and --final are mutually exclusive")
    if final is not True and not rehearse:
        raise RuntimeError("The final test requires --final")
    if workers < 1:
        raise ValueError("workers must be positive")
    # ---- Lock, champion and output directory
    out = ladder.directory("final", dry_run=rehearse)
    lock = out / "LOCK"
    if not rehearse:
        check_final_lock(lock)
    champion, spec = ladder.current_champion() if rehearse else ladder.final_champion()
    if not champion or spec["model.kind"] == "equal_weight":
        raise ladder.LadderError("Final evaluation requires a decided model champion")
    selected = ladder.selection(champion)
    config = selected["config"]
    p = ladder.protocol()
    out.mkdir(parents=True, exist_ok=True)
    if not rehearse:
        record = dict(status="started", timestamp=datetime.now(timezone.utc).isoformat(),
                      git_commit=tune.git_commit(), champion_step=champion,
                      spec_hash=hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest())
        try:
            with lock.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2)
        except FileExistsError:
            check_final_lock(lock)
            raise

    # ---- Data window and split (same logic as the ladder steps)
    # Same data window logic as the ladder steps: respect data.start_year and the feature warm-up.
    start = tune._start(spec, config, p)
    daily = load_daily(final=final is True, start=tune._warmup(spec, config, p), root=ladder.ROOT, protocol=p)
    calendar = build_calendar(daily.index)
    fold = (make_folds(calendar, p, train_start=start)[-1] if rehearse
            else final_split(calendar, p, final=True, train_start=start))
    ds = build_dataset(daily, calendar, tune._feature_spec(spec, config, p))
    development, test = tune._investable(ds.slice(fold.train_idx)), ds.slice(fold.val_idx)
    x, v = train.standardise_split(development, test)
    updates = int(np.median(selected["fold_best_update"]))
    seeds = p["tuning"]["stage2_seeds"]
    gamma, default = p["objective"]["gamma"], p["objective"]["kappa_bp"]
    k, alpha = tune._strategy(spec, config)
    floor_ds = build_dataset(daily, calendar, {}).slice(fold.val_idx)
    floor = tune.Policy(floor_ds, floor_ds.mask / floor_ds.mask.sum(axis=1, keepdims=True))

    # ---- Retraining per cost level, frozen vs retrained evaluation
    def retrain(bp):
        jobs = {s: (spec, config, x, development, updates, s, bp / 10000, gamma) for s in seeds}
        models = dict(tune._jobs(_train_seed, jobs, workers))
        weights = [train.predict_weights(models[s], v, test.mask) for s in seeds]
        if spec["strategy.ensemble"] != 1:
            weights = [np.mean(weights, axis=0)]
        return [tune.Policy(test, w, k, alpha) for w in weights]

    frozen = retrain(default)
    tested = [policy.execute(default / 10000) for policy in frozen]
    base = floor.execute(default / 10000)
    summary = []
    for name, runs in (("champion", tested), ("1/N", [base])):
        stats = pd.DataFrame([metrics.summary(r, base, gamma) for r in runs]).median().to_dict()
        summary.append(dict(policy=name, champion_step=champion, weeks=len(base.net), **stats))
    cost = []
    for bp in p["evaluation"]["cost_grid_bp"]:
        fee = bp / 10000
        runs = tested if bp == default else [policy.execute(fee) for policy in frozen]
        retrained = runs if bp == default else [policy.execute(fee) for policy in retrain(bp)]
        cost.append({"kappa_bp": bp, "1/N": metrics.annual_ce((base if bp == default else floor.execute(fee)).net, gamma),
                     "frozen": np.median([metrics.annual_ce(r.net, gamma) for r in runs]),
                     "retrained": np.median([metrics.annual_ce(r.net, gamma) for r in retrained]),
                     "frozen_turnover": np.median([r.turnover.mean() for r in runs]),
                     "retrained_turnover": np.median([r.turnover.mean() for r in retrained])})
    # ---- Paired bootstrap, pre-registered reading, atomic publication
    net = np.array([r.net for r in tested])
    inference = stationary_bootstrap(net, base.net, gamma=gamma, **p["evaluation"]["bootstrap"],
                                     periods_per_year=p["objective"]["periods_per_year"])
    pd.DataFrame(summary).to_csv(out / "summary.csv.tmp", index=False)
    pd.DataFrame(cost).to_csv(out / "cost_table.csv.tmp", index=False)
    edge = summary[0]["annual_ce"] - summary[1]["annual_ce"]
    inference.update(ce_difference_5bp=float(edge), verdict=interpret(
        edge, inference["share_nonpositive"], p["interpretation"]["share_nonpositive_max"]))
    pd.DataFrame([inference]).to_csv(out / "bootstrap.csv.tmp", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    dates = test.weeks["next execution"]
    ax.plot(dates, np.median((1 + net).cumprod(axis=1), axis=0), label=f"{champion} (median wealth)")
    ax.plot(dates, (1 + base.net).cumprod(), label="1/N")
    ax.set(ylabel="Growth of one unit after costs", xlabel="Execution close")
    ax.legend()
    fig.tight_layout()
    try:
        fig.savefig(out / "final.png.tmp", format="png")
    finally:
        plt.close(fig)
    # Publish the summary last. A previous rehearsal may already have a complete set.
    if rehearse:
        (out / "summary.csv").unlink(missing_ok=True)
    for name in ("cost_table.csv", "bootstrap.csv", "final.png", "summary.csv"):
        os.replace(out / (name + ".tmp"), out / name)
    if not rehearse:
        record["status"] = "done"
        tmp = out / "LOCK.tmp"
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, lock)
    return summary
