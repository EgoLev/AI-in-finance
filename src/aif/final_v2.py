"""Explicitly opted-in v2 T and T26 evaluations; each has its own immutable LOCK."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd

from . import experiment, final_test, ladder, manifest, metrics, schedule, train, tune
from .data import Standardizer, build_calendar, build_dataset, load_daily
from .folds import final_split


LABELS = {
    "T": "already seen in iteration 1",
    "T26": "indicative, low power; period previously parsed by the exploration notebook",
}
CONFIRMATIONS = {"T": "RUN ITER2 T ALREADY SEEN", "T26": "RUN ITER2 T26 INDICATIVE"}


def check_lock(lock, *, resume=False):
    extras = (lock.parent / "coefficients.csv").exists() or any((lock.parent / "raw/series").glob("*.npz"))
    if extras and (resume or not lock.exists()):
        raise RuntimeError("LOCK is final: v2 evaluation artifacts already exist; no restart or resume")
    return final_test.check_final_lock(lock, resume=resume)


def evaluation_protocol(target):
    if target not in LABELS or not experiment.v2() or experiment.dry_chain():
        raise ValueError("V2 final evaluation requires explicit T or T26 outside dry runs")
    p = deepcopy(ladder.protocol())
    if target == "T26":
        p["data"].update({k: p["evaluation"]["t26"][k]
                          for k in ("development_end", "test_start", "test_end")})
        p["evaluation"]["bootstrap"]["expected_block_weeks"] = p["evaluation"]["t26"]["expected_block_weeks"]
    return p


def persist_model(out, name, model, scaler, spec, config, seed, training, evaluation, label):
    path = out / "raw/models" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(spec=spec, config=config, seed=seed, feature_names=training.feature_names,
                features=tune._feature_spec(spec, config, ladder.protocol()), label=label,
                training_execution=[str(x) for x in training.weeks.execution],
                evaluation_execution=[str(x) for x in evaluation.weeks.execution])
    np.savez_compressed(path, scaler_mean=scaler.mean, scaler_std=scaler.std,
                        **{f"state.{key}": value.numpy() for key, value in model.state_dict().items()},
                        meta=np.array(json.dumps(meta)))


def coefficient_rows(model, scaler, names, *, fold, seed, label):
    if not hasattr(model, "linear"):
        return []  # MLPs have no single beta; all fitted tensors remain in raw/models.
    beta = model.linear.weight.detach().numpy().reshape(-1)
    return [dict(fold=fold, seed=seed, feature=name, beta=float(beta[i]),
                 beta_input_units=float(beta[i] / scaler.std[i]), scaler_mean=float(scaler.mean[i]),
                 scaler_std=float(scaler.std[i]), label=label) for i, name in enumerate(names)]


def run(target, *, confirm, resume=False, workers=1):
    """Training precedes the irreversible metric flag; no search or period-specific tuning."""
    p = evaluation_protocol(target)
    if confirm != CONFIRMATIONS[target]:
        raise ValueError(f'Type the exact confirmation: --confirm "{CONFIRMATIONS[target]}"')
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest.gate()
    champion, spec = ladder.final_champion()
    selected = ladder.selection(champion)
    config = selected["configs"]["T"]
    if selected["updates"]["T"] != config["updates"]:
        raise ValueError("Final schedule differs from the frozen selection")
    out = ladder.directory("final" if target == "T" else "final_T26")
    lock = out / "LOCK"
    previous = check_lock(lock, resume=resume)
    expected = dict(final_test.identity(champion, spec), target=target, label=LABELS[target])
    if resume:
        final_test._check_identity(previous, expected)
    # This is the only entry point which admits 2026 daily observations.
    daily = load_daily(final=True, indicative_2026=target == "T26", root=ladder.ROOT,
                       protocol=p, start=tune._warmup(spec, config, p))
    if daily.index.max() > pd.Timestamp(p["data"]["test_end"]):
        raise ValueError("Data exceeded the explicitly authorised evaluation boundary")
    calendar = build_calendar(daily.index)
    split = final_split(calendar, p, final=True, train_start=tune._start(spec, config, p))
    ds = build_dataset(daily, calendar, tune._feature_spec(spec, config, p))
    training, test = tune._investable(ds.slice(split.train_idx)), ds.slice(split.val_idx)
    if len(test.weeks) < 2 or not len(training.weeks):
        raise ValueError("Empty training or evaluation period")
    if target == "T26" and len(test.weeks) != p["evaluation"]["t26"]["expected_weeks"]:
        raise ValueError("T26 must contain the predeclared 38 complete holding weeks")
    scaler = Standardizer().fit(training.X, training.mask)
    x, v = scaler.transform(training.X), scaler.transform(test.X)
    floor_ds = build_dataset(daily, calendar, {}).slice(split.val_idx)
    momentum_ds = build_dataset(daily, calendar, {"momentum": [26]}).slice(split.val_idx)
    seeds = [0] if spec["model.kind"] == "linear" else p["tuning"]["stage2_seeds"]
    k, alpha = tune._strategy(spec, config)
    gamma, default = p["objective"]["gamma"], p["objective"]["kappa_bp"]
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    record = final_test._open_lock(lock, expected, resume)
    trained, members, coefficients = {}, {}, []
    for bp in sorted(set([default, *p["evaluation"]["cost_grid_bp"]])):
        weights = []
        for seed in seeds:
            model = tune._model(spec, config, x.shape[-1], seed)
            fitted = schedule.fit(model, tune._batch(x, training), lr=config["lr"], l2=config["l2"],
                                  updates=int(config["updates"]), fee=bp / 10000, gamma=gamma, k=k, seed=seed)
            persist_model(out, f"bp{bp}_s{seed}", model, scaler, spec, config, seed, training, test, LABELS[target])
            fitted.history.assign(label=LABELS[target], target=target).to_csv(
                out / "raw/models" / f"bp{bp}_s{seed}_curve.csv", index=False)
            if bp == default:
                coefficients.extend(coefficient_rows(model, scaler, training.feature_names,
                                                     fold=target, seed=seed, label=LABELS[target]))
            weights.append(train.predict_weights(model, v, test.mask))
        members[bp] = [tune.Policy(test, w, k, alpha) for w in weights]
        if spec.get("strategy.ensemble", 1) != 1:
            weights = [np.mean(weights, axis=0)]
        trained[bp] = [tune.Policy(test, w, k, alpha) for w in weights]
    # Conservative boundary: even a crash immediately before the first metric makes this final.
    record["test_metrics_computed"] = True
    final_test._write_lock(lock, record)
    for bp, group in members.items():
        for seed, policy in zip(seeds, group, strict=True):
            series = tune._series(policy.execute(bp / 10000), test)
            series["label"] = np.array(LABELS[target])
            tune._save_series(out, f"bp{bp}", "member", seed, target, series)
    floor, momentum = tune.equal_weight(floor_ds), tune.momentum_tercile(momentum_ds)
    base = floor.execute(default / 10000)
    summaries, costs = [], []
    policies = {champion: trained[default], "1/N": [floor], "momentum_top_tercile": [momentum]}
    for name, group in policies.items():
        runs = [policy.execute(default / 10000) for policy in group]
        summaries.append(dict(target=target, label=LABELS[target], policy=name, weeks=len(test.weeks),
                              **pd.DataFrame([metrics.summary(r, base, gamma) for r in runs]).mean().to_dict()))
    for bp in p["evaluation"]["cost_grid_bp"]:
        row = dict(target=target, label=LABELS[target], kappa_bp=bp)
        for name, group in {"frozen": trained[default], "retrained": trained[bp],
                            "1/N": [floor], "momentum_top_tercile": [momentum]}.items():
            runs = [q.execute(bp / 10000) for q in group]
            row[name] = float(np.mean([metrics.annual_ce(r.net, gamma) for r in runs]))
            for seed, (q, r) in enumerate(zip(group, runs, strict=True)):
                series = tune._series(r, q.data)
                series["label"] = np.array(LABELS[target])
                tune._save_series(out, f"bp{bp}", name, seed, target, series)
        costs.append(row)
    inference = final_test.stationary_bootstrap(
        np.array([q.execute(default / 10000).net for q in trained[default]]), base.net,
        gamma=gamma, **p["evaluation"]["bootstrap"], periods_per_year=52)
    edge = summaries[0]["annual_ce"] - summaries[1]["annual_ce"]
    inference.update(target=target, label=LABELS[target], ce_difference_5bp=edge,
                     verdict=final_test.interpret(edge, inference["share_nonpositive"],
                                                  p["interpretation"]["share_nonpositive_max"]))
    for name, rows in (("summary", summaries), ("cost_table", costs), ("bootstrap", [inference]),
                       ("coefficients", coefficients)):
        tmp = out / f"{name}.csv.tmp"
        columns = (["fold", "seed", "feature", "beta", "beta_input_units", "scaler_mean", "scaler_std", "label"]
                   if name == "coefficients" else None)
        pd.DataFrame(rows, columns=columns).to_csv(tmp, index=False)
        tmp.replace(out / f"{name}.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    try:
        wealth = np.mean([(1 + q.execute(default / 10000).net).cumprod() for q in trained[default]], axis=0)
        ax.plot(test.weeks["next execution"], wealth, label=champion)
        ax.plot(test.weeks["next execution"], (1 + base.net).cumprod(), label="1/N")
        ax.set(title=f"{target}: {LABELS[target]}", ylabel="Growth after costs", xlabel="Execution close")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "final.png.tmp", format="png")
        (out / "final.png.tmp").replace(out / "final.png")
    finally:
        plt.close(fig)
    record["status"] = "done"
    final_test._write_lock(lock, record)
    return summaries
