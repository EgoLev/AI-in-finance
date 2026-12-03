"""Report-only development refits; no search and no final-period observations."""

import json

import numpy as np
import pandas as pd

from . import experiment, final_v2, ladder, manifest, schedule, tune
from .data import Standardizer


def champion_report(workers=1):
    if not experiment.v2() or experiment.dry_chain():
        raise ValueError("Champion robustness requires the completed real v2 ladder")
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest.gate()
    champion, spec = ladder.final_champion()
    selected, p = ladder.selection(champion), ladder.protocol()
    out = ladder.results_root()
    coefficients = []
    seeds = [0] if spec["model.kind"] == "linear" else p["tuning"]["stage2_seeds"]
    for fold in range(len(p["folds"]["validation_blocks"])):
        config = selected["configs"][str(fold)]
        for seed in seeds:
            path = ladder.directory(champion) / "raw/winners" / f"fold{fold}_s{seed}.npz"
            with np.load(path, allow_pickle=False) as saved:
                names = json.loads(str(saved["meta"]))["feature_names"]
                model = tune._model(spec, config, len(names), seed)
                import torch
                model.load_state_dict({key.removeprefix("state."): torch.from_numpy(saved[key])
                                       for key in saved.files if key.startswith("state.")})
                scaler = Standardizer()
                scaler.mean, scaler.std = saved["scaler_mean"], saved["scaler_std"]
                coefficients.extend(final_v2.coefficient_rows(model, scaler, names, fold=fold, seed=seed,
                                                              label="development outer refit"))
    config = selected["configs"]["T"]
    ds = tune._dataset(ladder.ROOT, tune._warmup(spec, config, p),
                       json.dumps(tune._feature_spec(spec, config, p), sort_keys=True))
    split = tune._fold_of(ds, p, tune._start(spec, config, p), "T")
    training = tune._investable(ds.slice(split.train_idx))
    scaler = Standardizer().fit(training.X, training.mask)
    for seed in seeds:
        model = tune._model(spec, config, training.X.shape[-1], seed)
        schedule.fit(model, tune._batch(scaler.transform(training.X), training), lr=config["lr"], l2=config["l2"],
                     updates=int(config["updates"]), fee=.0005, gamma=3, k=tune._rebalance(spec, config), seed=seed)
        coefficients.extend(final_v2.coefficient_rows(model, scaler, training.feature_names, fold="T", seed=seed,
                                                      label="development refit; no test evaluated"))
        final_v2.persist_model(out, f"development_T_s{seed}", model, scaler, spec, config, seed,
                               training, training.slice([]), "development refit; no test evaluated")
    columns = ["fold", "seed", "feature", "beta", "beta_input_units", "scaler_mean", "scaler_std", "label"]
    pd.DataFrame(coefficients, columns=columns).to_csv(out / "champion_coefficients.csv", index=False)
    rows = []
    for year in p["evaluation"]["start_year_robustness"]:
        altered = {**selected, "spec": {**spec, "data.start_year": year}}
        altered.pop("step", None)  # a distinct refit; never reuse the original cached portfolios
        jobs = {(f, seed): (altered["spec"], selected["configs"][str(f)], seed, f,
                            int(selected["configs"][str(f)]["updates"]), p)
                for f in range(len(p["folds"]["validation_blocks"])) for seed in seeds}
        results = dict(tune._jobs(tune._outer_fit_kept, jobs, workers))
        for f in range(len(p["folds"]["validation_blocks"])):
            c = selected["configs"][str(f)]
            fitted = {}
            for seed in seeds:
                r = results[f, seed]
                _, evaluation = tune._split(altered["spec"], c, f, p, "outer")
                fitted[seed] = tune.Policy(evaluation, r["weights"], r["k"], r["alpha"])
                dest = out / "start_year_robustness" / str(year)
                tune._save_winner(dest, f, seed, altered["spec"], c, c["updates"], r)
                stats, series = tune._ce_stats(fitted[seed], .0005, 3)
                tune._save_series(dest, "outer", c["config_id"], seed, f, series)
            policies = list(fitted.values())
            if spec.get("strategy.ensemble", 1) != 1:
                policies = [tune.Policy(evaluation, np.mean([q.weights for q in policies], axis=0), r["k"], r["alpha"])]
            for seed, q in enumerate(policies):
                rows.append(dict(start_year=year, fold=f, seed=seed, report_only=True,
                                 annual_ce=tune._ce_stats(q, .0005, 3)[0]["ce"]))
    pd.DataFrame(rows).to_csv(out / "start_year_robustness.csv", index=False)
    return rows
