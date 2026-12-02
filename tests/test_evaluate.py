"""evaluate_step and the policies it compares, under the nested design (inner blocks select, outer blocks score)."""

import json
import shutil
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aif import evaluate, ladder, metrics, tune
from aif.backtest import BacktestResult
from aif.data import Dataset
from aif.folds import make_folds
from test_tune import toy_project

MOMENTUM = evaluate.MOMENTUM


def test_decided_evaluation_does_not_write(tmp_path, monkeypatch):
    from test_ladder import _select
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    path = tmp_path / "results/L0/selection.json"
    path.write_bytes(path.read_bytes() + b" ")
    before = {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "results").rglob("*") if p.is_file()}
    with pytest.raises(ladder.LadderError, match="already decided"):
        evaluate.evaluate_step("L0")
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "results").rglob("*") if p.is_file()}


@pytest.mark.real_gate
def test_evaluation_dirty_gate_writes_nothing(tmp_path, monkeypatch):
    from aif import manifest
    toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "check_protocol_guard", lambda: None)
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=True))
    with pytest.raises(manifest.DirtyTree):
        evaluate.evaluate_step("L0")
    assert not (tmp_path / "results").exists()


# ---- Independent helpers --------------------------------------------------------------------------------


def _objective(p):
    return p["objective"]["kappa_bp"] / 10000, p["objective"]["gamma"]


def _cat(runs):
    return BacktestResult(**{f.name: np.concatenate([getattr(r, f.name) for r in runs])
                             for f in fields(BacktestResult)})


def _bench_data(p, features, fold):
    """Outer block of a fold on the benchmark's own dataset (read through the cached builder)."""
    ds = tune._dataset(ladder.ROOT, p["data"]["warmup_start"], json.dumps(features, sort_keys=True))
    return ds.slice(make_folds(ds.weeks, p)[fold].val_idx)


def expected_equal_weight(mask):
    return mask / mask.sum(axis=1, keepdims=True)


def expected_momentum_weights(x, mask):
    """Held iff the within-week percentile rank (average ties) of feature 0 among the available
    industries exceeds 2/3; equal weight; all available industries if none qualifies."""
    out = np.zeros(mask.shape)
    for t in range(len(x)):
        avail = np.flatnonzero(mask[t])
        v = x[t, avail]
        pct = np.array([(np.sum(v < a) + (np.sum(v == a) + 1) / 2) / len(v) for a in v])
        held = avail[pct > 2 / 3]
        if not len(held):
            held = avail
        out[t, held] = 1 / len(held)
    return out


def _mlp_spec(**patch):
    spec = ladder.resolve_spec(ladder.step_config("L1"), {})
    return {**spec, "model.kind": "mlp", **patch}


def _mlp_config(ident="X-00", lr=.03, lookback=12, **extra):
    return dict(config_id=ident, lr=lr, weight_decay=1e-3, momentum_lookback_weeks=lookback,
                width=4, depth=1, activation="tanh", dropout=0., **extra)


def _write_selection(step, spec, configs, updates, *, champion_before=None, seeds=(0, 1, 2)):
    out = ladder.directory(step)
    out.mkdir(parents=True, exist_ok=True)
    selection = dict(step=step, spec=spec, configs=configs, updates=updates, fold_val_ce=[0., 0.], score=0.,
                     seeds=list(seeds), champion_before=champion_before, n_configs_step=7, n_configs_total=9,
                     n_candidates=14)
    (out / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    return selection


def _linear_chain(tmp_path, monkeypatch, order):
    """Toy project with L0 and L1 run and decided (a linear champion)."""
    p, daily = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = order
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in order[:2]:
        tune.run_step(step, workers=1)
        ladder.decide(step)
    return p, daily


# ---- Dry-run tables ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["L0", "L1"])
def test_dry_run_tables(tmp_path, monkeypatch, step):
    p, _ = toy_project(tmp_path, monkeypatch)
    selected = tune.run_step(step, workers=1, dry_run=True)
    out = ladder.directory(step, True)
    assert set((tmp_path / "results").iterdir()) == {out.parent}
    assert set(out.parent.iterdir()) == {out}
    assert all((out / filename).stat().st_size for filename in evaluate.OUTPUTS)
    fee5, gamma = _objective(p)
    assert fee5 == .0005 and selected["seeds"] == [0]

    # policies recomputed independently of evaluate.py
    equal_data = _bench_data(p, {}, 0)
    equal = tune.Policy(equal_data, expected_equal_weight(equal_data.mask))
    mom_data = _bench_data(p, {"momentum": [26]}, 0)
    momentum = tune.Policy(mom_data, expected_momentum_weights(mom_data.X[..., 0], mom_data.mask))
    policies = {"1/N": equal, MOMENTUM: momentum, "champion": equal}
    if step == "L1":
        challenger, = tune.materialize(selected, [0], [0], p)[0]
        policies["challenger"] = challenger
    names = list(policies) if step == "L1" else ["1/N", MOMENTUM]

    def ce(name, fee=fee5, k=None):
        return metrics.annual_ce(policies[name].execute(fee, k).net, gamma)

    fold = pd.read_csv(out / "fold_table.csv", index_col="fold")
    costs = pd.read_csv(out / "cost_table.csv", index_col="kappa_bp")
    freq = pd.read_csv(out / "frequency_table.csv", index_col="k")
    assert list(fold.index) == ["0", "mean", "median", "min", "max"]
    expected_columns = ["1/N", MOMENTUM] if step == "L0" else [
        "1/N", MOMENTUM, "champion", "champion_seed_min", "champion_seed_max", "challenger",
        "challenger_seed_min", "challenger_seed_max", "challenger_updates", "challenger_is_1N"]
    assert list(fold) == expected_columns
    for name in names:
        value = ce(name)
        # one fold, one seed: the four summary rows all equal the fold value
        for row in ("0", "mean", "median", "min", "max"):
            assert fold.loc[row, name] == pytest.approx(value)
        # cost table at 5 bp = fold-table mean; one fold makes the concatenated series the same
        assert costs.loc[5, name] == pytest.approx(fold.loc["mean", name])
        assert costs.loc[5, name + "_concatenated"] == pytest.approx(costs.loc[5, name])
        assert freq.loc[1, name] == pytest.approx(costs.loc[5, name])      # k = 1 is the default rebalancing
        for bp in costs.index:
            assert costs.loc[bp, name] == pytest.approx(ce(name, bp / 10000))
            assert costs.loc[bp, name + "_concatenated"] == pytest.approx(costs.loc[bp, name])
        for k in freq.index:
            assert freq.loc[k, name] == pytest.approx(ce(name, fee5, k))
            assert freq.loc[k, name + "_concatenated"] == pytest.approx(freq.loc[k, name])
    if step == "L1":
        assert fold.loc["0", "champion"] == pytest.approx(fold.loc["0", "1/N"])      # no earlier champion: 1/N
    assert abs(fold.loc["0", MOMENTUM] - fold.loc["0", "1/N"]) > 1e-4           # the benchmark is a different policy
    assert costs.loc[0, MOMENTUM] > costs.loc[10, MOMENTUM]                       # costs are charged
    assert selected["fold_val_ce"][0] == pytest.approx(fold.loc["0", "challenger" if step == "L1" else "1/N"])
    assert selected["score"] == pytest.approx(selected["fold_val_ce"][0])
    assert pd.read_csv(out / "trials_count.csv").iloc[0].to_dict() == dict(
        step=step, n_configs_step=selected["n_configs_step"], n_configs_total=selected["n_configs_total"],
        n_candidates=selected["n_candidates"])

    if step == "L1":
        assert fold.loc["0", "challenger_updates"] == selected["updates"]["0"]
        assert str(fold.loc["0", "challenger_is_1N"]) == str(selected["updates"]["0"] == 0)
        for name in ("champion", "challenger"):
            assert fold.loc["0", name + "_seed_min"] == fold.loc["0", name + "_seed_max"] == pytest.approx(
                fold.loc["0", name])
        assert abs(fold.loc["0", "challenger"] - fold.loc["0", "champion"]) > 1e-4  # a trained model, not 1/N
        regime = pd.read_csv(out / "regime_check.csv").set_index("scenario")
        assert list(regime.index) == ["all weeks", "without 2008", "without 2020"]
        edge = ce("challenger") - ce("1/N")
        assert regime.loc["all weeks", "weeks"] == len(equal_data.weeks)
        assert regime.loc["all weeks", "edge"] == pytest.approx(edge)
        assert regime.loc["all weeks", "edge_bp"] == pytest.approx(1e4 * edge)
        assert regime.loc["without 2008", "edge"] == pytest.approx(edge)           # toy data has no 2008 or 2020
        assert not regime.regime_dependent.any()
        trials = pd.read_csv(out / "trials.csv")
        assert {"inner", "outer"} <= set(trials.part) and set(trials.step) == {"L1"}
    else:
        assert "champion" not in fold and "challenger" not in fold
        regime = pd.read_csv(out / "regime_check.csv")
        assert regime.empty and list(regime) == evaluate.REGIME_COLUMNS

    # sub-periods: the toy "sample" period lies inside the block; the 2008 and 2020 periods hold no week
    periods = pd.read_csv(out / "subperiods.csv")
    dates = equal_data.weeks.execution
    mask = dates.between(*p["evaluation"]["subperiods"]["sample"]).to_numpy()
    assert mask.sum() == 26
    for name in names:
        policy = policies[name]
        bt = policy.execute(fee5)
        sample = periods[(periods.policy == name) & (periods.subperiod == "sample")].iloc[0]
        assert sample.weeks == mask.sum()
        assert sample.annual_ce == pytest.approx(metrics.annual_ce(bt.net[mask], gamma))
        assert sample.annual_return == pytest.approx(metrics.annual_return(bt.net[mask]))
        assert sample.annual_vol == pytest.approx(metrics.annual_vol(bt.net[mask]))
        assert sample.turnover == pytest.approx(metrics.mean_turnover(bt.turnover[mask]))
        empty = periods[(periods.policy == name) & (periods.subperiod == "2008")].iloc[0]
        assert empty.weeks == 0 and np.isnan(empty.annual_ce)
        concentration = pd.read_csv(out / "turnover_concentration.csv")
        row = concentration[(concentration.policy == name) & (concentration.fold == "0")].iloc[0]
        assert row.mean_turnover == pytest.approx(metrics.mean_turnover(bt.turnover))
        assert row.effective_n == pytest.approx(metrics.effective_n(bt.weights))
        assert row.avg_max_weight == pytest.approx(metrics.avg_max_weight(bt.target_weights))
        overall = concentration[(concentration.policy == name) & (concentration.fold == "overall")].iloc[0]
        assert overall.mean_turnover == pytest.approx(row.mean_turnover)


def test_dry_run_momentum_column_is_the_independent_top_tercile(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    tune.run_step("L0", workers=1, dry_run=True)
    fold = pd.read_csv(ladder.directory("L0", True) / "fold_table.csv", index_col="fold")
    data = _bench_data(p, {"momentum": [26]}, 0)
    weights = expected_momentum_weights(data.X[..., 0], data.mask)
    assert (weights > 0).sum(axis=1).max() == 2 and np.allclose(weights.sum(axis=1), 1)   # top third of 4 industries
    fee, gamma = _objective(p)
    net = tune.Policy(data, weights).execute(fee).net
    assert fold.loc["0", MOMENTUM] == pytest.approx(metrics.annual_ce(net, gamma))


# ---- Multi-fold evaluation with k and alpha ----------------------------------------------------------------


def test_multifold_evaluate_matches_independent_recomputation(tmp_path, monkeypatch):
    """2 folds x 3 seeds, an MLP challenger with k = 2 / 4 and alpha = 0.5, one fold at 0 updates (= 1/N)."""
    p, _ = toy_project(tmp_path, monkeypatch)
    p["evaluation"]["regime_years"] = [1999, 2000]
    p["evaluation"]["subperiods"]["straddle"] = ["1999-07-01", "2000-06-30"]
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    seeds = [0, 1, 2]
    fee, gamma = _objective(p)
    champion_cfg = _mlp_config("L1-00", lr=.05, lookback=26)
    _write_selection("L1", _mlp_spec(), {"0": champion_cfg, "1": champion_cfg, "T": champion_cfg},
                     {"0": 15, "1": 15, "T": 15})
    spec = _mlp_spec(**{"strategy.rebalance_weeks": "tuned", "strategy.alpha": "tuned"})
    configs = {"0": _mlp_config("L10-00~a", rebalance_weeks=2, alpha=.5),
               "1": _mlp_config("L10-00~b", lookback=26, rebalance_weeks=4, alpha=.5)}
    _write_selection("L10", spec, configs, {"0": 10, "1": 0}, champion_before="L1")
    evaluate.evaluate_step("L10", workers=1)
    out = ladder.directory("L10")
    assert all((out / filename).stat().st_size for filename in evaluate.OUTPUTS)

    chall = tune.materialize(ladder.selection("L10"), [0, 1], seeds, p)
    champ = tune.materialize(ladder.selection("L1"), [0, 1], seeds, p)
    # U = 0 is the 1/N benchmark itself: weekly and alpha 1, whatever k and alpha the configuration carries
    assert all(q.k == 2 and q.alpha == .5 for q in chall[0]) and all(q.k == 1 and q.alpha == 1. for q in chall[1])
    assert np.ptp([q.weights for q in chall[0]], axis=0).max() > 0                       # seeds differ in fold 0
    equal, mom = {}, {}
    for f in (0, 1):
        data = _bench_data(p, {}, f)
        equal[f] = [tune.Policy(data, expected_equal_weight(data.mask))] * 3
        data = _bench_data(p, {"momentum": [26]}, f)
        mom[f] = [tune.Policy(data, expected_momentum_weights(data.X[..., 0], data.mask))] * 3
    np.testing.assert_allclose(chall[1][0].weights, equal[1][0].weights, atol=1e-12)     # 0 updates is 1/N
    policies = {"1/N": equal, MOMENTUM: mom, "champion": champ, "challenger": chall}

    def runs(fee_, k=None):
        return {n: {f: [q.execute(fee_, k) for q in qs] for f, qs in blocks.items()} for n, blocks in policies.items()}

    def fold_ces(rr, name):
        return {f: [metrics.annual_ce(r.net, gamma) for r in rr[name][f]] for f in (0, 1)}

    def grid_row(rr, name):
        mean = float(np.mean([np.mean(v) for v in fold_ces(rr, name).values()]))
        concatenated = float(np.mean([metrics.annual_ce(_cat([rr[name][f][s] for f in (0, 1)]).net, gamma)
                                      for s in range(3)]))
        return mean, concatenated

    base = runs(fee)
    fold = pd.read_csv(out / "fold_table.csv", index_col="fold")
    costs = pd.read_csv(out / "cost_table.csv", index_col="kappa_bp")
    freq = pd.read_csv(out / "frequency_table.csv", index_col="k")
    assert list(fold.index) == ["0", "1", "mean", "median", "min", "max"]
    for name in policies:
        ces = fold_ces(base, name)
        for f in (0, 1):
            assert fold.loc[str(f), name] == pytest.approx(np.mean(ces[f]))
            if name in ("champion", "challenger"):
                assert fold.loc[str(f), name + "_seed_min"] == pytest.approx(min(ces[f]))
                assert fold.loc[str(f), name + "_seed_max"] == pytest.approx(max(ces[f]))
        values = [np.mean(ces[0]), np.mean(ces[1])]
        for label, op in (("mean", np.mean), ("median", np.median), ("min", np.min), ("max", np.max)):
            assert fold.loc[label, name] == pytest.approx(op(values))
    assert fold.loc["0", "challenger_seed_max"] > fold.loc["0", "challenger_seed_min"] + 1e-9
    assert fold.loc["1", "challenger_seed_max"] == pytest.approx(fold.loc["1", "challenger_seed_min"])
    assert fold.loc["1", "challenger"] == pytest.approx(fold.loc["1", "1/N"], abs=1e-12)   # U = 0 earns exactly 1/N
    assert fold.loc[["0", "1"], "challenger_updates"].tolist() == [10, 0]
    assert [str(v) for v in fold.loc[["0", "1"], "challenger_is_1N"]] == ["False", "True"]
    assert fold.loc["mean", "challenger_updates"] == 5

    # cost table: the mean over folds (and the concatenated series) at every cost
    for bp in costs.index:
        rr = base if bp == 5 else runs(bp / 10000)
        for name in policies:
            mean, concatenated = grid_row(rr, name)
            assert costs.loc[bp, name] == pytest.approx(mean)
            assert costs.loc[bp, name + "_concatenated"] == pytest.approx(concatenated)
    assert abs(costs.loc[5, "challenger"] - costs.loc[5, "challenger_concatenated"]) > 1e-9
    assert costs.loc[5, "challenger"] == pytest.approx(fold.loc["mean", "challenger"])
    # frequency table: frozen policies re-executed at k, mean over folds; k = 1 equals the 5 bp row for k = 1 policies
    for k in freq.index:
        rr = runs(fee, k)
        for name in policies:
            mean, concatenated = grid_row(rr, name)
            assert freq.loc[k, name] == pytest.approx(mean)
            assert freq.loc[k, name + "_concatenated"] == pytest.approx(concatenated)
    for name in ("1/N", MOMENTUM, "champion"):
        assert freq.loc[1, name] == pytest.approx(costs.loc[5, name])
    assert freq.loc[1, "challenger"] != pytest.approx(costs.loc[5, "challenger"], abs=1e-9)
    assert json.loads(freq["retrained_challenger_k"].iloc[0]) == {"0": 2, "1": 1}   # effective k: fold 1 is 1/N
    assert freq["retrained_challenger_k"].nunique() == 1

    # concentration: mean over seeds per fold, and over the concatenated series for "overall"
    table = pd.read_csv(out / "turnover_concentration.csv", dtype={"fold": str})
    for name in policies:
        for fold_name, blocks in (("0", [0]), ("1", [1]), ("overall", [0, 1])):
            rows = [_cat([base[name][f][s] for f in blocks]) for s in range(3)]
            floor = [_cat([base["1/N"][f][s] for f in blocks]) for s in range(3)]
            expected = pd.DataFrame([dict(
                mean_turnover=metrics.mean_turnover(r.turnover), effective_n=metrics.effective_n(r.weights),
                avg_max_weight=metrics.avg_max_weight(r.target_weights),
                cost_share_of_gross_edge=metrics.cost_share_of_gross_edge(r.gross, r.cost, b.gross))
                for r, b in zip(rows, floor)]).mean()
            row = table[(table.policy == name) & (table.fold == fold_name)].iloc[0]
            for column in expected.index:
                assert row[column] == pytest.approx(expected[column], nan_ok=True), (name, fold_name, column)
    row = table[(table.policy == "challenger") & (table.fold == "0")].iloc[0]
    executed = np.mean([metrics.avg_max_weight(q.execute(fee).weights) for q in chall[0]])
    assert abs(row.avg_max_weight - executed) > 1e-9      # concentration of the targets, not of the smoothed weights

    # sub-periods on the concatenated series (dates of both folds)
    dates = pd.concat([equal[f][0].data.weeks.execution for f in (0, 1)], ignore_index=True)
    periods = pd.read_csv(out / "subperiods.csv")
    for period, (start, end) in p["evaluation"]["subperiods"].items():
        keep = dates.between(start, end).to_numpy()
        for name in policies:
            cats = [_cat([base[name][f][s] for f in (0, 1)]) for s in range(3)]
            row = periods[(periods.policy == name) & (periods.subperiod == period)].iloc[0]
            assert row.weeks == keep.sum()
            if keep.sum() > 1:
                assert row.annual_ce == pytest.approx(np.mean([metrics.annual_ce(c.net[keep], gamma) for c in cats]))
                assert row.turnover == pytest.approx(np.mean([metrics.mean_turnover(c.turnover[keep]) for c in cats]))
            else:
                assert np.isnan(row.annual_ce)
    straddle = periods[(periods.policy == "challenger") & (periods.subperiod == "straddle")].iloc[0]
    assert 0 < straddle.weeks < len(dates) and dates[dates.between("1999-07-01", "2000-06-30")].dt.year.nunique() == 2

    # regime table: challenger minus champion on the concatenated series, mean over seeds, by execution year
    regime = pd.read_csv(out / "regime_check.csv").set_index("scenario")
    assert list(regime.index) == ["all weeks", "without 1999", "without 2000"]
    years = dates.dt.year.to_numpy()
    chall_cat = [_cat([base["challenger"][f][s] for f in (0, 1)]) for s in range(3)]
    champ_cat = [_cat([base["champion"][f][s] for f in (0, 1)]) for s in range(3)]
    edges = {}
    for scenario, keep in (("all weeks", years > 0), ("without 1999", years != 1999), ("without 2000", years != 2000)):
        per_seed = [metrics.annual_ce(a.net[keep], gamma) - metrics.annual_ce(b.net[keep], gamma)
                    for a, b in zip(chall_cat, champ_cat)]
        edges[scenario] = np.mean(per_seed)
        assert regime.loc[scenario, "weeks"] == keep.sum()
        assert regime.loc[scenario, "edge"] == pytest.approx(edges[scenario])
        assert regime.loc[scenario, "edge_bp"] == pytest.approx(1e4 * edges[scenario])
        if scenario == "all weeks":
            assert abs(np.mean(per_seed) - np.median(per_seed)) > 1e-12      # mean over seeds, not median
    flips = [bool(edges[s] * edges["all weeks"] < 0) for s in regime.index]
    assert regime.flips_sign.tolist() == flips
    assert (regime.regime_dependent == any(flips)).all()

    assert pd.read_csv(out / "trials_count.csv").iloc[0].to_dict() == dict(step="L10", n_configs_step=7,
                                                                           n_configs_total=9, n_candidates=14)


# ---- Ensemble (L9) ------------------------------------------------------------------------------------------


def test_ensemble_averages_seed_target_weights_before_costs(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    seeds = [0, 1, 2]
    mlp = _mlp_spec()
    ensemble = ladder.resolve_spec(ladder.step_config("L9"), mlp)
    assert ensemble["strategy.ensemble"] == 5 and mlp["strategy.ensemble"] == 1
    config, updates = _mlp_config(), 12
    singles = tune.outer_policy(mlp, config, 0, updates, seeds, p)
    weights = np.array([q.weights for q in singles])
    assert len({id(q) for q in singles}) == 3 and np.ptp(weights, axis=0).max() > 1e-6
    combined = tune.outer_policy(ensemble, config, 0, updates, seeds, p)
    assert len(combined) == 3 and len({id(q) for q in combined}) == 1       # one policy for every reported seed
    np.testing.assert_allclose(combined[0].weights, weights.mean(axis=0), atol=1e-12)
    selection = dict(spec=ensemble, configs={"0": config}, updates={"0": updates})
    again = tune.materialize(selection, [0], seeds, p)[0]
    np.testing.assert_allclose(again[0].weights, weights.mean(axis=0), atol=1e-12)
    assert len({id(q) for q in again}) == 1
    # averaging happens on the target weights: without costs the ensemble is the average, with costs it is not
    average = lambda fee: np.mean([q.execute(fee).net for q in singles], axis=0)
    np.testing.assert_allclose(combined[0].execute(0.).net, average(0.), atol=1e-12)
    fee, _ = _objective(p)
    assert np.abs(combined[0].execute(fee).net - average(fee)).max() > 1e-9
    assert combined[0].execute(fee).turnover.mean() < np.mean([q.execute(fee).turnover.mean() for q in singles])


# ---- Overlay (L10) ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ensemble", [False, True])
@pytest.mark.parametrize("updates", [[0, 0, 0], [0, 0, 4], [0, 2, 4]])
def test_inner_overlay_zero_updates_uses_weekly_one_over_n(monkeypatch, ensemble, updates):
    p = ladder.protocol()
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=6, freq="7D")}),
                   np.zeros((6, 2, 1)), np.array([[1.2, .9], [.8, 1.3], [1.1, .9]] * 2),
                   np.ones((6, 2), dtype=bool), ("momentum",))
    weights = np.full((6, 2), .5)

    def fake(spec, config, seed, block, protocol):
        fit = SimpleNamespace(best_update=updates[seed], stopped_update=10, flagged_dead=False, history=None)
        fitted_weights = weights if updates[seed] == 0 else np.tile([.7, .3], (6, 1))
        return fit, data, data, fitted_weights, fitted_weights

    monkeypatch.setattr(tune, "_inner_models", fake)
    spec = _mlp_spec(**{"strategy.ensemble": 5 if ensemble else 1, "strategy.rebalance_weeks": "tuned"})
    alphas = [0., .2, 1.]
    scored, _ = tune.inner_overlay(spec, {"rebalance_weeks": 4}, [0, 1, 2], 0, alphas, p)
    fee, gamma = _objective(p)
    benchmark = tune.equal_weight(data).execute(fee)
    assert np.max(np.abs(benchmark.net - tune.Policy(data, weights, 4, 0.).execute(fee).net)) > 1e-4
    group_updates = [int(round(float(np.median(updates))))] if ensemble else updates
    group_weights = [np.mean([fake(spec, {}, s, 0, p)[3] for s in range(3)], axis=0)] if ensemble else [
        fake(spec, {}, s, 0, p)[3] for s in range(3)]
    for alpha, rows in scored.items():
        for update, target, row in zip(group_updates, group_weights, rows, strict=True):
            expected = benchmark if update == 0 else tune.Policy(data, target, 4, alpha).execute(fee)
            np.testing.assert_array_equal(row["series"]["net"], expected.net)
            np.testing.assert_array_equal(row["series"]["turnover"], expected.turnover)
            assert row["ce"] == pytest.approx(metrics.annual_ce(expected.net, gamma))
            assert row["train_ce"] == pytest.approx(metrics.annual_ce(expected.net, gamma))


def test_overlay_averages_the_ensemble_before_alpha(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    seeds, alphas = [0, 1, 2, 3], [0., .5, 1.]
    mlp = _mlp_spec()
    ensemble = ladder.resolve_spec(ladder.step_config("L9"), mlp)
    config = _mlp_config()
    fee, gamma = _objective(p)
    fits = [tune._inner_models(ensemble, config, s, 0, p) for s in seeds]
    evaluation, training = fits[0][1], fits[0][2]
    assert np.ptp([f[3] for f in fits], axis=0).max() > 1e-6
    mean_w, mean_tw = (np.mean([f[i] for f in fits], axis=0) for i in (3, 4))

    scored, diagnostics = tune.inner_overlay(ensemble, config, seeds, 0, alphas, p)
    assert list(scored) == alphas and all(len(rows) == 1 for rows in scored.values())
    for alpha in alphas:
        bt = tune.Policy(evaluation, mean_w, 1, alpha).execute(fee)
        row = scored[alpha][0]
        assert row["ce"] == pytest.approx(metrics.annual_ce(bt.net, gamma))
        assert row["turnover"] == pytest.approx(bt.turnover.mean())
        assert row["train_ce"] == pytest.approx(
            metrics.annual_ce(tune.Policy(training, mean_tw, 1, alpha).execute(fee).net, gamma))
        np.testing.assert_allclose(row["series"]["net"], bt.net)
    # alpha acts on the averaged weights: it is not the average of the single-seed scores
    single = [tune.Policy(evaluation, f[3], 1, .5).execute(fee) for f in fits]
    assert abs(scored[.5][0]["ce"] - np.mean([metrics.annual_ce(b.net, gamma) for b in single])) > 1e-9
    assert diagnostics["best_update"] == float(np.median([f[0].best_update for f in fits]))
    # a non-ensemble champion is scored seed by seed
    separate, _ = tune.inner_overlay(mlp, config, seeds, 0, alphas, p)
    assert all(len(rows) == len(seeds) for rows in separate.values())
    for s, row in enumerate(separate[.5]):
        assert row["ce"] == pytest.approx(metrics.annual_ce(single[s].net, gamma))


@pytest.mark.parametrize("ensemble", [True, False])
def test_overlay_records_the_median_early_stop_step(monkeypatch, ensemble):
    p = ladder.protocol()
    seeds = [0, 1, 2, 3, 4]
    best = dict(zip(seeds, [10, 50, 20, 40, 30]))
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=6, freq="7D")}),
                   np.zeros((6, 3, 1)), np.full((6, 3), 1.01), np.ones((6, 3), dtype=bool), ("momentum",))
    weights = np.full((6, 3), 1 / 3)

    def fake(spec, config, seed, block, p_):
        fit = SimpleNamespace(best_update=best[seed], stopped_update=100 + seed, flagged_dead=bool(seed == 0),
                              history=None)
        return fit, data, data, weights, weights
    monkeypatch.setattr(tune, "_inner_models", fake)
    mlp = ladder.resolve_spec(ladder.step_config("L6"), ladder.step_config("L1")["spec"])
    spec = ladder.resolve_spec(ladder.step_config("L9"), mlp) if ensemble else mlp
    scored, diagnostics = tune.inner_overlay(spec, {}, seeds, 0, [.5], p)
    assert diagnostics["best_update"] == 30.0                          # median over seeds, not the first or the mean
    assert diagnostics["stopped_update"] == 100 and diagnostics["flagged_dead"] is True      # first seed's diagnostics
    assert len(scored[.5]) == (1 if ensemble else 5)
    scored, diagnostics = tune.inner_overlay(spec, {}, seeds[1:], 0, [.5], p)
    assert diagnostics["best_update"] == 35.0                          # even count: mean of the two middle seeds


def test_overlay_step_spec_accepts_the_champions_alpha_less_config(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    spec = ladder.resolve_spec(ladder.step_config("L10"), _mlp_spec())
    assert spec["strategy.alpha"] == "tuned"
    scored, _ = tune.inner_overlay(spec, _mlp_config(), [0, 1], 0, [0., .5, 1.], p)
    assert list(scored) == [0., .5, 1.]


# ---- Linear ensemble refused, overlay follows the champion --------------------------------------------------


def test_linear_ensemble_is_refused_without_fitting(tmp_path, monkeypatch):
    p, _ = _linear_chain(tmp_path, monkeypatch, ["L0", "L1", "L9", "L10"])
    for name in ("inner_fit", "outer_fit", "inner_overlay"):
        monkeypatch.setattr(tune, name, lambda *a, _name=name, **k: pytest.fail(f"{_name} ran for a refused step"))
    with pytest.raises(ladder.NoOpStep, match="not applicable.*linear") as refused:
        tune.run_step("L9", workers=1)
    assert not (ladder.directory("L9") / "selection.json").exists()
    row = ladder.record_not_applicable("L9", refused.value.reason)
    assert row["decision"] == "not applicable" and row["champion_before"] == "L1"
    assert ladder.current_champion()[0] == "L1"
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "not applicable" in doc and "Not run." in doc


def test_overlay_follows_the_l1_champion_and_chooses_alpha_on_inner_blocks(tmp_path, monkeypatch):
    p, _ = _linear_chain(tmp_path, monkeypatch, ["L0", "L1", "L9", "L10"])
    ladder.record_not_applicable("L9", "a seed ensemble of a linear model is identical to one fit")
    parent = ladder.selection("L1")
    calls = []
    original = {name: getattr(tune, name) for name in ("inner_fit", "outer_fit")}
    for name, function in original.items():
        monkeypatch.setattr(tune, name, lambda *a, _n=name, _f=function, **kw: (calls.append(_n), _f(*a, **kw))[1])
    overlay = tune.run_step("L10", workers=1)
    assert calls == ["outer_fit"] * 2                    # no retraining for the selection; one refit per outer fold
    assert overlay["champion_before"] == "L1"
    assert overlay["spec"] == {**parent["spec"], "strategy.alpha": "tuned"}
    assert overlay["config"] == overlay["configs"]["T"]
    assert overlay["configs"]["T"]["alpha"] == overlay["alpha"]["T"]
    assert overlay["updates"] == parent["updates"]       # the champion's U_t are kept
    grid = [d["alpha"] for d in tune.sample_configs(ladder.step_config("L10"), p)]
    for target in tune.targets(p):
        key = str(target)
        chosen = overlay["configs"][key]
        assert chosen["alpha"] == overlay["alpha"][key] and chosen["alpha"] in grid
        assert chosen["lr"] == parent["configs"][key]["lr"]
        assert chosen["weight_decay"] == parent["configs"][key]["weight_decay"]
        assert chosen["momentum_lookback_weeks"] == parent["configs"][key]["momentum_lookback_weeks"]
        # alpha is the best on the target's allowed inner blocks (ties: closest to 1), recomputed independently
        base = {k: v for k, v in parent["configs"][key].items() if k != "config_id"}
        per_block = []
        for block in tune.allowed_blocks(target, p):
            scored, _ = tune.inner_overlay(parent["spec"], base, [0], block, grid, p)
            per_block.append([scored[a][0]["ce"] for a in grid])
        scores = np.mean(per_block, axis=0)
        best = min(range(len(grid)), key=lambda i: (-round(scores[i], 12), abs(1 - grid[i])))
        assert chosen["alpha"] == grid[best]
        assert overlay["inner_scores"][key] == pytest.approx(scores[best])
    assert ladder.decide("L10")["champion_before"] == "L1"
    with pytest.raises(ladder.LadderError, match="later decisions"):
        ladder.record_not_applicable("L9", "again")


def test_alpha_selection_never_sees_the_outer_block(tmp_path, tmp_path_factory, monkeypatch):
    p, daily = _linear_chain(tmp_path, monkeypatch, ["L0", "L1", "L10"])
    other = tmp_path_factory.mktemp("perturbed")
    shutil.copytree(tmp_path, other, dirs_exist_ok=True)         # same decided L0 / L1, no L10 yet
    first = tune.run_step("L10", workers=1)
    dev = daily.loc[:p["data"]["development_end"]].copy()
    year = dev.index.year == 1999                                # outer block V_0 (and the inner block B_1 inside it)
    dev.loc[year] = np.random.default_rng(3).normal(-.001, .02, (year.sum(), dev.shape[1]))
    monkeypatch.setattr(ladder, "ROOT", other)
    monkeypatch.setattr(tune, "_daily", lambda root, start: (dev, tune.build_calendar(dev.index)))
    tune._dataset.cache_clear()
    second = tune.run_step("L10", workers=1)
    # target 0 only uses B_0, which ends before the outer block: unchanged although the outer data changed
    assert second["alpha"]["0"] == first["alpha"]["0"]
    assert second["configs"]["0"] == first["configs"]["0"]
    assert second["inner_scores"]["0"] == pytest.approx(first["inner_scores"]["0"], abs=1e-12)
    # the perturbation was effective: the outer score of fold 0 and the inner block B_1 of target 1 changed
    assert second["fold_val_ce"][0] != pytest.approx(first["fold_val_ce"][0], abs=1e-6)
    assert second["inner_scores"]["1"] != pytest.approx(first["inner_scores"]["1"], abs=1e-6)


# ---- Momentum benchmark ---------------------------------------------------------------------------------------


def test_momentum_tercile_is_the_top_third_of_the_available_industries():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 6, 1))
    v = x[..., 0]                                                 # a view: edits below change x
    mask = np.ones((40, 6), dtype=bool)
    v[0] = 1.5                                                    # all tied: nothing is above 2/3, so hold all
    mask[1, 3:] = False
    v[1, 3:] = 100.                                               # unavailable industries must not take part in the rank
    v[1, :3] = [1., 2., 3.]                                       # 3 available: only the top one (rank 1.0 > 2/3)
    mask[2, 1:] = False                                           # one available industry
    mask[3, :4] = False
    v[3, 4:] = [7., 7.]                                           # two tied available: pct 0.75 each > 2/3, both held
    v[4, :] = [1, 1, 1, 2, 3, 4]                                  # tie among the low ranks; top two held (5/6, 1)
    v[5, :] = [3, 3, 3, 3, 3, 4]                                  # one top, the rest tied at 0.5833 < 2/3
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=40, freq="7D")}),
                   x, np.where(mask, 1.01, 1.), mask, ("momentum",))
    policy = tune.momentum_tercile(data)
    expected = expected_momentum_weights(x[..., 0], mask)
    np.testing.assert_allclose(policy.weights, expected, atol=1e-15)
    assert policy.data is data and policy.k == 1 and policy.alpha == 1.
    np.testing.assert_allclose(policy.weights.sum(axis=1), 1)
    assert (policy.weights[~mask] == 0).all()
    np.testing.assert_allclose(policy.weights[0], 1 / 6)
    np.testing.assert_allclose(policy.weights[1], [0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(policy.weights[2], [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(policy.weights[3], [0, 0, 0, 0, .5, .5])
    np.testing.assert_allclose(policy.weights[4], [0, 0, 0, 0, .5, .5])
    np.testing.assert_allclose(policy.weights[5], [0, 0, 0, 0, 0, 1])
    held = (policy.weights[6:] > 0).sum(axis=1)
    assert ((held == 2) | (held == 1)).all() and (held == 2).any()       # the top third of six is two industries


# ---- R11: a dry-run evaluation compares with the real champion --------------------------------------------


def test_dry_run_evaluate_uses_the_real_prior_selection_not_the_dry_run_copy(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    fee, gamma = _objective(p)
    real, other = _mlp_config("L1-00", lr=.05, lookback=26), _mlp_config("L1-00", lr=.0005, lookback=12)
    _write_selection("L1", _mlp_spec(), {"0": real, "1": real, "T": real}, {"0": 15, "1": 15, "T": 15})
    dry = ladder.directory("L1", dry_run=True)  # a different champion in the dry-run directory
    dry.mkdir(parents=True)
    (dry / "selection.json").write_text(json.dumps(dict(
        step="L1", spec=_mlp_spec(), configs={"0": other, "T": other}, updates={"0": 15, "T": 15},
        fold_val_ce=[0.], score=0., seeds=[0], champion_before=None, n_configs_step=1, n_configs_total=1,
        n_candidates=1)),
        encoding="utf-8")
    challenger = _mlp_config("L10-00", lr=.03, lookback=12)
    out = ladder.directory("L10", dry_run=True)
    out.mkdir(parents=True)
    (out / "selection.json").write_text(json.dumps(dict(
        step="L10", spec=_mlp_spec(), configs={"0": challenger, "T": challenger}, updates={"0": 10, "T": 10},
        fold_val_ce=[0.], score=0., seeds=[0], champion_before="L1", n_configs_step=1, n_configs_total=1,
        n_candidates=1)),
        encoding="utf-8")

    def champion_ce(selection):
        policy, = tune.materialize(selection, [0], [0], p)[0]
        return metrics.annual_ce(policy.execute(fee).net, gamma)

    expected = champion_ce(ladder.selection("L1"))
    wrong = champion_ce(ladder.selection("L1", dry_run=True))
    assert abs(expected - wrong) > 1e-6  # the two champions are distinguishable
    evaluate.evaluate_step("L10", dry_run=True, workers=1)
    fold = pd.read_csv(out / "fold_table.csv", index_col="fold")
    assert fold.loc["0", "champion"] == pytest.approx(expected)
    assert fold.loc["0", "champion"] != pytest.approx(wrong, abs=1e-6)
    assert not (tmp_path / "results/L10").exists()  # still a dry run


# ---- R12: summary rows come from the fold rows only -------------------------------------------------------


def test_fold_table_summaries_are_computed_from_the_fold_rows_only():
    gamma = 5.
    folds = [0, 1, 2, 3]
    rng = np.random.default_rng(5)
    nets = {name: {f: [SimpleNamespace(net=rng.normal(0.001 * (f + 1) + shift, 0.01, 52)) for _ in range(2)]
                   for f in folds} for name, shift in (("1/N", 0.), ("challenger", .002))}
    selected = dict(updates={str(f): 5 for f in folds})
    table = evaluate._fold_table(nets, folds, gamma, selected).set_index("fold")
    assert list(table.index) == ["0", "1", "2", "3", "mean", "median", "min", "max"]
    for name in ("1/N", "challenger"):
        per_fold = np.array([np.mean([metrics.annual_ce(r.net, gamma) for r in nets[name][f]]) for f in folds])
        assert per_fold.std() > 1e-4  # the folds differ, so a polluted summary would show
        assert table.loc[["0", "1", "2", "3"], name].to_numpy() == pytest.approx(per_fold)
        for label, value in (("mean", per_fold.mean()), ("median", np.median(per_fold)),
                             ("min", per_fold.min()), ("max", per_fold.max())):
            assert table.loc[label, name] == pytest.approx(value, abs=1e-12)
    low = np.array([min(metrics.annual_ce(r.net, gamma) for r in nets["challenger"][f]) for f in folds])
    high = np.array([max(metrics.annual_ce(r.net, gamma) for r in nets["challenger"][f]) for f in folds])
    assert table.loc["min", "challenger_seed_min"] == pytest.approx(low.min())
    assert table.loc["median", "challenger_seed_max"] == pytest.approx(np.median(high))
    assert table.loc["max", "challenger_seed_max"] == pytest.approx(high.max())
    assert table.loc["median", "challenger_updates"] == 5
