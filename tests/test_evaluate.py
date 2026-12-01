import json

import numpy as np
import pandas as pd
import pytest

from aif import evaluate, ladder, metrics, tune
from aif.data import Dataset
from test_tune import toy_project


@pytest.mark.parametrize("step", ["L0", "L1"])
def test_dry_run_tables(tmp_path, monkeypatch, step):
    p, _ = toy_project(tmp_path, monkeypatch)
    selected = tune.run_step(step, workers=1, dry_run=True)
    out = ladder.directory(step, True)
    assert set((tmp_path / "results").iterdir()) == {out.parent}
    assert set(out.parent.iterdir()) == {out}
    assert all((out / filename).stat().st_size for filename in evaluate.OUTPUTS)
    name = "1/N" if step == "L0" else "challenger"
    fold = pd.read_csv(out / "fold_table.csv", index_col="fold")
    costs = pd.read_csv(out / "cost_table.csv", index_col="kappa_bp")
    freq = pd.read_csv(out / "frequency_table.csv", index_col="k")
    frozen, _ = tune.materialize(selected, [0], [0], p)
    bt = frozen[0][0].execute(p["objective"]["kappa_bp"] / 10000)
    ce = metrics.annual_ce(bt.net, p["objective"]["gamma"])
    assert selected["score"] == pytest.approx(ce)
    for col in fold:
        assert fold.loc["0", col] == pytest.approx(fold.loc["median", col])
        assert costs.loc[5, col] == pytest.approx(fold.loc["median", col])
        assert costs.loc[5, col] == pytest.approx(costs.loc[5, col + "_concatenated"])
        assert freq.loc[1, col] == pytest.approx(costs.loc[5, col])
    assert fold.loc["median", name] == pytest.approx(ce)
    periods = pd.read_csv(out / "subperiods.csv")
    sample = periods[(periods.policy == name) & (periods.subperiod == "sample")].iloc[0]
    mask = frozen[0][0].data.weeks.execution <= "1997-06-30"
    assert sample.weeks == mask.sum()
    assert sample.annual_ce == pytest.approx(metrics.annual_ce(bt.net[mask], p["objective"]["gamma"]))
    if step == "L0":
        assert list(fold) == ["1/N"]
    else:
        assert pd.read_csv(out / "trials.csv").shape[0] == 2


def test_linear_ensemble_is_not_applicable_and_overlay_follows_the_champion(tmp_path, monkeypatch):
    # L9 (seed ensemble) cannot change a linear champion: it is refused, recorded and not run.
    p, _ = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = ["L0", "L1", "L9", "L10"]
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in ("L0", "L1"):
        tune.run_step(step, workers=1)
        ladder.decide(step)
    parent = ladder.selection("L1")
    original = tune._refit
    refits = []
    def counted(*args):
        refits.append(args[2])
        return original(*args)
    monkeypatch.setattr(tune, "_refit", counted)
    with pytest.raises(ladder.NoOpStep, match="not applicable.*linear") as refused:
        tune.run_step("L9", workers=1)
    assert refits == [] and not (ladder.directory("L9") / "selection.json").exists()
    row = ladder.record_not_applicable("L9", refused.value.reason)
    assert row["decision"] == "not applicable" and row["champion_before"] == "L1"
    assert ladder.current_champion()[0] == "L1"
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "not applicable" in doc and "Not run." in doc
    overlay = tune.run_step("L10", workers=1)
    assert refits == [0]
    assert overlay["config"]["lr"] == parent["config"]["lr"]
    assert overlay["config"]["alpha"] == overlay["alpha"]
    assert overlay["n_configs_total"] == 4
    assert overlay["champion_before"] == "L1"
    assert ladder.decide("L10")["champion_before"] == "L1"
    with pytest.raises(ladder.LadderError, match="later decisions"):
        ladder.record_not_applicable("L9", "again")


def test_overlay_averages_the_ensemble_before_alpha(monkeypatch):
    # An MLP ensemble champion: alpha acts on the seed-averaged target weights, not on single seeds.
    p = ladder.protocol()
    p["training"].update(max_updates=6, patience=3)
    seeds = p["tuning"]["stage2_seeds"]
    root = ladder.step_config("L1")
    mlp = ladder.resolve_spec(ladder.step_config("L6"), root["spec"])
    spec = ladder.resolve_spec(ladder.step_config("L9"), mlp)
    config = {**tune.sample_configs(root, p, 1)[0], "width": 4, "depth": 1, "dropout": 0., "activation": "tanh"}
    rng = np.random.default_rng(5)
    x = rng.normal(size=(32, 4, 1))
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=len(x), freq="7D")}),
                   x, 1 + x[:, :, 0] * .015, np.ones(x.shape[:2], dtype=bool), ("momentum",))
    monkeypatch.setattr(tune, "_fold_data", lambda *args: (data.slice(slice(0, 20)), data.slice(slice(20, None))))
    assert tune._overlay_groups(spec, seeds) == [seeds]
    scored = tune._overlay_fit(dict(spec=spec, config=config), tuple(seeds), 0, p,
                               [dict(config_id="a", alpha=.5)])
    policies, _ = tune.materialize(dict(spec=spec, config=config), [0], seeds, p)
    fee = p["objective"]["kappa_bp"] / 10000
    expected = tune.replace(policies[0][0], alpha=.5).execute(fee)
    assert scored[0][1]["val_ce"] == pytest.approx(metrics.annual_ce(expected.net, p["objective"]["gamma"]))


def test_ensemble_averages_targets_before_costs(monkeypatch):
    p = ladder.protocol()
    p["training"].update(max_updates=6, patience=3)
    seeds = p["tuning"]["stage2_seeds"]
    root = ladder.step_config("L1")
    spec = ladder.resolve_spec(ladder.step_config("L6"), root["spec"])
    config = {**tune.sample_configs(root, p, 1)[0], "width": 4, "depth": 1,
              "dropout": .2, "activation": "tanh"}
    rng = np.random.default_rng(23)
    x = rng.normal(size=(32, 4, 1))
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=len(x), freq="7D")}),
                   x, 1 + x[:, :, 0] * .015, np.ones(x.shape[:2], dtype=bool), ("momentum",))
    monkeypatch.setattr(tune, "_fold_data", lambda *args: (data.slice(slice(0, 20)), data.slice(slice(20, None))))
    policies, _ = tune.materialize(dict(spec=spec, config=config), [0], seeds, p)
    weights = np.array([policy.weights for policy in policies[0]])
    assert np.ptp(weights, axis=0).max() > 0
    ensemble = ladder.resolve_spec(ladder.step_config("L9"), spec)
    combined, curves = tune.materialize(dict(spec=ensemble, config=config), [0], seeds, p)
    assert len({id(policy) for policy in combined[0]}) == 1
    np.testing.assert_allclose(combined[0][0].weights, weights.mean(axis=0))
    fee = p["objective"]["kappa_bp"] / 10000
    averaged_net = np.mean([policy.execute(fee).net for policy in policies[0]], axis=0)
    assert np.any(abs(combined[0][0].execute(fee).net - averaged_net) > 1e-12)
    assert curves[0][0]["fold_best_update"] <= p["training"]["max_updates"]


def test_multifold_evaluate_with_frequency_and_overlay(tmp_path, monkeypatch):
    """2 folds x 2 seeds, k=2 and alpha=0.5: every table matches an independent recomputation."""
    p, daily = toy_project(tmp_path, monkeypatch)
    p["folds"]["validation_blocks"] = [[1997, 1997], [1998, 1998]]
    p["data"]["development_end"] = "1998-12-31"
    p["tuning"].update(stage1_seeds=[0, 1], stage2_seeds=[0, 1])
    p["ladder"]["order"] = ["L0", "L1", "L10"]
    dev = daily.loc[:"1998-12-31"]
    monkeypatch.setattr(tune, "_daily", lambda root, start: (dev, tune.build_calendar(dev.index)))
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in ("L0", "L1"):
        tune.run_step(step, workers=1)
        ladder.decide(step)
    parent = ladder.selection("L1")
    spec = {**parent["spec"], "strategy.rebalance_weeks": "tuned", "strategy.alpha": "tuned"}
    config = {**parent["config"], "rebalance_weeks": 2, "alpha": .5}
    out = ladder.directory("L10")
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(dict(
        step="L10", spec=spec, config=config, champion_before="L1", fold_val_ce=[0., 0.], score=0.,
        n_configs_step=1, n_configs_total=3)), encoding="utf-8")
    evaluate.evaluate_step("L10", workers=1)
    selected = ladder.selection("L10")
    seeds = p["tuning"]["stage2_seeds"]
    frozen, _ = tune.materialize(selected, [0, 1], seeds, p)
    fee, gamma = p["objective"]["kappa_bp"] / 10000, p["objective"]["gamma"]
    fold = pd.read_csv(out / "fold_table.csv", index_col="fold")
    costs = pd.read_csv(out / "cost_table.csv", index_col="kappa_bp")
    freq = pd.read_csv(out / "frequency_table.csv", index_col="k")
    for f in (0, 1):
        runs = [policy.execute(fee) for policy in frozen[f]]
        assert all(policy.k == 2 and policy.alpha == .5 for policy in frozen[f])
        assert fold.loc[str(f), "challenger"] == pytest.approx(
            np.median([metrics.annual_ce(r.net, gamma) for r in runs]))
    assert list(fold.index) == ["0", "1", "median", "min", "max"]
    assert fold.loc["median", "challenger"] == pytest.approx(fold.loc[["0", "1"], "challenger"].median())
    assert costs.loc[5, "challenger"] == pytest.approx(fold.loc["median", "challenger"])
    assert freq.loc[2, "challenger"] == pytest.approx(costs.loc[5, "challenger"])
    assert freq.loc[1, "challenger"] != pytest.approx(freq.loc[2, "challenger"])
    assert (freq["retrained_challenger_k"] == 2).all()
    concentration = pd.read_csv(out / "turnover_concentration.csv")
    row = concentration[(concentration.policy == "challenger") & (concentration.fold == "0")].iloc[0]
    runs = [policy.execute(fee) for policy in frozen[0]]
    assert row.avg_max_weight == pytest.approx(np.median([metrics.avg_max_weight(r.target_weights) for r in runs]))
    assert abs(row.avg_max_weight - np.median([metrics.avg_max_weight(r.weights) for r in runs])) > 1e-9
    assert pd.read_csv(out / "trials_count.csv").shape == (1, 3)
    regime = pd.read_csv(out / "regime_check.csv").set_index("scenario")
    assert list(regime.index) == ["all weeks", "without 2008", "without 2020"]
    assert regime.loc["all weeks", "weeks"] == len(frozen[0][0].data.weeks) + len(frozen[1][0].data.weeks)
    assert regime.loc["without 2008", "edge"] == pytest.approx(regime.loc["all weeks", "edge"])  # toy data has no 2008
    assert not regime.regime_dependent.any()


def test_overlay_on_an_ensemble_records_the_median_early_stop_step(monkeypatch):
    p = ladder.protocol()
    seeds = tuple(p["tuning"]["stage2_seeds"])
    mlp = ladder.resolve_spec(ladder.step_config("L6"), ladder.step_config("L1")["spec"])
    spec = ladder.resolve_spec(ladder.step_config("L9"), mlp)
    best = {s: u for s, u in zip(seeds, [10, 50, 20, 40, 30])}
    data = Dataset(pd.DataFrame({"execution": pd.date_range("2000-01-01", periods=6, freq="7D")}),
                   np.zeros((6, 3, 1)), np.full((6, 3), 1.01), np.ones((6, 3), dtype=bool), ("momentum",))
    def fake_refit(spec_, config, seed, fold, p_):
        policy = tune.Policy(data, np.full((6, 3), 1 / 3))
        stats = dict(val_ce=0., train_ce=0., val_turnover=0., best_update=best[seed], stopped_update=99,
                     flagged_dead=False)
        return policy, stats, None, policy
    monkeypatch.setattr(tune, "_refit", fake_refit)
    scored = tune._overlay_fit(dict(spec=spec, config={}), seeds, 0, p, [dict(config_id="a", alpha=.5)])
    assert scored[0][1]["best_update"] == float(np.median(list(best.values()))) == 30.0
