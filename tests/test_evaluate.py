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


def test_overlay_and_ensemble_reexecute_targets(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = ["L0", "L1", "L5", "L7"]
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
    overlay = tune.run_step("L5", workers=1)
    assert refits == [0]
    assert overlay["config"]["lr"] == parent["config"]["lr"]
    assert overlay["config"]["alpha"] == overlay["alpha"]
    assert overlay["n_configs_total"] == 4
    ladder.decide("L5")
    refits.clear()
    ensemble = tune.run_step("L7", workers=1)
    assert refits == [0]
    assert ensemble["n_configs_step"] == 0
    assert ensemble["n_configs_total"] == 4
    chosen = ladder.selection(ensemble["champion_before"])
    np.testing.assert_allclose(ensemble["fold_val_ce"], chosen["fold_val_ce"])


def test_ensemble_averages_targets_before_costs(monkeypatch):
    p = ladder.protocol()
    p["training"].update(max_updates=6, patience=3)
    seeds = p["tuning"]["stage2_seeds"]
    root = ladder.step_config("L1")
    spec = ladder.resolve_spec(ladder.step_config("L4"), root["spec"])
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
    ensemble = ladder.resolve_spec(ladder.step_config("L7"), spec)
    combined, curves = tune.materialize(dict(spec=ensemble, config=config), [0], seeds, p)
    assert len({id(policy) for policy in combined[0]}) == 1
    np.testing.assert_allclose(combined[0][0].weights, weights.mean(axis=0))
    fee = p["objective"]["kappa_bp"] / 10000
    averaged_net = np.mean([policy.execute(fee).net for policy in policies[0]], axis=0)
    assert np.any(abs(combined[0][0].execute(fee).net - averaged_net) > 1e-12)
    assert curves[0][0]["fold_best_update"] <= p["training"]["max_updates"]
