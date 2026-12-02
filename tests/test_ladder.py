import json

import numpy as np
import pandas as pd
import pytest

from aif import ladder
from test_tune import toy_project


def test_single_change_for_frozen_ladder():
    spec = ladder.resolve_spec(ladder.step_config("L1"), {})
    for step in ladder.protocol()["ladder"]["order"][2:]:
        candidate = ladder.resolve_spec(ladder.step_config(step), spec)
        ladder.one_change_check(spec, candidate)
        spec = candidate
    for patch in ({}, {"one": True, "two": True}):
        with pytest.raises(ladder.LadderError):
            ladder.one_change_check(spec, {**spec, **patch})


def _select(step, prior, values):
    spec = ladder.resolve_spec(ladder.step_config(step), ladder.selection(prior)["spec"] if prior else {})
    out = ladder.directory(step)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(dict(spec=spec, fold_val_ce=values, champion_before=prior,
                                                        n_configs_step=2, n_configs_total=4)), encoding="utf-8")


@pytest.mark.parametrize("challenger,decision", [
    ([9, 9, 7, 8, 8], "reverted"),   # higher median, only two strict wins
    ([2, 3, 9, 8, 8], "kept"),
    ([1.00000000001, 2.00000000001, 7.00000000001, 9, 10], "reverted"),
])
def test_paired_decisions(tmp_path, monkeypatch, challenger, decision):
    toy_project(tmp_path, monkeypatch)
    with pytest.raises(ladder.LadderError, match="before L2"):
        ladder.decide("L2")
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    assert ladder.decide("L1")["decision"] == "root"
    _select("L2", "L1", challenger)
    row = ladder.decide("L2")
    assert row["decision"] == decision
    champion, spec = ladder.current_champion()
    assert champion == ("L2" if decision == "kept" else "L1")
    ladder.one_change_check(spec, ladder.resolve_spec(ladder.step_config("L3"), spec))
    doc = tmp_path / "docs/DECISIONS.md"
    first = doc.read_bytes()
    csv_before = (tmp_path / "results/ladder.csv").read_bytes()
    with pytest.raises(ladder.LadderError, match="L1.*L2"):
        ladder.decide("L1")
    assert (tmp_path / "results/ladder.csv").read_bytes() == csv_before
    assert doc.read_bytes() == first
    assert ladder.decide("L2") == row
    assert doc.read_bytes() == first
    assert len(ladder.history()) == 3
    assert (tmp_path / "results/ladder.png").stat().st_size > 0
    assert ("L2 did not help after costs" in first.decode()) == (decision == "reverted")


def _decide_l2(tmp_path, monkeypatch, reference, challenger):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", reference)
    ladder.decide("L1")
    _select("L2", "L1", challenger)
    return ladder.decide("L2")


def test_win_with_zero_median_difference_is_kept_by_the_mean(tmp_path, monkeypatch):
    # the middle fold is identical (best update 0, i.e. 1/N), so the difference of medians is exactly 0
    reference, challenger = [1, 2, 7, 9, 10], [2, 3, 7, 10, 11]
    row = _decide_l2(tmp_path, monkeypatch, reference, challenger)
    assert np.median(challenger) - np.median(reference) == 0
    assert row["fold_wins"] == 4 and row["mean_fold_diff"] == pytest.approx(0.8)
    assert row["decision"] == "kept"


def test_tiny_wins_with_one_large_loss_are_reverted(tmp_path, monkeypatch):
    reference, challenger = [5, 6, 7, 8, 9], [0, 5.9, 7.01, 8.01, 9.01]
    row = _decide_l2(tmp_path, monkeypatch, reference, challenger)
    # the old median rule would have kept it: 3 wins and a positive median gain
    assert row["fold_wins"] == 3 and np.median(challenger) > np.median(reference)
    assert row["mean_fold_diff"] < 0 and row["decision"] == "reverted"


def test_two_wins_with_a_large_mean_are_reverted(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [20, 30, 7, 9, 10])
    assert row["fold_wins"] == 2 and row["mean_fold_diff"] > 9 and row["decision"] == "reverted"


def test_mean_difference_within_tolerance_is_a_tie(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10],
                     [1 + 1e-11, 2 + 1e-11, 7 + 1e-11, 9 + 1e-11, 10 + 1e-11])
    assert row["fold_wins"] == 5 and 0 < row["mean_fold_diff"] < ladder.protocol()["ladder"]["keep_rule"]["tie_tolerance"]
    assert row["decision"] == "reverted"


def test_mean_fold_diff_is_written_to_the_csv_and_the_decisions_table(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [2, 3, 9, 8, 8])
    assert row["decision"] == "kept"
    rows = ladder.history().set_index("step")
    assert rows.loc["L2", "mean_fold_diff"] == pytest.approx(0.2)
    # L0 is compared with itself; the root L1 only reports its difference to 1/N (not gated)
    assert rows.loc["L0", "mean_fold_diff"] == 0 and rows.loc["L1", "mean_fold_diff"] == pytest.approx(-4.2)
    doc = (tmp_path / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "| Fold wins | Mean paired difference |" in doc
    assert "| 3 | 0.2 |" in doc


def test_not_applicable_rows_carry_a_zero_mean_difference(tmp_path, monkeypatch):
    _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [2, 3, 9, 8, 8])
    ladder.record_not_applicable("L3", "no effect")
    assert ladder.history().set_index("step").loc["L3", "mean_fold_diff"] == 0.0
    assert "| 0 | 0 |" in (tmp_path / "docs/DECISIONS.md").read_text(encoding="utf-8")


def test_real_ladder_chain_is_one_change_each_and_overlay_is_last():
    order = ladder.protocol()["ladder"]["order"]
    assert order == [f"L{i}" for i in range(11)]
    kinds = [ladder.step_config(s)["kind"] for s in order]
    assert kinds[0] == "benchmark" and kinds[-1] == "overlay" and kinds.count("overlay") == 1
    assert all(k in ("learn", "ensemble") for k in kinds[1:-1])
    # the MLP comes before the market-state features, which are a no-op under a linear softmax model
    assert ladder.step_config("L6")["patch"] == {"model.kind": "mlp"}
    assert ladder.step_config("L7")["patch"] == {"features.market_state": "vol_trend"}
    spec = ladder.resolve_spec(ladder.step_config("L1"), {})
    for step in order[2:]:
        challenger = ladder.resolve_spec(ladder.step_config(step), spec)
        ladder.one_change_check(spec, challenger)
        spec = challenger
    assert spec["data.start_year"] == "tuned" and spec["features.cross_sectional_norm"] == "tuned"
    assert spec["features.market_state"] == "vol_trend" and spec["strategy.ensemble"] == 5
    assert spec["strategy.alpha"] == "tuned" and spec["strategy.rebalance_weeks"] == "tuned"


def _net(values):
    from types import SimpleNamespace
    return SimpleNamespace(net=np.asarray(values, dtype=float))


def test_regime_table_flags_a_sign_change_without_a_year():
    from aif.evaluate import regime_table
    rng = np.random.default_rng(3)
    years = np.repeat([2007, 2008, 2009], 52)
    base = rng.normal(0, .01, len(years))
    # +0.4% a week in 2008 only, -0.05% a week elsewhere: positive overall, negative without 2008
    edge = np.where(years == 2008, .004, -.0005)
    table = regime_table([_net(base + edge)], [_net(base)], years, 3, [2008, 2020]).set_index("scenario")
    assert table.loc["all weeks", "edge"] > 0 and table.loc["without 2008", "edge"] < 0
    assert table.loc["without 2008", "flips_sign"] and not table.loc["without 2020", "flips_sign"]
    assert table.loc["without 2020", "weeks"] == len(years) and table.loc["without 2008", "weeks"] == 104
    assert table.regime_dependent.all()
    steady = regime_table([_net(base + .0005)], [_net(base)], years, 3, [2008, 2020])
    assert not steady.flips_sign.any() and not steady.regime_dependent.any()


def test_decision_carries_the_regime_flag_and_totals_stay_cumulative(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    ladder.decide("L1")
    _select("L2", "L1", [2, 3, 9, 8, 8])
    out = ladder.directory("L2")
    pd.DataFrame([dict(scenario="all weeks", weeks=5, edge=1., edge_bp=1e4, flips_sign=False, regime_dependent=True)]
                 ).to_csv(out / "regime_check.csv", index=False)
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    (out / "selection.json").write_text(json.dumps({**selection, "n_configs_total": 9}), encoding="utf-8")
    assert ladder.decide("L2")["regime_dependent"] is True
    assert "Regime-dependent" in (tmp_path / "docs/DECISIONS.md").read_text(encoding="utf-8")
    # a reverted step still counts: a later "not applicable" row keeps the cumulative number of configurations
    _select("L3", "L2", [1, 1, 1, 1, 1])
    selection = json.loads((ladder.directory("L3") / "selection.json").read_text(encoding="utf-8"))
    (ladder.directory("L3") / "selection.json").write_text(json.dumps({**selection, "n_configs_total": 14}), encoding="utf-8")
    assert ladder.decide("L3")["decision"] == "reverted"
    row = ladder.record_not_applicable("L4", "no effect under a linear softmax model")
    assert row["n_configs_total"] == 14 and row["n_configs_step"] == 0
    assert ladder.history().set_index("step").loc["L4", "n_configs_total"] == 14
    from aif import tune
    assert tune.fit_budget("L4") == (0, 0)
