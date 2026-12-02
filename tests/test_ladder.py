import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from aif import ladder


def toy_project(tmp_path, monkeypatch):
    """A temporary project root: the real configs and DECISIONS.md, nothing else (ladder bookkeeping only)."""
    shutil.copytree(ladder.ROOT / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(ladder.ROOT / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    return ladder.protocol()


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
                                                        n_configs_step=2, n_configs_total=4, n_candidates=2)), encoding="utf-8")


@pytest.mark.parametrize("challenger,decision", [
    ([9, 9, 7, 8, 8], "reverted"),   # higher median, only two strict wins
    ([2, 3, 9, 8, 8], "reverted"),   # margin and wins pass, t < 1
    ([1.00000000001, 2.00000000001, 7.00000000001, 9, 10], "reverted"),  # five wins, but below the margin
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


def _plus(reference, diffs):
    return [r + d for r, d in zip(reference, diffs, strict=True)]


def test_keep_rule_is_frozen_in_the_protocol():
    rule = ladder.protocol()["ladder"]["keep_rule"]
    assert rule == {"min_fold_wins": 3, "min_mean_diff": 0.001, "min_t_stat": 1.0}


REFERENCE = [0.05, 0.04, 0.06, 0.05, 0.07]


@pytest.mark.parametrize("diffs,wins,decision", [
    ([0.001, 0.001, 0.001, 0.001, 0.0], 4, "reverted"),     # 4 wins, mean 0.0008 < 0.001
    ([0.002, 0.002, 0.002, 0.0, 0.0], 3, "kept"),           # 3 wins, mean 0.0012
    ([0.05, 0.05, 0.0, 0.0, 0.0], 2, "reverted"),           # large mean but only 2 wins
    ([0.0, 0.0, 0.0, 0.0, 0.0], 0, "reverted"),             # a tie keeps the earlier model
    ([0.001, 0.001, 0.001, 0.001, 0.001], 5, "reverted"),   # constant differences: existing t = 0 convention
    ([0.001 - 1e-9] * 5, 5, "reverted"),                    # mean just below the margin
    ([0.0005, 0.0005, 0.0005, 0.01, 0.0], 4, "kept"),       # mean 0.00255
    ([0.0001, 0.0001, 0.0001, 0.0001, -0.0003], 4, "reverted"),
])
def test_keep_rule_needs_three_wins_the_mean_margin_and_t(tmp_path, monkeypatch, diffs, wins, decision):
    challenger = _plus(REFERENCE, diffs)
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, challenger)
    assert row["fold_wins"] == wins
    assert row["mean_fold_diff"] == pytest.approx(np.mean(diffs), abs=1e-12)
    assert row["decision"] == decision


def test_mean_exactly_at_the_margin_is_kept(tmp_path, monkeypatch):
    # Nonconstant differences give a defined t-statistic, with the mean exactly at the margin.
    margin = ladder.protocol()["ladder"]["keep_rule"]["min_mean_diff"]
    row = _decide_l2(tmp_path, monkeypatch, [0.0] * 5, [0., margin, margin, margin, 2 * margin])
    assert row["mean_fold_diff"] == margin and row["fold_wins"] == 4 and row["decision"] == "kept"


@pytest.mark.parametrize("diffs,passes", [
    ([.002, .002, .002, 0., 0.], (True, True, True)),
    ([.01, .01, .01, -.01, -.01], (True, True, False)),
    ([.0002, .0002, .0002, 0., 0.], (False, True, True)),
    ([.01, .01, 0., 0., 0.], (True, False, True)),
], ids=["passes-all", "fails-only-t", "fails-only-margin", "fails-only-wins"])
def test_keep_rule_requires_all_three_conditions(tmp_path, monkeypatch, diffs, passes):
    row = _decide_l2(tmp_path, monkeypatch, [0.] * 5, diffs)
    assert (row["mean_fold_diff"] >= .001, row["fold_wins"] >= 3, row["t_stat"] >= 1.) == passes
    assert row["t_stat"] == pytest.approx(_paired_t(diffs))
    assert row["decision"] == ("kept" if all(passes) else "reverted")


def test_t_exactly_at_threshold_is_kept(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [0.] * 5, [1., 1., 1., 1., -1.5])
    assert row["t_stat"] == 1. and row["decision"] == "kept"


def test_three_tiny_wins_with_one_large_loss_are_reverted(tmp_path, monkeypatch):
    reference, challenger = [5, 6, 7, 8, 9], [0, 5.9, 7.01, 8.01, 9.01]
    row = _decide_l2(tmp_path, monkeypatch, reference, challenger)
    # the old median rule would have kept it: 3 wins and a positive median gain
    assert row["fold_wins"] == 3 and np.median(challenger) > np.median(reference)
    assert row["mean_fold_diff"] < 0 and row["decision"] == "reverted"
    # also at the scale of annual CE: three wins of 2 bp, one loss of 100 bp
    tiny = _plus(REFERENCE, [0.0002, 0.0002, 0.0002, -0.01, 0.0])
    row = _decide_l2(tmp_path / "again", monkeypatch, REFERENCE, tiny)
    assert row["fold_wins"] == 3 and row["decision"] == "reverted"


def test_win_with_zero_median_difference_is_kept_by_the_mean(tmp_path, monkeypatch):
    # the middle fold is identical (best update 0, i.e. 1/N), so the difference of medians is exactly 0
    reference, challenger = [1, 2, 7, 9, 10], [2, 3, 7, 10, 11]
    row = _decide_l2(tmp_path, monkeypatch, reference, challenger)
    assert np.median(challenger) - np.median(reference) == 0
    assert row["fold_wins"] == 4 and row["mean_fold_diff"] == pytest.approx(0.8)
    assert row["decision"] == "kept"


def test_two_wins_with_a_large_mean_are_reverted(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [20, 30, 7, 9, 10])
    assert row["fold_wins"] == 2 and row["mean_fold_diff"] > 9 and row["decision"] == "reverted"


def _paired_t(diffs):
    diffs = np.asarray(diffs, dtype=float)
    return diffs.mean() / (diffs.std(ddof=1) / np.sqrt(len(diffs)))


def test_paired_t_is_written_and_matches_an_independent_computation(tmp_path, monkeypatch):
    reference, challenger = [1, 2, 7, 9, 10], [2, 3, 9, 8, 8]
    row = _decide_l2(tmp_path, monkeypatch, reference, challenger)
    expected = _paired_t(np.subtract(challenger, reference))
    assert row["t_stat"] == pytest.approx(expected, rel=1e-12)
    assert ladder.paired_t(np.subtract(challenger, reference)) == pytest.approx(expected, rel=1e-12)
    rows = ladder.history().set_index("step")
    assert rows.loc["L2", "t_stat"] == pytest.approx(expected, rel=1e-12)
    # L1 is compared with the floor L0, L0 with itself (identical folds: the t-statistic is 0, not NaN)
    assert rows.loc["L1", "t_stat"] == pytest.approx(_paired_t(np.subtract(reference, [10] * 5)))
    assert rows.loc["L0", "t_stat"] == 0
    assert ladder.paired_t([0.0] * 5) == 0.0 and ladder.paired_t([0.3]) == 0.0
    # A large t without the margin is still reverted.
    tiny = _plus(REFERENCE, [0.0001, 0.0002, 0.0001, 0.0002, 0.0001])
    row = _decide_l2(tmp_path / "second", monkeypatch, REFERENCE, tiny)
    assert row["t_stat"] > 4 and row["fold_wins"] == 5 and row["decision"] == "reverted"


def test_selection_sha256_is_stored_and_tampering_is_detected(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    row0 = ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    row1 = ladder.decide("L1")
    _select("L2", "L1", [2, 3, 9, 9, 10])
    row2 = ladder.decide("L2")
    for step, row in (("L0", row0), ("L1", row1), ("L2", row2)):
        path = ladder.directory(step) / "selection.json"
        assert row["selection_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert ladder.selection_sha256(step) == row["selection_sha256"]
        assert ladder.history().set_index("step").loc[step, "selection_sha256"] == row["selection_sha256"]
    assert ladder.selection("L2")["fold_val_ce"] == [2, 3, 9, 9, 10]
    assert ladder.current_champion()[0] == "L2"

    # tamper with the decided champion L2 (different bytes)
    path = ladder.directory("L2") / "selection.json"
    original = path.read_bytes()
    path.write_text(json.dumps({**json.loads(original), "fold_val_ce": [2, 3, 9, 8, 100]}), encoding="utf-8")
    for call in (lambda: ladder.selection("L2"), ladder.current_champion,
                 lambda: ladder.record_not_applicable("L3", "no effect")):
        with pytest.raises(ladder.LadderError, match="differs from the version decided"):
            call()
    # the explicit opt-out still reads the file
    assert ladder.selection("L2", verify=False)["fold_val_ce"][-1] == 100
    # the next decision builds on the tampered champion and refuses as well
    out = ladder.directory("L3")
    out.mkdir(parents=True)
    (out / "selection.json").write_text(json.dumps(dict(spec={}, fold_val_ce=[1] * 5)), encoding="utf-8")
    with pytest.raises(ladder.LadderError, match="differs from the version decided"):
        ladder.decide("L3")
    # restoring the exact bytes heals it
    path.write_bytes(original)
    assert ladder.selection("L2")["fold_val_ce"] == [2, 3, 9, 9, 10]
    assert ladder.current_champion()[0] == "L2"


def test_reverted_step_selection_is_protected_and_dry_runs_and_undecided_steps_are_not(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    ladder.decide("L1")
    _select("L2", "L1", [9, 9, 7, 8, 8])
    assert ladder.decide("L2")["decision"] == "reverted"
    path = ladder.directory("L2") / "selection.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ladder.LadderError):
        ladder.selection("L2")
    # undecided steps and dry runs have no recorded hash
    _select("L3", "L1", [1] * 5)
    assert ladder.selection("L3")["fold_val_ce"] == [1] * 5
    dry = ladder.directory("L2", dry_run=True)
    dry.mkdir(parents=True)
    (dry / "selection.json").write_text('{"spec": {}}', encoding="utf-8")
    assert ladder.selection("L2", dry_run=True) == {"spec": {}}


def test_mean_fold_diff_t_and_hash_are_written_to_the_csv_and_the_decisions_table(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [2, 3, 9, 8, 8])
    assert row["decision"] == "reverted"  # t < 1
    rows = ladder.history().set_index("step")
    assert rows.loc["L2", "mean_fold_diff"] == pytest.approx(0.2)
    # L0 is compared with itself; the root L1 only reports its difference to 1/N (not gated)
    assert rows.loc["L0", "mean_fold_diff"] == 0 and rows.loc["L1", "mean_fold_diff"] == pytest.approx(-4.2)
    for column in ("mean_ce_challenger", "mean_ce_champion", "mean_ce_1n", "median_ce_challenger",
                   "t_stat", "selection_sha256", "n_candidates"):
        assert column in rows.columns
    assert "tie_tolerance" not in rows.columns
    assert rows.loc["L2", "mean_ce_champion"] == pytest.approx(5.8) and rows.loc["L2", "mean_ce_1n"] == 10
    assert rows.loc["L2", "median_ce_challenger"] == 8
    doc = (tmp_path / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert ("| Step | Compared with | Decision | Mean outer annual CE | Fold wins | "
            "Mean paired difference | Paired t |") in doc
    t = f"{_paired_t(np.subtract([2, 3, 9, 8, 8], [1, 2, 7, 9, 10])):.3g}"
    assert f"| 3 | 0.2 | {t} |" in doc


def test_not_applicable_rows_carry_zero_mean_difference_zero_t_and_no_hash(tmp_path, monkeypatch):
    _decide_l2(tmp_path, monkeypatch, [1, 2, 7, 9, 10], [2, 3, 9, 9, 10])
    row = ladder.record_not_applicable("L3", "no effect")
    assert row["t_stat"] == 0.0 and row["selection_sha256"] == "" and row["mean_fold_diff"] == 0.0
    rows = ladder.history().set_index("step")
    assert rows.loc["L3", "mean_fold_diff"] == 0.0 and rows.loc["L3", "t_stat"] == 0.0
    assert rows.loc["L3", "selection_sha256"] == "" and rows.loc["L3", "decision"] == "not applicable"
    assert "| 0 | 0 | 0 |" in (tmp_path / "docs/DECISIONS.md").read_text(encoding="utf-8")
    # an empty hash is not a mismatch: later steps still resolve their champion
    assert ladder.predecessor("L4") == "L2" and ladder.current_champion()[0] == "L2"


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


def test_regime_table_edge_is_the_mean_over_seeds():
    from aif import metrics
    from aif.evaluate import regime_table
    rng = np.random.default_rng(4)
    years = np.repeat([2007, 2008, 2009], 52)
    base = rng.normal(0, .01, len(years))
    seeds = [_net(base + .001), _net(base + .003)]
    table = regime_table(seeds, [_net(base)] * 2, years, 3, [2008]).set_index("scenario")
    expected = np.mean([metrics.annual_ce(s.net, 3) - metrics.annual_ce(base, 3) for s in seeds])
    assert table.loc["all weeks", "edge"] == pytest.approx(expected, rel=1e-12)
    assert table.loc["all weeks", "edge_bp"] == pytest.approx(1e4 * expected, rel=1e-12)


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
    _select("L3", "L1", [1, 1, 1, 1, 1])
    selection = json.loads((ladder.directory("L3") / "selection.json").read_text(encoding="utf-8"))
    (ladder.directory("L3") / "selection.json").write_text(json.dumps({**selection, "n_configs_total": 14}), encoding="utf-8")
    assert ladder.decide("L3")["decision"] == "reverted"
    row = ladder.record_not_applicable("L4", "no effect under a linear softmax model")
    assert row["n_configs_total"] == 14 and row["n_configs_step"] == 0
    assert ladder.history().set_index("step").loc["L4", "n_configs_total"] == 14
    from aif import tune
    assert tune.fit_budget("L4") == (0, 0)


# ---- decided steps need a recorded digest; re-deciding verifies the file (R07) ---------------


def _blank_digest(step):
    path = ladder.ROOT / "results/ladder.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows.step == step, "selection_sha256"] = ""
    rows.to_csv(path, index=False)


@pytest.mark.parametrize("step,reverted", [("L1", False), ("L2", False), ("L2", True)])
def test_selection_refuses_a_decided_row_with_an_empty_digest(tmp_path, monkeypatch, step, reverted):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    assert ladder.decide("L1")["decision"] == "root"
    _select("L2", "L1", [9, 9, 7, 8, 8] if reverted else [2, 3, 9, 9, 10])
    assert ladder.decide("L2")["decision"] == ("reverted" if reverted else "kept")
    assert ladder.selection(step)  # intact: verified and readable
    _blank_digest(step)
    with pytest.raises(ladder.LadderError, match="no selection sha256"):
        ladder.selection(step)
    assert ladder.selection(step, verify=False)["fold_val_ce"]  # the explicit opt-out still reads it
    dry = ladder.directory(step, dry_run=True)
    dry.mkdir(parents=True)
    (dry / "selection.json").write_text('{"spec": {}}', encoding="utf-8")
    assert ladder.selection(step, dry_run=True) == {"spec": {}}  # dry runs are never verified


def test_missing_digest_column_of_a_decided_row_is_refused_too(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    path = tmp_path / "results/ladder.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns="selection_sha256")
    rows.to_csv(path, index=False)
    with pytest.raises(ladder.LadderError, match="no selection sha256"):
        ladder.selection("L0")


def test_redeciding_after_the_selection_was_edited_is_refused(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    first = ladder.decide("L0")  # a first decision still works
    _select("L1", "L0", [1, 2, 7, 9, 10])
    row = ladder.decide("L1")
    csv = (tmp_path / "results/ladder.csv").read_bytes()
    assert ladder.decide("L1") == row  # an unchanged file: idempotent
    assert first["selection_sha256"]
    path = ladder.directory("L1") / "selection.json"
    original = path.read_bytes()
    path.write_text(json.dumps({**json.loads(original), "fold_val_ce": [0.5] * 5}), encoding="utf-8")
    with pytest.raises(ladder.LadderError, match="differs from the version decided"):
        ladder.decide("L1")
    assert (tmp_path / "results/ladder.csv").read_bytes() == csv  # nothing was rewritten
    path.write_bytes(original)
    assert ladder.decide("L1") == row


# ---- numeric ties (C1) ----------------------------------------------------------------------


def test_numeric_tie_is_a_documented_constant():
    assert ladder.NUMERIC_TIE == 1e-9


@pytest.mark.parametrize("noise", [2e-16, 1e-12, 1e-9])
def test_folds_equal_up_to_rounding_are_ties_not_wins(tmp_path, monkeypatch, noise):
    # Two policies that are both 1/N differ by 2e-16: no fold is won, however many folds show the noise.
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, _plus(REFERENCE, [noise] * 5))
    assert row["fold_wins"] == 0 and row["decision"] == "reverted"


def test_three_noise_folds_do_not_make_a_kept_challenger(tmp_path, monkeypatch):
    # Two real wins plus three rounding-noise folds: the old rule counted five wins and kept it.
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, _plus(REFERENCE, [0.05, 0.05, 2e-16, 2e-16, 2e-16]))
    assert row["fold_wins"] == 2 and row["decision"] == "reverted"


def test_noise_folds_do_not_count_but_real_folds_still_do(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, _plus(REFERENCE, [0.02, 0.02, 0.02, 2e-16, 2e-16]))
    assert row["fold_wins"] == 3 and row["decision"] == "kept"


@pytest.mark.parametrize("diff", [2e-9, 1e-8])
def test_a_difference_above_the_tie_is_a_win(tmp_path, monkeypatch, diff):
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, _plus(REFERENCE, [diff] * 5))
    assert row["fold_wins"] == 5 and row["decision"] == "reverted"  # five wins, but far below the mean margin


def test_the_champion_losing_by_noise_is_no_win_for_the_challenger_either(tmp_path, monkeypatch):
    row = _decide_l2(tmp_path, monkeypatch, REFERENCE, _plus(REFERENCE, [-2e-16] * 5))
    assert row["fold_wins"] == 0 and row["decision"] == "reverted"
