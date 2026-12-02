import csv
import json
import shutil
import subprocess
from concurrent.futures import Future
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from aif import ladder, manifest, tune
from aif.data import build_calendar

REAL_ROOT = ladder.ROOT  # before any test replaces it


@pytest.mark.parametrize("outcome", ["root", "kept", "reverted"])
def test_estimate_decided_has_no_work(tmp_path, monkeypatch, outcome):
    from test_ladder import _select
    toy_project(tmp_path, monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    ladder.decide("L1")
    step = "L1"
    if outcome != "root":
        _select("L2", "L1", [2, 3, 9, 9, 10] if outcome == "kept" else [9, 9, 7, 8, 8])
        assert ladder.decide("L2")["decision"] == outcome
        step = "L2"
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: pytest.fail("unexpected fit"))
    assert tune.estimate(step, 1) == dict(fits_remaining=0, selection_fits_remaining=0,
                                         evaluation_refits=0, seconds_per_fit=0,
                                         estimated_wall_seconds=0, stand_in=False)


def amend(root, note="toy protocol"):
    """Append a dated amendment naming the current protocol hash, as the guard requires for every run."""
    digest = tune.protocol_hash(root / "configs/protocol.yaml")
    doc = root / "docs/DECISIONS.md"
    text = doc.read_text(encoding="utf-8")
    head, marker, rest = text.partition("## Protocol amendments\n")
    assert marker
    doc.write_text(f"{head}{marker}\n- 2026-12-02 {note} {digest[:12]}\n{rest}", encoding="utf-8")
    return digest


def toy_project(tmp_path, monkeypatch):
    """Real builders and optimizer, with a short synthetic calendar and budget (two outer folds)."""
    root = ladder.ROOT
    shutil.copytree(root / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(root / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    p = ladder.protocol()
    p["folds"]["validation_blocks"] = [[1999, 1999], [2000, 2000]]
    p["folds"]["inner_block_weeks"] = 26
    p["data"].update(development_end="2000-12-31", test_start="2001-01-01", test_end="2001-12-31")
    p["tuning"].update(n_configs=2, shortlist=1, stage1_seeds=[0, 1], stage2_seeds=[0, 1, 2])
    p["training"].update(max_updates=20, patience=4)
    p["evaluation"]["subperiods"]["sample"] = ["1999-01-01", "1999-06-30"]
    p["evaluation"]["bootstrap"]["n_resamples"] = 20
    (tmp_path / "configs/protocol.yaml").write_text(yaml.safe_dump(p, sort_keys=False), encoding="utf-8")
    amend(tmp_path)  # the guard always needs a dated entry naming the hash
    dates = pd.bdate_range("1994-11-01", p["data"]["test_end"])
    rng = np.random.default_rng(71)
    daily = pd.DataFrame(rng.normal(0.0002, 0.009, (len(dates), 4)), index=dates)
    dev = daily.loc[:p["data"]["development_end"]]
    _set_daily(monkeypatch, dev)
    return p, daily


def _set_daily(monkeypatch, dev):
    """Serve ``dev`` as the development data; the dataset cache must not hold an older version."""
    monkeypatch.setattr(tune, "_daily", lambda root, start: (dev, build_calendar(dev.index)))
    tune._dataset.cache_clear()


def _mlp_root(tmp_path, monkeypatch):
    """The toy project with an MLP as the root of the model line (one-point search space for the shape)."""
    p, daily = toy_project(tmp_path, monkeypatch)
    cfg = ladder.step_config("L1")
    cfg["spec"]["model.kind"] = "mlp"
    for key, value in dict(width=4, depth=1, activation="tanh", dropout=.1).items():
        cfg["search"][key] = {"dist": "choice", "values": [value]}
    (tmp_path / "configs/L1.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    amend(tmp_path, "mlp root")
    return p, daily


def _trials(root):
    return pd.read_csv(root / "results/trials.csv", dtype={"block": str, "config_id": str})


def _tie(config):
    """Independent copy of the documented tie-break: capacity, weight decay, alpha, id."""
    return (int(config.get("width", 0)) * int(config.get("depth", 0)), -float(config.get("weight_decay", 0.)),
            abs(1. - float(config.get("alpha", 1.))), config["config_id"])


def _allowed(target, n):
    return [str(b) for b in range(n)] + ["T"] if target == "T" else [str(b) for b in range(target + 1)]


def expected_selection(rows, p, seeds1, seeds2):
    """Independent recomputation of every target's shortlist, choice, U and score from trials.csv.

    Score = mean over the allowed blocks of the per-block mean over seeds; ties at 12 decimals go to
    lower capacity, higher weight decay, alpha closer to 1, then the id.
    """
    inner = rows[rows.part == "inner"]
    configs = {r.config_id: json.loads(r.config_json) for r in inner.itertuples()}
    n = len(p["folds"]["validation_blocks"])

    def score(cid, blocks, seeds):
        sub = inner[inner.config_id == cid]
        return float(np.mean([np.mean([sub[(sub.block == b) & (sub.seed == s)].ce.item() for s in seeds])
                              for b in blocks]))

    ids = sorted(inner[inner.stage == 1].config_id.unique())
    out = {}
    for t in [*range(n), "T"]:
        blocks = _allowed(t, n)

        def order(cs, seeds):
            return sorted(cs, key=lambda c: (-round(score(c, blocks, seeds), 12), _tie(configs[c])))
        short = order(ids, seeds1)[:p["tuning"]["shortlist"]]
        best = order(short, seeds2)[0]
        own = inner[(inner.config_id == best) & (inner.block == str(t)) & inner.seed.isin(seeds2)]
        assert len(own) == len(seeds2)
        out[t] = dict(short=short, best=best, blocks=blocks, score=score(best, blocks, seeds2),
                      updates=int(round(float(np.median(own.best_update)))))
    return out


# ---- Search space ---------------------------------------------------------------------------


def test_common_random_numbers_and_search_spaces():
    p = ladder.protocol()
    order = p["ladder"]["order"]
    learn = [s for s in order if ladder.step_config(s)["kind"] == "learn"]
    base = [(d["lr"], d["weight_decay"]) for d in tune.sample_configs(ladder.step_config("L1"), p)]
    assert len(base) == len(set(base)) == p["tuning"]["n_configs"]
    for step in order:
        cfg = ladder.step_config(step)
        draws = tune.sample_configs(cfg, p)
        assert draws == tune.sample_configs(cfg, p)
        if cfg["kind"] == "overlay":
            continue
        assert len(draws) == p["tuning"]["n_configs"]
        assert tune.sample_configs(cfg, p, 3) == draws[:3]
        for i, draw in enumerate(draws):
            assert draw["config_id"] == f"{step}-{i:02d}"
            for key, space in cfg.get("search", {}).items():
                assert draw[key] in space["values"] if space["dist"] == "choice" else \
                    space["low"] <= draw[key] <= space["high"]
        if cfg["kind"] == "learn":
            # lr and weight decay: identical draws in every learning step, inside the search space
            assert [(d["lr"], d["weight_decay"]) for d in draws] == base
            assert all(1e-3 <= d["lr"] <= 1e-1 and 1e-4 <= d["weight_decay"] <= 3 for d in draws)
        else:
            assert not any("lr" in d for d in draws)
    assert set(learn) == {"L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"}
    # the step's own keys come from a stream seeded by the step: same value set, different draws
    first = [d["momentum_lookback_weeks"] for d in tune.sample_configs(ladder.step_config("L1"), p)]
    other = [d["vol_window_weeks"] for d in tune.sample_configs(ladder.step_config("L5"), p)]
    assert set(first) == set(other) == {4, 12, 26, 52} and first != other
    # the overlay alpha is a deterministic 21-value grid
    grid = tune.sample_configs(ladder.step_config("L10"), p)
    assert [d["config_id"] for d in grid] == [f"L10-{i:02d}" for i in range(21)]
    np.testing.assert_allclose([d["alpha"] for d in grid], [i * .05 for i in range(21)], atol=1e-12)
    assert grid[0]["alpha"] == 0 and grid[-1]["alpha"] == 1
    assert [d["alpha"] for d in tune.sample_configs(ladder.step_config("L10"), p, 3)] == [d["alpha"] for d in grid[:3]]
    # L6: only the 24 cells of width x depth x activation x dropout
    cells = {(d["width"], d["depth"], d["activation"], d["dropout"]) for d in tune.sample_configs(ladder.step_config("L6"), p)}
    allowed = {(w, d, a, r) for w in (4, 16, 32) for d in (1, 2) for a in ("leaky_relu", "tanh") for r in (0.0, 0.2)}
    assert len(allowed) == 24 and cells <= allowed and len(cells) > 10
    # L2: the three start years
    years = {d["train_start_year"] for d in tune.sample_configs(ladder.step_config("L2"), p)}
    assert years == {1996, 1985, 1975}


def test_shrinkage_table():
    table = tune.shrinkage_table(ladder.protocol())
    assert len(table) == 27
    assert 0 < table.shrinkage.min() < .0001 and table.shrinkage.max() > .5
    np.testing.assert_allclose(table.shrinkage, 1 - (1 - table.lr * table.weight_decay)**table.updates)


@pytest.mark.parametrize("search_seed", [20261201, 7, 99])
def test_l6_stratifies_all_cells_without_changing_common_draws(search_seed):
    p = ladder.protocol()
    p["tuning"]["search_seed"] = search_seed
    cfg = ladder.step_config("L6")
    draws = tune.sample_configs(cfg, p)
    counts = Counter((d["width"], d["depth"], d["activation"], d["dropout"]) for d in draws)
    allowed = {(w, d, a, r) for w in (4, 16, 32) for d in (1, 2)
               for a in ("leaky_relu", "tanh") for r in (0., .2)}
    assert set(counts) == allowed and min(counts.values()) >= 2
    assert Counter(counts.values()) == {2: 22, 3: 2} and len(draws) == 50
    assert tune.sample_configs(cfg, p) == draws
    assert tune.sample_configs(cfg, p, 2) == draws[:2]
    # Reproduce the original common stream independently, including draw order.
    rng = np.random.default_rng(search_seed)
    expected = [(float(np.exp(rng.uniform(np.log(1e-3), np.log(1e-1)))),
                 float(np.exp(rng.uniform(np.log(1e-4), np.log(3.))))) for _ in range(50)]
    assert [(d["lr"], d["weight_decay"]) for d in draws] == expected
    for step in p["ladder"]["order"]:
        if ladder.step_config(step)["kind"] == "learn":
            other = tune.sample_configs(ladder.step_config(step), p)
            assert [(d["lr"], d["weight_decay"]) for d in other] == expected


@pytest.mark.parametrize("dry_run", [False, True])
def test_configuration_counts_use_base_draws_and_keep_tagged_candidates(tmp_path, monkeypatch, dry_run):
    p, _ = toy_project(tmp_path, monkeypatch)
    tune.run_step("L0", workers=1)
    ladder.decide("L0")
    parent = tune.run_step("L1", workers=1)
    # Distinct inherited keys force three tags per base draw in the next step.
    for target, lookback in zip(("0", "1", "T"), (4, 12, 26)):
        parent["configs"][target]["momentum_lookback_weeks"] = lookback
    (ladder.directory("L1") / "selection.json").write_text(json.dumps(parent), encoding="utf-8")
    ladder.decide("L1")
    second = tune.run_step("L2", workers=1)
    assert second["n_configs_step"] == 2 and second["n_configs_total"] == 4
    assert second["n_candidates"] == 6
    row = ladder.decide("L2")
    assert row["n_candidates"] == 6 and row["n_configs_step"] == 2 and row["n_configs_total"] == 4
    third = tune.run_step("L3", workers=1, dry_run=dry_run)
    path = ladder.directory("L3", dry_run) / "trials.csv" if dry_run else tmp_path / "results/trials.csv"
    rows = pd.read_csv(path)
    tagged = rows[(rows.step == "L3") & (rows.part == "inner")].config_id.nunique()
    assert third["n_configs_step"] == 2 and third["n_configs_total"] == 6
    assert third["n_candidates"] == tagged and tagged > 2


@pytest.mark.parametrize("space", [{"dist": "unknown", "values": [4, 16, 32]},
                                  {"dist": "choice", "values": []}])
def test_l6_stratification_preserves_distribution_validation(space):
    cfg = ladder.step_config("L6")
    cfg["search"]["width"] = space
    with pytest.raises(ValueError, match="non-empty choice distributions"):
        tune.sample_configs(cfg, ladder.protocol())


def test_targets_and_allowed_blocks():
    p = ladder.protocol()
    assert tune.targets(p) == [0, 1, 2, 3, 4, "T"]
    assert [tune.allowed_blocks(t, p) for t in (0, 2, 4)] == [[0], [0, 1, 2], [0, 1, 2, 3, 4]]
    assert tune.allowed_blocks("T", p) == [0, 1, 2, 3, 4, "T"]


def test_candidates_inherit_the_parents_keys_per_target():
    p = ladder.protocol()
    cfg = ladder.step_config("L3")
    draws = tune.sample_configs(cfg, p, 3)
    parent = dict(configs={"0": dict(config_id="L1-01", lr=1., weight_decay=1., momentum_lookback_weeks=4),
                           "1": dict(config_id="L1-01", lr=1., weight_decay=1., momentum_lookback_weeks=4),
                           "2": dict(config_id="L1-02", lr=2., weight_decay=2., momentum_lookback_weeks=12),
                           "3": dict(config_id="L1-02", lr=2., weight_decay=2., momentum_lookback_weeks=12),
                           "4": dict(config_id="L1-02", lr=2., weight_decay=2., momentum_lookback_weeks=12),
                           "T": dict(config_id="L1-02", lr=2., weight_decay=2., momentum_lookback_weeks=12)})
    out = tune.candidates_by_target(cfg, parent, p, 3)
    assert list(out) == tune.targets(p)
    for t in out:
        for draw, candidate in zip(draws, out[t]):
            # lr and weight decay are re-drawn (common random numbers); the other keys are inherited
            assert candidate["lr"] == draw["lr"] and candidate["weight_decay"] == draw["weight_decay"]
            assert candidate["momentum_lookback_weeks"] == parent["configs"][str(t)]["momentum_lookback_weeks"]
            assert candidate["config_id"].startswith(draw["config_id"] + "~")
    assert out[0][0]["config_id"] == out[1][0]["config_id"] != out[2][0]["config_id"] == out["T"][0]["config_id"]
    root = tune.candidates_by_target(ladder.step_config("L1"), {"spec": {}, "configs": {}}, p, 2)
    assert [c["config_id"] for c in root["T"]] == ["L1-00", "L1-01"]


# ---- Tie-break --------------------------------------------------------------------------------


def test_tie_break_prefers_simpler_more_shrunk_models():
    def cfg(ident, **kw):
        return dict(config_id=ident, **kw)
    equal = lambda c: 1.0  # noqa: E731
    small, big = cfg("a", width=4, depth=1, weight_decay=.01), cfg("b", width=16, depth=2, weight_decay=.5)
    assert [c["config_id"] for c in tune.rank([big, small], equal)] == ["a", "b"]           # lower capacity
    low, high = cfg("a", width=4, depth=1, weight_decay=.01), cfg("b", width=4, depth=1, weight_decay=.5)
    assert [c["config_id"] for c in tune.rank([low, high], equal)] == ["b", "a"]            # higher weight decay
    far, near = cfg("a", weight_decay=.1, alpha=.2), cfg("b", weight_decay=.1, alpha=.8)
    assert [c["config_id"] for c in tune.rank([far, near], equal)] == ["b", "a"]            # alpha closer to 1
    first, second = cfg("L1-00", weight_decay=.1), cfg("L1-01", weight_decay=.1)
    assert [c["config_id"] for c in tune.rank([second, first], equal)] == ["L1-00", "L1-01"]  # then the id
    assert tune.tie_break(small) == (4, -.01, 0., "a")
    # a higher score wins over every tie-break; differences below 12 decimals are ties
    scores = {"a": 1.0, "b": 1.0 + 1e-14, "c": 1.0 + 1e-6}
    ranked = tune.rank([small, big, cfg("c", width=64, depth=2, weight_decay=0.)], lambda c: scores[
        {"a": "a", "b": "b", "c": "c"}[c["config_id"]]])
    assert [c["config_id"] for c in ranked] == ["c", "a", "b"]


# ---- Stages, partial resume, selection ---------------------------------------------------------


@pytest.mark.parametrize("linear", [True, False])
def test_stages_and_partial_resume(tmp_path, monkeypatch, linear):
    p, _ = toy_project(tmp_path, monkeypatch) if linear else _mlp_root(tmp_path, monkeypatch)
    n = 2
    seeds1, seeds2 = ([0], [0]) if linear else ([0, 1], [0, 1, 2])
    original = tune.inner_fit
    calls = []

    def interrupted(*args):
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(tune, "inner_fit", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        tune.run_step("L1", workers=1)           # interrupted during stage 1 after one recorded fit
    path = tmp_path / "results/trials.csv"
    before = path.read_bytes()
    assert len(_trials(tmp_path)) == 1

    def counted(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(tune, "inner_fit", counted)
    selection = tune.run_step("L1", workers=1)
    assert path.read_bytes().startswith(before)  # resume appends
    rows = _trials(tmp_path)
    inner, outer = rows[rows.part == "inner"], rows[rows.part == "outer"]
    assert not rows.duplicated(["step", "part", "config_id", "seed", "block"]).any()
    # stage 1 covers every draw on the allowed blocks only: {0, 1, T}, never a block that no target may use
    stage1 = inner[inner.stage == 1]
    assert set(stage1.block) == {"0", "1", "T"} and set(inner.block) <= {"0", "1", "T"}
    assert len(stage1) == 2 * 3 * len(seeds1) and set(stage1.seed) == set(seeds1)
    expected = expected_selection(rows, p, seeds1, seeds2)
    # stage 2: only the shortlisted configurations, on the blocks of the targets that shortlisted them, new seeds only
    wanted = {(c, s, b) for t, e in expected.items() for c in e["short"] for b in e["blocks"]
              for s in seeds2 if s not in seeds1}
    assert {(r.config_id, r.seed, r.block) for r in inner[inner.stage == 2].itertuples()} == wanted
    # time-respecting: the rows behind a target's choice are exactly its allowed blocks
    for t, e in expected.items():
        assert e["blocks"] == ([str(b) for b in range(t + 1)] if t != "T" else ["0", "1", "T"])
    # the selection equals the independent recomputation
    for t, e in expected.items():
        assert selection["configs"][str(t)]["config_id"] == e["best"]
        assert selection["updates"][str(t)] == e["updates"]
        assert selection["inner_scores"][str(t)] == pytest.approx(e["score"])
        assert json.loads(inner[inner.config_id == e["best"]].config_json.iloc[0]) == selection["configs"][str(t)]
    assert selection["config"] == selection["configs"]["T"]
    # outer rows: one per fold and seed (linear: seed 0 only), refitted for U_j updates, never early-stopped
    fitted = seeds2[:1] if linear else seeds2
    assert len(outer) == n * len(fitted)
    for r in outer.itertuples():
        f = int(r.block)
        assert r.config_id == selection["configs"][str(f)]["config_id"] and r.seed in fitted
        assert r.updates == selection["updates"][str(f)] == expected[f]["updates"]
        assert np.isnan(r.best_update) and np.isnan(r.train_ce) and r.stage == 0
    by_fold = [outer[outer.block == str(f)].sort_values("seed").ce.tolist() for f in range(n)]
    assert selection["fold_val_ce"] == pytest.approx([float(np.mean(v)) for v in by_fold])
    np.testing.assert_allclose(np.array(selection["fold_seed_ce"], dtype=float),
                               np.array([v * (3 if linear else 1) for v in by_fold], dtype=float), rtol=0, atol=1e-12)
    assert selection["score"] == pytest.approx(np.mean(selection["fold_val_ce"]))
    assert selection["median"] == pytest.approx(np.median(selection["fold_val_ce"]))
    assert (selection["min"], selection["max"]) == (min(selection["fold_val_ce"]), max(selection["fold_val_ce"]))
    assert selection["fold_is_1N"] == [u == 0 for u in (selection["updates"]["0"], selection["updates"]["1"])]
    assert selection["seeds"] == [0, 1, 2] and selection["champion_before"] is None
    assert selection["validation_blocks"] == [[1999, 1999], [2000, 2000]]
    assert selection["protocol_hash"] == tune.protocol_hash(tmp_path / "configs/protocol.yaml")
    assert selection["n_configs_step"] == selection["n_configs_total"] == 2
    assert selection["n_candidates"] == 2
    assert selection["n_fits"] == len(inner) + len(outer) and len(calls) == len(inner)
    assert set(selection["inner_blocks"]) == {"0", "1", "T"}
    # the budget: stage 1 distinct fits + the stage-2 upper bound + the outer refits
    stage2_bound = (1 + 2 + 3) * 1 * len([s for s in seeds2 if s not in seeds1])
    total = 2 * 3 * len(seeds1) + stage2_bound + n * len(fitted)
    assert tune.fit_budget("L1") == (total, total)
    # raw curves, weekly series and winners are saved
    out = ladder.directory("L1")
    for r in inner.itertuples():
        assert tune._curve_path(out, r.config_id, r.seed, r.block).is_file()
        series = np.load(tune._series_path(out, "inner", r.config_id, r.seed, r.block))
        assert set(series.files) == {"dates", "net", "gross", "turnover"} and len(series["net"]) == len(series["dates"])
    for r in outer.itertuples():
        assert tune._series_path(out, "outer", r.config_id, r.seed, r.block).is_file()
    for f in range(n):
        for s in fitted:
            winner = np.load(out / f"raw/winners/fold{f}_s{s}.npz")
            assert {"scaler_mean", "scaler_std", "meta"} <= set(winner.files)
            assert json.loads(str(winner["meta"]))["updates"] == selection["updates"][str(f)]
    # a rerun returns the same selection, fits nothing and does not change trials.csv or selection.json
    saved, saved_selection = path.read_bytes(), (out / "selection.json").read_bytes()
    monkeypatch.setattr(tune, "inner_fit", lambda *a: pytest.fail("rerun fitted"))
    monkeypatch.setattr(tune, "outer_fit", lambda *a, **k: pytest.fail("rerun refitted"))
    assert tune.run_step("L1", workers=1) == selection
    assert path.read_bytes() == saved and (out / "selection.json").read_bytes() == saved_selection
    monkeypatch.setattr(tune, "inner_fit", original)
    estimate = tune.estimate("L1", 1)
    assert estimate["selection_fits_remaining"] == 0
    assert estimate["evaluation_refits"] == n * len(fitted)


def test_early_stopping_uses_only_inner_blocks(tmp_path, monkeypatch):
    p, _ = _mlp_root(tmp_path, monkeypatch)
    early, fixed = [], []
    real_fit, real_fixed = tune.train.fit, tune.train.fit_fixed

    def fit(model, train_batch, val_batch, **kw):
        early.append((len(train_batch[0]), len(val_batch[0])))
        return real_fit(model, train_batch, val_batch, **kw)

    def fit_fixed(model, batch, **kw):
        fixed.append((len(batch[0]), kw["updates"]))
        return real_fixed(model, batch, **kw)
    monkeypatch.setattr(tune.train, "fit", fit)
    monkeypatch.setattr(tune.train, "fit_fixed", fit_fixed)
    selection = tune.run_step("L1", workers=1)
    assert early and {v for _, v in early} == {p["folds"]["inner_block_weeks"]}      # the scored block never early-stops
    spec = selection["spec"]
    windows = {}
    for f in (0, 1):
        training, evaluation = tune._split(spec, selection["configs"][str(f)], f, p, "outer")
        windows[f] = (len(training.weeks), len(evaluation.weeks))
    assert len(fixed) == 6 and {(w, u) for w, u in fixed} == {
        (windows[f][0], selection["updates"][str(f)]) for f in (0, 1)}
    assert all(windows[f][0] > e for f in (0, 1) for e, _ in early[:1])


def test_outer_refit_uses_fit_fixed_on_the_training_window_only(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    spec, config = ladder.step_config("L1")["spec"], tune.sample_configs(ladder.step_config("L1"), p, 1)[0]
    monkeypatch.setattr(tune.train, "fit", lambda *a, **k: pytest.fail("early-stopping fit on an outer refit"))
    seen = []
    real = tune.train.fit_fixed

    def spy(model, batch, **kw):
        seen.append((len(batch[0]), kw["updates"]))
        return real(model, batch, **kw)
    monkeypatch.setattr(tune.train, "fit_fixed", spy)
    result = tune.outer_fit(spec, config, 0, 1, 7, p)
    training, evaluation = tune._split(spec, config, 1, p, "outer")
    assert seen == [(len(training.weeks), 7)] and len(result["history"]) == 7
    assert result["weights"].shape == evaluation.mask.shape
    assert "artifact" not in result and "artifact" in tune.outer_fit(spec, config, 0, 1, 1, p, keep_model=True)


@pytest.mark.parametrize("kind,since,protected", [("linear", "1999-01-01", [0]), ("linear", "2000-01-01", [0, 1]),
                                                  ("mlp", "2000-01-01", [0, 1])])
def test_later_data_never_enters_selection_or_outer_weights(tmp_path, monkeypatch, kind, since, protected):
    """Returns from the outer block of fold j on cannot change target j's selection, U_j or outer policy."""
    runs = {}
    for name, perturb in (("a", False), ("b", True)):
        root = tmp_path / name
        root.mkdir()
        p, daily = (toy_project if kind == "linear" else _mlp_root)(root, monkeypatch)
        dev = daily.loc[:p["data"]["development_end"]].copy()
        if perturb:
            rng = np.random.default_rng(5)
            dev.loc[since:] = rng.normal(0.002, 0.03, dev.loc[since:].shape)
        _set_daily(monkeypatch, dev)
        selection = tune.run_step("L1", workers=1)
        out = ladder.directory("L1")
        runs[name] = (selection, _trials(root), {f: np.load(out / f"raw/winners/fold{f}_s0.npz") for f in (0, 1)})
    (a, rows_a, win_a), (b, rows_b, win_b) = runs["a"], runs["b"]
    key = ["part", "config_id", "seed", "block"]
    merged = rows_a.merge(rows_b, on=key, suffixes=("_a", "_b"))
    for t in protected:
        assert a["configs"][str(t)] == b["configs"][str(t)] and a["updates"][str(t)] == b["updates"][str(t)]
        assert a["inner_scores"][str(t)] == b["inner_scores"][str(t)]
        for block in range(t + 1):   # every inner fit that fold t may use is bit-identical
            same = merged[(merged.part == "inner") & (merged.block == str(block))]
            assert len(same) and (same.ce_a == same.ce_b).all() and (same.best_update_a == same.best_update_b).all()
        # the outer policy of the fold is the same; only the CE (computed on the changed block) may move
        for name in win_a[t].files:
            if name != "meta":
                assert np.array_equal(win_a[t][name], win_b[t][name]), name
    # exactly the outer blocks in the perturbed period change their CE; earlier ones are bit-identical
    moved = [f for f in (0, 1) if a["fold_val_ce"][f] != b["fold_val_ce"][f]]
    assert moved == list(range(protected[-1], 2))
    # the final test's inner block B_T lies in the perturbed period: the sanity check that it did bite
    final = merged[(merged.part == "inner") & (merged.block == "T")]
    assert len(final) and not (final.ce_a == final.ce_b).all()   # B_T lies in the perturbed period for both dates


@pytest.mark.parametrize("linear", [True, False])
def test_zero_updates_is_one_over_n_exactly(tmp_path, monkeypatch, linear):
    p, _ = toy_project(tmp_path, monkeypatch) if linear else _mlp_root(tmp_path, monkeypatch)
    original = tune.inner_fit

    def never_improves(*args):
        result = original(*args)
        result["best_update"] = 0
        return result
    monkeypatch.setattr(tune, "inner_fit", never_improves)
    selection = tune.run_step("L1", workers=1)
    assert selection["updates"] == {"0": 0, "1": 0, "T": 0} and selection["fold_is_1N"] == [True, True]
    assert (_trials(tmp_path).query("part == 'outer'").updates == 0).all()
    policies = tune.materialize(selection, [0, 1], [0, 1, 2], p)
    fee, gamma = tune._objective(p)
    for f in (0, 1):
        _, evaluation = tune._split(selection["spec"], selection["configs"][str(f)], f, p, "outer")
        one_over_n = evaluation.mask / evaluation.mask.sum(axis=1, keepdims=True)
        for policy in policies[f]:
            np.testing.assert_array_equal(policy.weights, one_over_n)
        expected = tune.equal_weight(evaluation).execute(fee)
        assert selection["fold_val_ce"][f] == pytest.approx(tune._ce_stats(tune.equal_weight(evaluation), fee, gamma)[0]["ce"])
        assert expected.net.shape == (len(evaluation.weeks),)


def test_benchmark_step_scores_one_over_n(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    selection = tune.run_step("L0", workers=1)
    assert selection["fold_is_1N"] == [True, True] and selection["updates"] == {"0": 0, "1": 0, "T": 0}
    assert not (tmp_path / "results/trials.csv").exists()
    fee, gamma = tune._objective(p)
    for f in (0, 1):
        ds = tune._split(ladder.step_config("L1")["spec"], dict(momentum_lookback_weeks=4), f, p, "outer")[1]
        assert selection["fold_val_ce"][f] == pytest.approx(tune._ce_stats(tune.equal_weight(ds), fee, gamma)[0]["ce"])


def test_dry_run_uses_one_fold_one_seed_and_two_draws(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    selected = tune.run_step("L1", workers=1, dry_run=True)
    rows = pd.read_csv(ladder.directory("L1", True) / "trials.csv", dtype={"block": str})
    inner = rows[rows.part == "inner"]
    assert set(inner.block) == {"0", "T"} and set(inner.seed) == {0} and inner.config_id.nunique() == 2
    assert len(rows[rows.part == "outer"]) == 1 and set(selected["configs"]) == {"0", "T"}
    assert selected["seeds"] == [0] and len(selected["fold_val_ce"]) == 1


# ---- Resume checks -------------------------------------------------------------------------------


def test_resume_checks_config_even_with_cached_selection(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    saved = path.read_bytes()
    out = ladder.directory("L1") / "selection.json"
    before = out.read_bytes()
    old = tune.sample_configs(ladder.step_config("L1"), p)[0]
    p["tuning"]["search_seed"] += 1
    new = tune.sample_configs(ladder.step_config("L1"), p)[0]
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    monkeypatch.setattr(tune, "inner_fit", lambda *args: pytest.fail("unverified resume"))
    with pytest.raises(tune.ResumeMismatch) as error:
        tune.run_step("L1", workers=1)
    for text in ("L1", old["config_id"], json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True),
                 "dated amendment", "trials.csv"):
        assert text in str(error.value)
    assert path.read_bytes() == saved and out.read_bytes() == before


def test_resume_refuses_an_outer_row_of_another_configuration(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    rows = tune._rows(path)
    for row in rows:
        if row["part"] == "outer" and row["block"] == "1":
            row["config_id"] = "L1-99"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tune.TRIAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    saved = path.read_bytes()
    monkeypatch.setattr(tune, "outer_fit", lambda *a, **k: pytest.fail("refitted"))
    with pytest.raises(tune.ResumeMismatch, match="outer fold 1.*L1-99"):
        tune.run_step("L1", workers=1)
    assert path.read_bytes() == saved


def test_trials_file_with_other_columns_is_refused(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/trials.csv").write_text("step,config_id,seed,fold,val_ce\nL1,L1-00,0,0,.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="older version"):
        tune.run_step("L1", workers=1)


@pytest.mark.parametrize("suffix", [b'L1,1,"partial', b"L1,1\r\n"])
def test_resume_repairs_tail_and_refits_nonfinite(tmp_path, monkeypatch, capsys, suffix):
    toy_project(tmp_path, monkeypatch)
    selected = tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    rows = tune._rows(path)
    assert rows[0]["part"] == "inner"
    rows[0]["ce"] = "nan"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with path.open("ab") as stream:
        stream.write(suffix)
    original = tune.inner_fit
    calls = []

    def refit(*args):
        calls.append((args[1]["config_id"], args[2], str(args[3])))
        return original(*args)
    monkeypatch.setattr(tune, "inner_fit", refit)
    tune.check_protocol_guard()
    assert tune.run_step("L1", workers=1) == selected
    assert calls == [(rows[0]["config_id"], int(rows[0]["seed"]), rows[0]["block"])]
    assert "incomplete last trial row" in capsys.readouterr().err
    repaired = pd.read_csv(path)
    assert len(repaired) == len(rows) and np.isfinite(repaired.ce).all()
    assert not repaired.duplicated(["step", "part", "config_id", "seed", "block"]).any()


# ---- Protocol guard -------------------------------------------------------------------------------


def test_guard_always_requires_a_dated_amendment(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    tune.check_protocol_guard()                        # the toy helper recorded its hash
    digest = tune.protocol_hash(tmp_path / "configs/protocol.yaml")
    doc = tmp_path / "docs/DECISIONS.md"
    shutil.copy(REAL_ROOT / "docs/DECISIONS.md", doc)  # a fresh checkout: no entry for this hash
    assert not (tmp_path / "results").exists()
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()                    # refused even though no result exists yet
    original = doc.read_text(encoding="utf-8")
    heading = "## Protocol amendments\n"
    for text in (f"{original}\n- {digest[:12]} without a date\n",                   # no date
                 f"2026-12-02 {digest[:12]}\n{original}",                              # outside the section
                 original.replace(heading, f"{heading}\n- 2026-13-45 {digest[:12]}\n"),  # not a date
                 original.replace(heading, f"{heading}\n- 2026-12-02 abcdefabcdef\n")):  # another hash
        doc.write_text(text, encoding="utf-8")
        with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
            tune.check_protocol_guard()
    # a hash recorded in earlier results is not an exemption
    (tmp_path / "results/L1").mkdir(parents=True)
    (tmp_path / "results/trials.csv").write_text(f"protocol_hash\n{digest}\n", encoding="utf-8")
    (tmp_path / "results/L1/selection.json").write_text(json.dumps({"protocol_hash": digest}), encoding="utf-8")
    doc.write_text(original, encoding="utf-8")
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()
    amend(tmp_path)
    tune.check_protocol_guard()


def test_hash_ignores_line_endings_and_a_step_file_change_needs_a_new_line(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    protocol = tmp_path / "configs/protocol.yaml"
    step = tmp_path / "configs/L4.yaml"
    original = tune.protocol_hash(protocol)
    for path in (protocol, step):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert tune.protocol_hash(protocol) == original
    tune.check_protocol_guard()                        # CRLF checkout of the approved files: still approved
    lf = step.read_bytes().replace(b"\r\n", b"\n")
    step.write_bytes(lf + b"# reviewed search change\n")
    digest = tune.protocol_hash(protocol)
    assert digest != original
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()
    amend(tmp_path, "amended L4")
    tune.check_protocol_guard()
    protocol.write_text(protocol.read_text(encoding="utf-8") + "\n# edit\n", encoding="utf-8")   # and the protocol too
    with pytest.raises(tune.ProtocolChanged):
        tune.check_protocol_guard()


# ---- Budget and estimate ----------------------------------------------------------------------------


def _fresh_checkout(tmp_path, monkeypatch):
    """The real protocol on a checkout without results: nothing decided, nothing recorded."""
    monkeypatch.setattr(ladder, "history", lambda: pd.DataFrame())
    monkeypatch.setattr(tune, "_rows", lambda path, **kwargs: [])
    monkeypatch.setattr(ladder, "directory", lambda *args: tmp_path / "nothing")


def test_estimate_times_three_last_block_fits_and_counts_the_real_budget(tmp_path, monkeypatch):
    _fresh_checkout(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(tune, "inner_fit", lambda *args: calls.append(args))
    p = ladder.protocol()
    n, t = len(p["folds"]["validation_blocks"]), p["tuning"]
    # independent formula for L1 (linear: seed 0 only): stage 1 = distinct (config, seed, block), the ids
    # are shared by all targets so blocks 0..n-1 and T count once; no extra stage-2 seeds; one outer refit per fold
    stage1 = t["n_configs"] * (n + 1) * 1
    total = stage1 + 0 + n * 1
    est = tune.estimate("L1", 2)
    assert len(calls) == 3 and all(args[2] == 0 and args[3] == n - 1 for args in calls)
    assert est["selection_fits_remaining"] == total == 305
    assert est["evaluation_refits"] == n * 1 and est["fits_remaining"] == total + n
    assert est["estimated_wall_seconds"] == est["seconds_per_fit"] * est["fits_remaining"] / 2
    assert est["stand_in"] is False and tune.fit_budget("L1") == (0, total)


def test_estimate_stand_in_for_an_undecided_mlp_step(tmp_path, monkeypatch):
    _fresh_checkout(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(tune, "inner_fit", lambda *args: calls.append(args))
    p = ladder.protocol()
    n, t = len(p["folds"]["validation_blocks"]), p["tuning"]
    est = tune.estimate("L6", 4)
    assert est["stand_in"] is True and len(calls) == 3 and calls[0][0]["model.kind"] == "mlp"
    # stage 1: 50 configs x 6 blocks x 3 seeds; stage 2 upper bound: shortlist x sum of the targets' block counts
    # x the 2 extra seeds; outer: 5 folds x 5 seeds
    blocks = sum(range(1, n + 1)) + (n + 1)
    total = t["n_configs"] * (n + 1) * len(t["stage1_seeds"]) + t["shortlist"] * blocks * 2 + n * len(t["stage2_seeds"])
    assert est["selection_fits_remaining"] == total == 1051 and total > 0
    assert est["evaluation_refits"] == n * len(t["stage2_seeds"]) + n * 1       # the MLP challenger and the linear stand-in
    # the same chain with an applicable market-state step: the stand-in carries the MLP of L6
    assert tune.estimate("L7", 2)["stand_in"] is True


def test_configured_benchmark_is_the_floor(monkeypatch):
    p = ladder.protocol()
    p["ladder"]["order"][0] = "L9"
    patch = ladder.step_config("L2")
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    monkeypatch.setattr(ladder, "step_config", lambda step: patch)
    monkeypatch.setattr(ladder, "predecessor", lambda *args, **kwargs: "L9")
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L9", {"model.kind": "equal_weight"}))
    with pytest.raises(ladder.LadderError, match="decided model champion"):
        tune._context("L2", False)
    with pytest.raises(ladder.LadderError, match="model champion"):
        tune.estimate("T", 1, rehearse=True)


# ---- Worker pool -------------------------------------------------------------------------------------


def test_worker_failure_drains_completed_and_cancels(monkeypatch):
    # Deliver the failure first while a second future is already complete and a third is queued.
    events, futures = [], []

    def failing(value):
        if value == 0:
            raise ValueError("bad fit")
        return value

    class Pool:
        def __init__(self, workers, **kwargs):
            assert workers == 2 and kwargs["initializer"] is tune._worker_init

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, value):
            task = Future()
            futures.append(task)
            if value != 2:
                try:
                    task.set_result(fn(value))
                except ValueError as error:
                    task.set_exception(error)
            return task

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            events.append("cancel")
            futures[-1].cancel()

    monkeypatch.setattr(tune, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(tune, "as_completed", lambda pending: iter(futures))
    with pytest.raises(RuntimeError, match="failed.*broken.*bad fit") as failure:
        for pair in tune._jobs(failing, {"broken": (0,), "saved": (1,), "queued": (2,)}, workers=2):
            events.append(pair)
    assert isinstance(failure.value.__cause__, ValueError)
    # One cancel in the failure branch, one in the final cleanup.
    assert events == [("saved", 1), "cancel", "cancel"] and futures[-1].cancelled()


def test_consumer_error_cancels_queued_fits(monkeypatch):
    events, futures = [], []

    class Pool:
        def __init__(self, workers, **kwargs):
            pass

        def submit(self, fn, value):
            task = Future()
            task.set_result(fn(value))
            futures.append(task)
            return task

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            events.append("cancel")

    monkeypatch.setattr(tune, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(tune, "as_completed", lambda pending: iter(futures))
    with pytest.raises(OSError, match="disk full"):
        for _ in tune._jobs(lambda value: value, {"a": (0,), "b": (1,), "c": (2,)}, workers=2):
            raise OSError("disk full")  # the consumer fails on the first result
    assert events == ["cancel"]


def test_serial_run_preserves_torch_settings(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "_worker_init", lambda: pytest.fail("worker initializer in parent"))
    before = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())
    tune.run_step("L1", workers=1, dry_run=True)
    tune.estimate("L1", workers=1)
    assert before == (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())


def _worker_probe(value):
    return int(value), torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()


def test_spawned_worker_reports_key_and_preserves_success():
    before = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())
    saved = {}
    with pytest.raises(RuntimeError, match="broken.*invalid literal") as error:
        for key, result in tune._jobs(_worker_probe, {"ok": ("7",), "broken": ("bad",)}, workers=2):
            saved[key] = result
    assert isinstance(error.value.__cause__, ValueError)
    assert saved == {"ok": (7, 1, True)}
    assert before == (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())


# ---- CLI, ignore rules, small helpers ----------------------------------------------------------------------


def test_runtime_controls_estimate_and_workers(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ladder.ROOT))
    import run
    p = ladder.protocol()
    p["runtime"] = dict(confirm_above_seconds=12, gb_per_worker=2)
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    monkeypatch.setattr(tune, "check_protocol_guard", lambda: None)
    assert run.main(["--print-runtime"]) == 0
    assert json.loads(capsys.readouterr().out) == p["runtime"]
    monkeypatch.setattr(run.psutil, "cpu_count", lambda **kw: 12)
    monkeypatch.setattr(run.psutil, "virtual_memory", lambda: type("Memory", (), {"available": 9 * 1024**3})())

    def estimate(step, workers, **kwargs):
        assert workers == 4
        return dict(estimated_wall_seconds=13, fits_remaining=3, selection_fits_remaining=2,
                    evaluation_refits=1, seconds_per_fit=1)
    monkeypatch.setattr(tune, "estimate", estimate)
    assert run.main(["--step", "L1", "--estimate"]) == 10
    p["runtime"]["confirm_above_seconds"] = 13
    assert run.main(["--step", "L1", "--estimate"]) == 0


def test_generated_paths_are_ignored():
    paths = ["pytest-cache-files-test/nodeids", "results/dryrun/final/summary.csv"]
    result = subprocess.run(["git", "check-ignore", "--no-index", *paths], cwd=ladder.ROOT,
                            check=True, text=True, capture_output=True)
    assert result.stdout.splitlines() == paths


def test_investable_drops_leading_weeks_without_available_industries():
    from aif.data import Dataset
    mask = np.ones((6, 3), dtype=bool)
    mask[:2] = False          # start of the ZIP: no complete feature history yet
    mask[3, 1:] = False       # partial availability stays
    ds = Dataset(pd.DataFrame({"execution": pd.date_range("1927-01-01", periods=6, freq="7D")}),
                 np.zeros((6, 3, 1)), np.ones((6, 3)), mask, ("momentum",))
    trimmed = tune._investable(ds)
    assert len(trimmed.weeks) == 4 and trimmed.mask.any(axis=1).all()
    assert trimmed.weeks.execution.iloc[0] == ds.weeks.execution.iloc[2]
    assert tune._investable(trimmed) is trimmed


def test_status_lists_every_step_of_the_ladder(monkeypatch, capsys):
    import run
    monkeypatch.setattr(tune, "check_protocol_guard", lambda: None)   # the guard has its own tests
    assert run.main(["--status"]) == 0
    text = capsys.readouterr().out
    for step in ladder.protocol()["ladder"]["order"]:
        assert any(line.startswith(step + " ") for line in text.splitlines()), step


# ---- No-op guards ----------------------------------------------------------------------------------------


def _linear_champion(tmp_path, monkeypatch, order):
    p, daily = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = order
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in order[:2]:
        tune.run_step(step, workers=1)
        ladder.decide(step)
    return p


def test_market_state_is_refused_for_a_linear_champion(tmp_path, monkeypatch):
    # A feature that is constant across industries cancels in a linear softmax.
    p = _linear_champion(tmp_path, monkeypatch, ["L0", "L1", "L3", "L5", "L6", "L7"])
    parent = ladder.selection("L1")
    spec = ladder.resolve_spec(ladder.step_config("L7"), parent["spec"])
    assert tune.feature_effect(ladder.step_config("L7"), parent, spec, p) < ladder.NO_EFFECT
    monkeypatch.setattr(tune, "inner_fit", lambda *a: pytest.fail("a refused step was tuned"))
    with pytest.raises(ladder.NoOpStep, match="L7 refused, not applicable: no effect under a linear softmax"):
        tune.run_step("L7", workers=1)
    assert not (ladder.directory("L7") / "selection.json").exists()
    # an MLP probe does react to the same feature, so the guard does not block the step there
    mlp = {**parent, "spec": ladder.resolve_spec(ladder.step_config("L6"), parent["spec"])}
    both = ladder.resolve_spec(ladder.step_config("L7"), mlp["spec"])
    assert tune.feature_effect(ladder.step_config("L7"), mlp, both, p) > 1e-6
    # real industry-specific features and a changed normalisation have an effect on a linear model
    for step in ("L3", "L5"):
        wider = ladder.resolve_spec(ladder.step_config(step), parent["spec"])
        assert tune.feature_effect(ladder.step_config(step), parent, wider, p) > 1e-6


def test_cli_records_a_refused_step_and_continues(tmp_path, monkeypatch, capsys):
    import run
    _linear_champion(tmp_path, monkeypatch, ["L0", "L1", "L7", "L10"])
    monkeypatch.setattr(manifest, "require_clean", lambda: None)   # the toy run is not a clean checkout
    monkeypatch.setattr(manifest, "check", lambda: None)
    assert run.main(["--step", "L7", "--estimate", "--workers", "1"]) == 0   # estimate only reports, records nothing
    assert "not applicable" in capsys.readouterr().out and len(ladder.history()) == 2
    assert run.main(["--step", "L7", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "recorded as not applicable" in out
    rows = ladder.history().set_index("step")
    assert rows.loc["L7", "decision"] == "not applicable" and "linear softmax" in rows.loc["L7", "reason"]
    assert ladder.current_champion()[0] == "L1"
    assert tune.fit_budget("L7") == (0, 0)


def test_ensemble_of_a_linear_champion_is_refused():
    parent = dict(spec=ladder.resolve_spec(ladder.step_config("L1"), {}), config={})
    challenger = ladder.resolve_spec(ladder.step_config("L9"), parent["spec"])
    with pytest.raises(ladder.NoOpStep, match="ensemble of a linear model"):
        ladder.check_effect(ladder.step_config("L9"), parent, challenger, ladder.protocol())
    mlp = dict(spec=ladder.resolve_spec(ladder.step_config("L6"), parent["spec"]), config={})
    ladder.check_effect(ladder.step_config("L9"), mlp, ladder.resolve_spec(ladder.step_config("L9"), mlp["spec"]),
                        ladder.protocol())


# ---- Null feature (simulation only) --------------------------------------------------------------------------


def test_noise_feature_adds_exactly_one_column_and_is_one_spec_change(tmp_path, monkeypatch):
    p, _ = toy_project(tmp_path, monkeypatch)
    parent_spec = ladder.step_config("L1")["spec"]
    step_cfg = dict(step="L5", kind="learn", patch={"features.noise": 7}, search={})
    spec = ladder.resolve_spec(step_cfg, parent_spec)
    ladder.one_change_check(parent_spec, spec)                      # exactly one changed key
    config = tune.sample_configs(ladder.step_config("L1"), p, 1)[0]
    plain = tune._split(parent_spec, config, 0, p, "inner")
    noisy = tune._split(spec, config, 0, p, "inner")
    for before, after in zip(plain, noisy):
        assert after.X.shape[-1] == before.X.shape[-1] + 1
        np.testing.assert_array_equal(after.X[..., :-1], before.X)
        assert after.feature_names[-1] == "noise_7" and after.feature_names[:-1] == before.feature_names
        assert after.mask.shape == before.mask.shape and np.isfinite(after.X[..., -1]).all()
    assert abs(float(noisy[0].X[..., -1].mean())) < .2 and .8 < float(noisy[0].X[..., -1].std()) < 1.2
    again = tune._split(spec, config, 0, p, "inner")
    np.testing.assert_array_equal(again[0].X, noisy[0].X)           # the column depends on the seed only
    other = tune._split({**parent_spec, "features.noise": 8}, config, 0, p, "inner")
    assert not np.array_equal(other[0].X[..., -1], noisy[0].X[..., -1])
    # the noise feature has a measurable effect for a probe (it is not a no-op step)
    ladder.check_effect(step_cfg, dict(spec=parent_spec, configs={"0": config}), spec, p)


# ---- Review round 1: pins for the fixes ---------------------------------------------------------------------


def _rewrite_rows(path, mutate):
    rows = tune._rows(path)
    for row in rows:
        mutate(row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tune.TRIAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _mlp_chain(tmp_path, monkeypatch, order):
    """MLP root, L0 and L1 run and decided; ``order`` becomes the protocol's ladder order."""
    p, daily = _mlp_root(tmp_path, monkeypatch)
    p["ladder"]["order"] = order
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in order[:2]:
        tune.run_step(step, workers=1)
        ladder.decide(step)
    return p


def test_one_over_n_refit_ignores_tuned_strategy_keys(tmp_path, monkeypatch):
    """R01: U = 0 is the benchmark itself (weekly, alpha 1), whatever the configuration carries."""
    p, _ = _mlp_root(tmp_path, monkeypatch)
    spec = ladder.resolve_spec(ladder.step_config("L1"), {})
    spec["strategy.rebalance_weeks"] = "tuned"
    spec["strategy.alpha"] = "tuned"
    config = {**tune.sample_configs(ladder.step_config("L1"), p, 1)[0], "rebalance_weeks": 4, "alpha": .5}
    assert tune.one_over_n_strategy(spec, config, 0) == (1, 1.)
    assert tune.one_over_n_strategy(spec, config, 3) == (4, .5)
    _, evaluation = tune._split(spec, config, 0, p, "outer")
    zero = tune.outer_fit(spec, config, 0, 0, 0, p)
    assert zero["k"] == 1 and zero["alpha"] == 1.
    np.testing.assert_array_equal(zero["weights"], tune.equal_weight(evaluation).weights)
    trained = tune.outer_fit(spec, config, 0, 0, 2, p)          # control: a trained refit keeps the tuned keys
    assert trained["k"] == 4 and trained["alpha"] == .5


def test_resume_refuses_an_outer_row_with_other_updates_or_configuration(tmp_path, monkeypatch):
    """R06: the stored outer row must match the selection's configuration (ignoring its id) and U."""
    toy_project(tmp_path, monkeypatch)
    tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    original = path.read_bytes()
    monkeypatch.setattr(tune, "outer_fit", lambda *a, **k: pytest.fail("refitted"))

    def edit(change):
        path.write_bytes(original)
        _rewrite_rows(path, lambda row: change(row) if row["part"] == "outer" and row["block"] == "1" else None)
        return path.read_bytes()

    def other_id(row):                       # the id key inside the json is not part of the comparison
        row["config_json"] = json.dumps({**json.loads(row["config_json"]), "config_id": "elsewhere"}, sort_keys=True)
    edit(other_id)
    tune.run_step("L1", workers=1)           # control: no mismatch

    def other_updates(row):
        row["updates"] = str(int(row["updates"]) + 1)

    def other_lr(row):
        row["config_json"] = json.dumps({**json.loads(row["config_json"]), "lr": 0.123456}, sort_keys=True)
    for change in (other_updates, other_lr):
        saved = edit(change)
        with pytest.raises(tune.ResumeMismatch, match="outer fold 1"):
            tune.run_step("L1", workers=1)
        assert path.read_bytes() == saved


def test_superseded_hash_is_refused_even_if_another_dated_line_names_it(tmp_path, monkeypatch):
    """R08: "supersedes <hash>" outranks any dated line that mentions the same hash."""
    toy_project(tmp_path, monkeypatch)
    digest = tune.protocol_hash(tmp_path / "configs/protocol.yaml")
    tune.check_protocol_guard()
    assert digest[:12] not in tune.superseded_hashes()
    doc = tmp_path / "docs/DECISIONS.md"
    text = doc.read_text(encoding="utf-8")
    head, marker, rest = text.partition("## Protocol amendments\n")
    doc.write_text(f"{head}{marker}\n- 2026-12-03 new protocol abcdefabcdef, supersedes `{digest[:12]}`\n{rest}",
                   encoding="utf-8")
    assert digest[:12] in tune.superseded_hashes() and "abcdefabcdef" not in tune.superseded_hashes()
    with pytest.raises(tune.ProtocolChanged, match=f"{digest[:12]}.*superseded"):
        tune.check_protocol_guard()                      # the toy line "2026-12-02 ... <hash>" is still there


def test_selection_json_is_written_with_lf_line_ends(tmp_path, monkeypatch):
    """R10: the file digest recorded in ladder.csv must not depend on the platform's newline."""
    toy_project(tmp_path, monkeypatch)
    tune.run_step("L1", workers=1)
    raw = (ladder.directory("L1") / "selection.json").read_bytes()
    assert b"\r\n" not in raw and b"\r" not in raw and raw.endswith(b"}\n") and raw.count(b"\n") > 10


def _overlay_rows(step, tag, blocks, seeds, alphas=21, outer=()):
    rows = [dict(step=step, part="inner", config_id=f"L10-{a:02d}~{tag}", seed=str(s), block=str(b))
            for b in blocks for s in seeds for a in range(alphas)]
    rows += [dict(step=step, part="outer", config_id=ident, seed=str(s), block=str(f)) for ident, s, f in outer]
    return rows


@pytest.mark.parametrize("ensemble", [False, True])
def test_overlay_budget_counts_fits_not_alphas(tmp_path, monkeypatch, ensemble):
    """R13: one fit per seed per distinct (champion config, inner block); alpha is free."""
    _fresh_checkout(tmp_path, monkeypatch)
    p = ladder.protocol()
    n, seeds = len(p["folds"]["validation_blocks"]), len(p["tuning"]["stage2_seeds"])
    spec = ladder.resolve_spec(ladder.step_config("L6"), ladder.resolve_spec(ladder.step_config("L1"), {}))
    if ensemble:
        spec = ladder.resolve_spec(ladder.step_config("L9"), spec)
    config = {k: v for k, v in tune.sample_configs(ladder.step_config("L6"), p, 1)[0].items() if k != "config_id"}
    other = {**config, "lr": config["lr"] * 2}

    def parent(last):
        return dict(spec=spec, updates={str(t): 50 for t in tune.targets(p)},
                    configs={str(t): {**(last if t == tune.T else config), "config_id": f"X-{t}"} for t in tune.targets(p)})
    # every target has the same configuration: blocks B_0..B_{n-1} and B_T, each fitted once per seed
    shared = (n + 1) * seeds
    assert tune.fit_budget("L10", parent=parent(config)) == (0, shared + n * seeds)
    # the final test's own configuration adds its n + 1 blocks again
    assert tune.fit_budget("L10", parent=parent(other)) == (0, (2 * n + 1) * seeds + n * seeds)

    tag = tune._overlay_tag(config)
    fitted = [0] if ensemble else range(seeds)
    rows = _overlay_rows("L10", tag, [0, 1], fitted)                      # 2 blocks x 21 alphas x the fitted seeds
    outer = [(f"X-{f}~ens" if ensemble else f"X-{f}", s, f) for f in range(n) for s in ([0] if ensemble else range(seeds))]
    monkeypatch.setattr(tune, "_rows", lambda path, **kwargs: rows + _overlay_rows("L9", tag, [0], [0]))
    assert tune.fit_budget("L10", parent=parent(config)) == (2 * seeds, shared + n * seeds)
    rows += _overlay_rows("L10", tag, [], [], outer=outer)
    assert tune.fit_budget("L10", parent=parent(config)) == (2 * seeds + n * seeds, shared + n * seeds)


def test_ensemble_resume_does_not_refit_a_fold_with_an_ensemble_row(tmp_path, monkeypatch):
    """R13 / R14: a stored ``~ens`` row is final; the per-seed members are saved as series files."""
    _mlp_chain(tmp_path, monkeypatch, ["L0", "L1", "L9"])
    first = tune.run_step("L9", workers=1)
    out = ladder.directory("L9")
    rows = _trials(tmp_path)
    ens = rows[(rows.step == "L9") & (rows.part == "outer")]
    assert len(ens) == 2 and ens.config_id.str.endswith("~ens").all()
    for f in (0, 1):
        ident = first["configs"][str(f)]["config_id"]
        assert (out / f"raw/series/outer_{ident}~ens_s0_b{f}.npz").is_file()
        for s in first["seeds"]:                                         # R14: every member's weekly series
            with np.load(out / f"raw/series/outer_{ident}_s{s}_b{f}.npz") as member:
                assert {"net", "gross", "turnover"} <= set(member.files) and len(member["net"]) > 1
    monkeypatch.setattr(tune, "outer_fit", lambda *a, **k: pytest.fail("refitted a finished ensemble fold"))
    (out / "selection.json").unlink()
    assert tune.run_step("L9", workers=1) == first
    assert tune.fit_budget("L9") == (6, 6)


def test_overlay_saves_inner_loss_curves_and_counts_its_budget(tmp_path, monkeypatch):
    """R14 (curves) and R13 on a real overlay run: done equals total when every fit is recorded."""
    _mlp_chain(tmp_path, monkeypatch, ["L0", "L1", "L10"])
    selection = tune.run_step("L10", workers=1)
    out = ladder.directory("L10")
    rows = _trials(tmp_path)
    inner = rows[(rows.step == "L10") & (rows.part == "inner")]
    assert len(inner) and inner.config_id.str.contains("~").all()
    for row in inner.itertuples():
        curve = out / f"raw/curves/{row.config_id}_s{row.seed}_b{row.block}.csv"
        assert curve.is_file() and len(pd.read_csv(curve)) > 0, curve.name
    seeds = len(selection["seeds"])
    fits = {(c.split("~")[-1], b) for c, b in zip(inner.config_id, inner.block)}
    total = len(fits) * seeds + 2 * seeds
    (out / "selection.json").unlink()
    assert tune.fit_budget("L10") == (total, total)


# ---- Review round 2 --------------------------------------------------------------------------------


@pytest.mark.parametrize("ensemble", [False, True])
def test_overlay_group_is_done_only_with_all_its_alpha_rows(tmp_path, monkeypatch, ensemble):
    """C6: 1 of 21 alpha rows of a (tag, block, seed) group -> not done (the overlay would refit it); all 21 -> done."""
    _fresh_checkout(tmp_path, monkeypatch)
    p = ladder.protocol()
    seeds = len(p["tuning"]["stage2_seeds"])
    spec = ladder.resolve_spec(ladder.step_config("L6"), ladder.resolve_spec(ladder.step_config("L1"), {}))
    if ensemble:
        spec = ladder.resolve_spec(ladder.step_config("L9"), spec)
    config = {k: v for k, v in tune.sample_configs(ladder.step_config("L6"), p, 1)[0].items() if k != "config_id"}
    parent = dict(spec=spec, updates={str(t): 50 for t in tune.targets(p)},
                  configs={str(t): {**config, "config_id": f"X-{t}"} for t in tune.targets(p)})
    tag = tune._overlay_tag(config)
    alphas = len(tune.sample_configs(ladder.step_config("L10"), p))
    assert alphas == 21
    per_row = seeds if ensemble else 1
    rows = []
    monkeypatch.setattr(tune, "_rows", lambda path, **kwargs: list(rows))
    total = tune.fit_budget("L10", parent=parent)[1]

    rows[:] = _overlay_rows("L10", tag, [0], [0])[:1]                     # one alpha row of one group
    assert tune.fit_budget("L10", parent=parent) == (0, total)
    rows[:] = _overlay_rows("L10", tag, [0], [0])[:alphas - 1]            # 20 of 21
    assert tune.fit_budget("L10", parent=parent) == (0, total)
    rows[:] = _overlay_rows("L10", tag, [0], [0])                         # all 21
    assert tune.fit_budget("L10", parent=parent) == (per_row, total)
    rows[:] = _overlay_rows("L10", tag, [0], [0]) + _overlay_rows("L10", tag, [1], [0])[:5]   # second group partial
    assert tune.fit_budget("L10", parent=parent) == (per_row, total)
    rows[:] = _overlay_rows("L10", tag, [0, 1], [0])
    assert tune.fit_budget("L10", parent=parent) == (2 * per_row, total)


def test_overlay_n_fits_counts_physical_fits_not_alpha_rows(tmp_path, monkeypatch):
    """C6: selection.json n_fits of an overlay step = fits recorded (alpha rows are free) = fit_budget(recorded=True)."""
    _mlp_chain(tmp_path, monkeypatch, ["L0", "L1", "L10"])
    selection = tune.run_step("L10", workers=1)
    rows = _trials(tmp_path)
    inner = rows[(rows.step == "L10") & (rows.part == "inner")]
    outer = rows[(rows.step == "L10") & (rows.part == "outer")]
    groups = {(c.split("~")[-1], b, s) for c, b, s in zip(inner.config_id, inner.block, inner.seed)}
    assert len(inner) == 21 * len(groups) and len(groups) > 1             # many alpha rows per physical fit
    assert selection["n_fits"] == len(groups) + len(outer)
    assert selection["n_fits"] < len(inner) + len(outer)
    saved = json.loads((ladder.directory("L10") / "selection.json").read_text(encoding="utf-8"))
    assert saved["n_fits"] == selection["n_fits"]
    assert tune.fit_budget("L10", recorded=True)[0] == selection["n_fits"]
