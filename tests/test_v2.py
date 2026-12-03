"""V2 contracts and planted-signal generalisation through the actual nested selector."""

from copy import deepcopy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from aif import experiment, final_test, final_v2, ladder, manifest, schedule, train, tune
from aif.data import Dataset, Standardizer, build_calendar, build_dataset, momentum, volatility
from aif.models import LinearScore


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setenv("AIF_PROTOCOL", "v2")
    monkeypatch.delenv("AIF_DRY_CHAIN", raising=False)
    return ladder.protocol()


def test_crn_exact_zero_fraction_updates_and_cells(v2):
    draws = [tune.sample_configs(ladder.step_config(step), v2) for step in ("L1", "L2", "L6", "L7")]
    keys = ("lr", "l2", "updates")
    assert all([tuple(c[k] for k in keys) for c in d] == [tuple(c[k] for k in keys) for c in draws[0]]
               for d in draws[1:])
    assert sum(c["l2"] == 0 for c in draws[0]) == 10
    assert {c["updates"] for c in draws[0]} == {100, 300, 1000}
    assert all(.001 <= c["lr"] <= .02 and (c["l2"] == 0 or 1e-6 <= c["l2"] <= .01) for c in draws[0])
    from collections import Counter
    counts = Counter(tuple(c[k] for k in ("width", "depth", "activation", "dropout")) for c in draws[2])
    assert len(counts) == 8 and sorted(counts.values()) == [6] * 6 + [7] * 2
    assert tune.sample_configs(ladder.step_config("L6"), v2, 2) == draws[2][:2]


def test_schedule_is_fixed_and_validation_cannot_change_model(v2):
    rng = np.random.default_rng(12)
    x = torch.tensor(rng.normal(size=(60, 8, 1)), dtype=torch.float64)
    growth = 1 + .003 * x[..., 0]
    mask = torch.ones_like(growth, dtype=torch.bool)
    batch = x, growth, mask
    a, b = LinearScore(1), LinearScore(1)
    fa = schedule.fit(a, batch, val=batch, lr=.01, l2=.001, updates=7, fee=.0005, gamma=3)
    fb = schedule.fit(b, batch, val=(x, 2 - growth, mask), lr=.01, l2=.001, updates=7, fee=.0005, gamma=3)
    assert fa.stopped_update == fb.stopped_update == 7
    assert torch.equal(a.linear.weight, b.linear.weight)
    assert fa.history.iloc[0].lr == pytest.approx(.01)
    assert fa.history.iloc[-2].lr == pytest.approx(.0005)
    # An independent Adam loop verifies coupled L2 and exact final-iterate semantics.
    reference = LinearScore(1).requires_grad_(True)
    opt = torch.optim.Adam(reference.parameters(), lr=.01, weight_decay=0)
    for rate in fa.history.lr.iloc[:-1]:
        loss = train._loss(reference, batch, 3, .0005, 1) + .001 * reference.linear.weight.square().sum()
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal(a.linear.weight, reference.linear.weight)


def test_skip_and_scaling_definition_and_causality(v2):
    dates = pd.bdate_range("2000-01-01", "2003-12-31")
    rng = np.random.default_rng(1)
    daily = pd.DataFrame(rng.normal(.0001, .01, (len(dates), 3)), index=dates)
    calendar = build_calendar(dates)
    features = dict(momentum=[4, 12, 26, 52], skip_weeks=4, vol_scaled=True,
                    volatility_floor=1e-4, volatility_window=26)
    ds = build_dataset(daily, calendar, features)
    assert len(ds.feature_names) == 3
    assert not any(name.startswith("momentum_4_") for name in ds.feature_names)
    i = 100
    period = calendar.signal.iloc[i].to_period("W-SUN")
    expected = daily.loc[(period - 51).start_time:(period - 4).end_time].add(1).prod().to_numpy() - 1
    assert np.allclose(momentum(daily, calendar, 52, 4)[i], expected)
    assert np.allclose(ds.X[i, :, -1], expected / np.maximum(volatility(daily, calendar, 26)[i], 1e-4))
    changed = daily.copy()
    changed.loc[calendar.execution.iloc[i]:] = .5
    assert np.array_equal(ds.X[i], build_dataset(changed, calendar, features).X[i])
    with pytest.raises(ValueError, match="floor"):
        build_dataset(daily, calendar, dict(features, volatility_floor=0))


def test_loader_refuses_future_without_t26_opt_in(v2):
    from aif.data import load_daily
    p = deepcopy(v2)
    p["data"]["test_end"] = "2026-09-30"
    with pytest.raises(ValueError, match="T26"):
        load_daily(final=True, protocol=p, root="nonexistent")


def _synthetic_root(tmp_path, monkeypatch, kind):
    source = ladder.ROOT
    shutil.copytree(source / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(source / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    p = ladder.protocol()
    p["folds"]["validation_blocks"] = [[2006, 2008], [2009, 2011]]
    p["data"]["development_end"] = "2011-12-31"
    p["tuning"].update(n_configs=4, shortlist=2, stage1_seeds=[0, 1], stage2_seeds=[0, 1, 2])
    p["tuning"]["common_search"].update(lr={"dist": "choice", "values": [.01, .02]},
                                        l2={"dist": "choice", "values": [0., 1e-6]},
                                        updates={"dist": "choice", "values": [100, 300]})
    path = tmp_path / "configs/iter2/protocol.yaml"
    path.write_text(yaml.safe_dump(p, sort_keys=False), encoding="utf-8")
    cfg = ladder.step_config("L1")
    cfg["spec"]["model.kind"] = kind
    if kind == "mlp":
        cfg["search"].update({k: {"dist": "choice", "values": [v]} for k, v in
                              dict(width=4, depth=1, activation="tanh", dropout=0.).items()})
    (tmp_path / "configs/iter2/L1.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    calendar = build_calendar(pd.bdate_range("1994-11-01", "2011-12-31"))
    rng = np.random.default_rng(483)
    x = rng.normal(size=(len(calendar), 49, 1))
    # Signal is known at the signal close; independently generated holding returns follow it.
    growth = 1 + .003 * x[..., 0] + rng.normal(0, .002, x.shape[:2]) + rng.normal(0, .005, (len(x), 1))
    ds = Dataset(calendar, x, growth, np.ones(x.shape[:2], bool), ("planted_signal",))
    monkeypatch.setattr(tune, "_dataset", lambda *args: ds)
    monkeypatch.setattr(tune, "_daily", lambda *args: (None, calendar))
    # No real daily observations or final periods enter this test.
    return p, ds


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_planted_signal_nested_generalisation(tmp_path, monkeypatch, v2, kind):
    p, ds = _synthetic_root(tmp_path, monkeypatch, kind)
    baseline = tune.run_step("L0", workers=1)
    ladder.decide("L0")
    selected = tune.run_step("L1", workers=1)
    ladder.decide("L1")
    edges = np.array(selected["fold_val_ce"]) - baseline["fold_val_ce"]
    assert (edges > .001).all(), edges
    rows = pd.read_csv(tmp_path / "results_iter2/trials.csv", dtype={"block": str})
    for f in range(2):
        config = selected["configs"][str(f)]
        assert selected["updates"][str(f)] == config["updates"]
        # Independent reconstruction of allowed-block ranking, including stage-2 seeds.
        candidates = {row.config_id: json.loads(row.config_json) for row in rows[rows.part == "inner"].itertuples()}
        seeds = [0] if kind == "linear" else [0, 1, 2]
        complete = [c for c in candidates.values() if all(
            ((rows.part == "inner") & (rows.config_id == c["config_id"]) & (rows.seed == s)
             & (rows.block == str(b))).any() for b in range(f + 1) for s in seeds)]
        def score(c):
            return np.mean([np.mean([rows.loc[(rows.part == "inner") & (rows.config_id == c["config_id"])
                                              & (rows.seed == s) & (rows.block == str(b)), "ce"].item()
                                     for s in seeds]) for b in range(f + 1)])
        assert tune.rank(complete, score)[0] == config
        for seed in seeds:
            saved = np.load(ladder.directory("L1") / "raw/winners" / f"fold{f}_s{seed}.npz")
            scaler = Standardizer()
            scaler.mean, scaler.std = saved["scaler_mean"], saved["scaler_std"]
            model = tune._model(selected["spec"], config, 1, seed)
            model.load_state_dict({key.removeprefix("state."): torch.from_numpy(saved[key]) for key in saved.files
                                   if key.startswith("state.")})
            # MLP has no single beta: its effective derivative must be positive on held-out inputs.
            probe = torch.tensor([[[-.5], [.5]]], dtype=torch.float64)
            slope = float((model(probe)[0, 1] - model(probe)[0, 0]).detach())
            assert slope > 0
            if kind == "linear":
                assert model.linear.weight.item() > 0
            series_path = tune._series_path(ladder.directory("L1"), "outer", config["config_id"], seed, f)
            with np.load(series_path) as series:
                assert {"gross", "net", "turnover", "target_weights", "executed_weights", "dates"} <= set(series.files)
                from aif.backtest import run_backtest
                replay = run_backtest(series["target_weights"], series["growth"], mask=series["mask"], fee=.0005)
                assert np.array_equal(replay.net, series["net"])
    print(f"planted {kind}: outer edges bp/year={list(np.round(edges * 1e4, 3))}")
    if kind == "linear":
        from aif.v2_reporting import champion_report
        monkeypatch.setattr(ladder, "final_champion", lambda: ("L1", selected["spec"]))
        champion_report(workers=1)
        coefficients = pd.read_csv(ladder.results_root() / "champion_coefficients.csv")
        assert set(coefficients.fold) == {"0", "1", "T"}
        assert coefficients.beta.gt(0).all()
        robustness = pd.read_csv(ladder.results_root() / "start_year_robustness.csv")
        assert set(robustness.start_year) == {1975, 1985, 1996}
        assert robustness.report_only.all()
    path = ladder.directory("L1") / "selection.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ladder.LadderError, match="differs"):
        ladder.selection("L1")


def test_v2_namespace_and_dryrun_isolation(v2, monkeypatch):
    assert ladder.results_root().name == "results_iter2"
    assert manifest.path() == ladder.ROOT / "results_iter2/manifest.json"
    monkeypatch.setenv("AIF_DRY_CHAIN", "1")
    assert ladder.directory("L1") == ladder.ROOT / "results_iter2/dryrun/L1"
    assert ladder.protocol()["tuning"]["common_search"]["updates"]["values"] == [3, 8]
    assert v2["tuning"]["common_search"]["updates"]["values"] == [100, 300, 1000]


def test_v2_real_fold_geometry(v2, calendar):
    from aif.folds import make_folds, development_fold
    first = make_folds(calendar, v2)[0]
    assert (len(first.train_idx), len(first.inner_train_idx), len(first.inner_idx)) == (517, 357, 156)
    assert len(development_fold(calendar, v2).inner_idx) == 156


def test_final_confirmations_refuse_before_loading(v2, monkeypatch):
    monkeypatch.setattr(final_v2, "load_daily", lambda **kwargs: pytest.fail("unexpected data load"))
    for target in ("T", "T26"):
        with pytest.raises(ValueError, match="confirmation"):
            final_v2.run(target, confirm="RUN FINAL TEST")
    assert final_v2.evaluation_protocol("T")["data"]["test_end"] == "2025-12-31"
    p = final_v2.evaluation_protocol("T26")
    assert p["data"]["development_end"] == "2025-12-31"
    assert p["data"]["test_end"] == "2026-09-30"
    assert p["evaluation"]["bootstrap"]["expected_block_weeks"] == 4


@pytest.mark.parametrize("target", ["T", "T26"])
def test_final_v2_synthetic_artifacts_and_own_lock(tmp_path, monkeypatch, v2, target):
    """Fake historical observations only; exercise persistence and lock ordering, never real holdouts."""
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    p = deepcopy(v2)
    p["data"].update(development_end="2000-12-31", test_start="2001-01-01", test_end="2001-09-30")
    p["evaluation"]["cost_grid_bp"] = [0, 5]
    p["evaluation"]["bootstrap"]["n_resamples"] = 20
    monkeypatch.setattr(ladder, "protocol", lambda: deepcopy(p))
    monkeypatch.setattr(final_v2, "evaluation_protocol", lambda t: deepcopy(p))
    rng = np.random.default_rng(44)
    dates = pd.bdate_range("1994-11-01", "2001-09-30")
    fake = pd.DataFrame(rng.normal(.0002, .008, (len(dates), 4)), index=dates)
    cfg = dict(lr=.01, l2=1e-6, updates=3, momentum_lookback_weeks=26, config_id="synthetic")
    spec = yaml.safe_load((tune.CODE_ROOT / "configs/iter2/L1.yaml").read_text(encoding="utf-8"))["spec"]
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L1", spec))
    monkeypatch.setattr(ladder, "selection", lambda step: dict(configs={"T": cfg}, updates={"T": 3}))
    monkeypatch.setattr(final_test, "identity", lambda *args: dict(champion_step="L1", manifest_id="synthetic"))
    loads = []
    def load(**kwargs):
        loads.append(kwargs)
        return fake
    monkeypatch.setattr(final_v2, "load_daily", load)
    assert len(build_calendar(fake.index).loc[lambda c: c.execution.between("2001-01-01", "2001-09-30")
                                             & c["next execution"].between("2001-01-01", "2001-09-30")]) == 38
    summary = final_v2.run(target, confirm=final_v2.CONFIRMATIONS[target])
    assert loads[0]["final"] is True
    assert all(r["label"] == final_v2.LABELS[target] and r["weeks"] == 38 for r in summary)
    out = ladder.directory("final" if target == "T" else "final_T26")
    record = json.loads((out / "LOCK").read_text(encoding="utf-8"))
    assert record["status"] == "done" and record["test_metrics_computed"]
    assert record["target"] == target
    for name in ("summary", "bootstrap", "cost_table", "coefficients"):
        assert pd.read_csv(out / f"{name}.csv").label.eq(final_v2.LABELS[target]).all()
    with np.load(out / "raw/models/bp5_s0.npz") as saved:
        assert "state.linear.weight" in saved.files
        assert json.loads(str(saved["meta"]))["config"] == cfg
    assert (out / "final.png").is_file()
    assert not ladder.directory("final_T26" if target == "T" else "final").exists()
    with pytest.raises(RuntimeError, match="locked"):
        final_v2.run(target, confirm=final_v2.CONFIRMATIONS[target])
    assert len(loads) == 1
