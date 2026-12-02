import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aif import final_test, ladder, manifest, metrics, train, tune
from aif.data import Dataset, build_calendar
from aif.folds import development_fold, make_folds
from test_tune import toy_project


def test_final_gate(monkeypatch):
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded holdout"))
    with pytest.raises(RuntimeError, match="--final"):
        final_test.run_final(final=False)


def test_existing_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded holdout"))
    out = tmp_path / "results/final"
    assert not out.exists()
    out.mkdir(parents=True)
    lock = out / "LOCK"
    lock.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="locked"):
        final_test.run_final(final=True)
    assert lock.read_bytes() == b"previous"
    assert list(out.iterdir()) == [lock]


def test_cli_test_requires_opt_in():
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run([sys.executable, str(root / "run.py"), "--step", "T"], cwd=root,
                             text=True, capture_output=True)
    assert process.returncode != 0
    assert "requires --final" in process.stderr


def test_paired_stationary_bootstrap():
    rng = np.random.default_rng(2)
    net = rng.normal(0, .01, 120)
    params = dict(gamma=3, expected_block_weeks=13, n_resamples=300, seed=22)
    equal = final_test.stationary_bootstrap(net, net, **params)
    assert equal == dict(mean=0., lower_90=0., upper_90=0., share_nonpositive=1.)
    result = final_test.stationary_bootstrap(net + .001, net, **params)
    assert result == final_test.stationary_bootstrap(net + .001, net, **params)
    assert result["lower_90"] == pytest.approx(.052)
    assert result["upper_90"] == pytest.approx(.052)


def _tiny_final(tmp_path, monkeypatch):
    """A toy project with a synthetic MLP champion "L7" whose selection.json is written under the toy root.

    Every outer fold and T have their own configuration (alpha, rebalancing, lr) and number of updates, so a
    test can tell which entry the final test or the rehearsal used. Returns (p, daily, spec).
    """
    p, daily = toy_project(tmp_path, monkeypatch)
    p["tuning"]["stage2_seeds"] = [0, 1]
    p["evaluation"]["bootstrap"]["n_resamples"] = 8
    p["evaluation"]["cost_grid_bp"] = [p["objective"]["kappa_bp"], 10]
    spec = dict(ladder.step_config("L1")["spec"])
    spec.update({"model.kind": "mlp", "strategy.alpha": "tuned", "strategy.rebalance_weeks": "tuned",
                 "strategy.ensemble": 5})
    base = {**tune.sample_configs(ladder.step_config("L1"), p, 1)[0], "momentum_lookback_weeks": 12,
            "width": 3, "depth": 1, "dropout": 0., "activation": "tanh"}
    n = len(p["folds"]["validation_blocks"])
    configs = {str(i): {**base, "alpha": .1 + .05 * i, "rebalance_weeks": 3 + i, "lr": .01 + .005 * i}
               for i in range(n)}
    configs["T"] = {**base, "alpha": .35, "rebalance_weeks": 2, "lr": .03}
    updates = {**{str(i): 3 + i for i in range(n)}, "T": 5}
    selected = dict(step="L7", spec=spec, configs=configs, updates=updates, config=configs["T"],
                    seeds=p["tuning"]["stage2_seeds"])
    path = ladder.directory("L7") / "selection.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(ladder, "selection", lambda step, dry_run=False, **kw: selected)
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    return p, daily, spec


def test_final_costs_boundary_and_fixed_updates(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    selected = ladder.selection("L7")
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    out = ladder.directory("final")
    loads = []
    def load(**kw):
        assert kw["final"] is True and not (out / "LOCK").exists()  # the preflight loads the data before the LOCK
        loads.append(kw)
        return daily
    monkeypatch.setattr(final_test, "load_daily", load)
    monkeypatch.setattr(train, "fit", lambda *a, **k: pytest.fail("early-stopping fit in the final test"))
    fitted = []
    fit_fixed = train.fit_fixed
    def spy(model, batch, **kw):
        records = fit_fixed(model, batch, **kw)
        fitted.append((kw["updates"], len(records), kw["lr"], kw["weight_decay"], kw["seed"], kw["fee"], kw["k"]))
        return records
    monkeypatch.setattr(train, "fit_fixed", spy)
    calendar = build_calendar(daily.index)
    expected = development_fold(calendar, p, tune._start(spec, selected["configs"]["T"], p))
    original = final_test._train_seed
    seen = []
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        assert dev.weeks["next execution"].max() < pd.Timestamp(p["data"]["test_start"]) - pd.Timedelta(weeks=4)
        assert dev.weeks.equals(calendar.iloc[expected.train_idx])  # the development window of T, no test rows
        assert updates == selected["updates"]["T"] and config == selected["configs"]["T"]
        seen.append((fee, seed))
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    summary_rows = final_test.run_final(True)
    assert len(loads) == 1
    assert len(seen) == len(set(seen))
    assert set(seen) == {(bp / 10000, s) for bp in p["evaluation"]["cost_grid_bp"]
                         for s in p["tuning"]["stage2_seeds"]}
    # Exactly U_T steps per fit (no early stopping), with the configuration of T and the fee of the cost level.
    assert len(fitted) == len(seen)
    assert {(u, n, lr, wd, k) for u, n, lr, wd, _, _, k in fitted} == {
        (5, 5, selected["configs"]["T"]["lr"], selected["configs"]["T"]["weight_decay"], 2)}
    assert set(x.name for x in out.iterdir()) == {"summary.csv", "cost_table.csv", "bootstrap.csv", "final.png", "LOCK"}
    cost = pd.read_csv(out / "cost_table.csv").set_index("kappa_bp")
    summary = pd.read_csv(out / "summary.csv").set_index("policy")
    boot = pd.read_csv(out / "bootstrap.csv").iloc[0]
    assert list(summary.index) == ["champion", "1/N", "momentum_top_tercile (report only)"]
    assert [r["policy"] for r in summary_rows] == list(summary.index)
    assert {"1/N", "momentum_top_tercile", "frozen", "retrained"} <= set(cost.columns)
    assert list(cost.index) == p["evaluation"]["cost_grid_bp"]
    assert cost["momentum_top_tercile"].notna().all()
    assert cost.loc[5, "momentum_top_tercile"] == pytest.approx(summary.loc["momentum_top_tercile (report only)", "annual_ce"])
    assert cost.loc[5, "1/N"] == pytest.approx(summary.loc["1/N", "annual_ce"])
    assert boot.ce_difference_5bp == pytest.approx(summary.loc["champion", "annual_ce"] - summary.loc["1/N", "annual_ce"])
    assert boot.verdict == final_test.interpret(boot.ce_difference_5bp, boot.share_nonpositive, .05)
    assert cost.loc[5, "frozen"] == pytest.approx(cost.loc[5, "retrained"])
    assert cost.loc[5, "frozen"] == pytest.approx(summary.loc["champion", "annual_ce"])
    assert summary.weeks.nunique() == 1 and summary.weeks.iloc[0] > 0
    lock = json.loads((out / "LOCK").read_text(encoding="utf-8"))
    assert lock["champion_step"] == "L7" and lock["status"] == "done"
    assert lock["test_metrics_computed"] is True and lock["attempts"] == 1 and lock["resumed_at"] == []
    assert lock["git_dirty"] in (True, False, "unknown")
    with pytest.raises(RuntimeError, match="locked.*done"):
        final_test.run_final(True)
    assert len(loads) == 1


def test_lock_records_the_identity_it_was_written_for(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    final_test.run_final(True)
    lock = json.loads((ladder.directory("final") / "LOCK").read_text(encoding="utf-8"))
    expected = final_test.identity("L7", spec)
    assert {k: lock[k] for k in expected} == expected
    assert lock["champion_step"] == "L7" and len(lock["spec_hash"]) == 64
    assert lock["selection_sha256"] == ladder.selection_sha256("L7")
    assert lock["manifest_id"] == manifest.current()["manifest_id"]
    assert set(expected) == {"champion_step", "spec_hash", "selection_sha256", "manifest_id"}


def test_cli_rehearsal_uses_last_fold_and_no_test_rows(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    selected = ladder.selection("L7")
    last = str(len(p["folds"]["validation_blocks"]) - 1)
    assert selected["configs"][last] != selected["configs"]["T"] and selected["updates"][last] != selected["updates"]["T"]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import run
    config = selected["configs"][last]
    dev_daily = daily.loc[:p["data"]["development_end"]]
    calendar = build_calendar(dev_daily.index)
    split = make_folds(calendar, p, train_start=tune._start(spec, config, p))[-1]
    loads = []
    def load(**kw):
        assert kw["final"] is False  # the holdout is never opened
        loads.append(kw)
        return dev_daily
    monkeypatch.setattr(final_test, "load_daily", load)
    monkeypatch.setattr(manifest, "require_clean", lambda: pytest.fail("a rehearsal is not gated"))
    monkeypatch.setattr(manifest, "check", lambda: pytest.fail("a rehearsal writes no manifest"))
    original = tune._jobs
    fees = []
    def checked(fn, jobs, workers):
        assert workers == 2 and list(jobs) == [0, 1] and fn is final_test._train_seed
        for seed, args in jobs.items():
            job_spec, job_config, _, development, updates, job_seed, fee, _ = args
            assert development.weeks.equals(calendar.iloc[split.train_idx])
            assert updates == selected["updates"][last] and job_config == config and seed == job_seed
            assert tune._strategy(job_spec, job_config) == (config["rebalance_weeks"], config["alpha"])
        fees.append(fee)
        yield from original(fn, jobs, workers)
    monkeypatch.setattr(tune, "_jobs", checked)
    executions = []
    execute = tune.Policy.execute
    def observe(policy, *args, **kwargs):
        assert policy.data.weeks.equals(calendar.iloc[split.val_idx])
        assert policy.data.weeks["next execution"].max() <= pd.Timestamp(p["data"]["development_end"])
        executions.append((policy.k, policy.alpha))
        return execute(policy, *args, **kwargs)
    monkeypatch.setattr(tune.Policy, "execute", observe)
    assert run.main(["--step", "T", "--rehearse", "--workers", "2"]) == 0
    assert len(loads) == 1 and fees == [.0005, .001]
    # One ensemble per frozen/retrained cost evaluation at the last fold's k and alpha.
    assert executions.count((config["rebalance_weeks"], config["alpha"])) == 3
    out = ladder.directory("final", True)
    assert {f.name for f in out.iterdir()} == {"summary.csv", "cost_table.csv", "bootstrap.csv", "final.png"}
    summary = pd.read_csv(out / "summary.csv")
    assert summary.weeks.eq(len(split.val_idx)).all()
    assert list(summary.policy) == ["champion", "1/N", "momentum_top_tercile (report only)"]
    assert not ladder.directory("final").exists()


@pytest.mark.parametrize("failure", ["plot", "publish"])
def test_interrupted_final_keeps_started_lock(tmp_path, monkeypatch, failure):
    _, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kwargs: daily)
    out = ladder.directory("final")
    names = {"summary.csv", "cost_table.csv", "bootstrap.csv", "final.png"}
    if failure == "plot":
        from matplotlib.figure import Figure
        def fail(*args, **kwargs):
            raise OSError("interrupted plot")
        monkeypatch.setattr(Figure, "savefig", fail)
    else:
        replace = final_test.os.replace
        def fail(src, dest):
            if dest == out / "cost_table.csv":
                assert all((out / (n + ".tmp")).is_file() for n in names)
            if dest == out / "bootstrap.csv":
                raise OSError("interrupted publication")
            replace(src, dest)
        monkeypatch.setattr(final_test.os, "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        final_test.run_final(True)
    record = json.loads((out / "LOCK").read_text(encoding="utf-8"))
    assert record["status"] == "started" and record["test_metrics_computed"] is True
    published = {n for n in names if (out / n).exists()}
    assert published == (set() if failure == "plot" else {"cost_table.csv"})
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("reopened final data"))
    with pytest.raises(RuntimeError, match=r"started.*LOCK is final.*dated entry.*DECISIONS.md.*deleting results/final/"):
        final_test.run_final(True)
    with pytest.raises(RuntimeError, match="LOCK is final"):
        final_test.run_final(True, resume=True)


def test_rehearsal_arguments_and_champion_gate(monkeypatch):
    monkeypatch.syspath_prepend(str(ladder.ROOT))
    import run
    for argv in (["--step", "L1"], ["--step", "T", "--final"], ["--step", "T", "--dry-run"]):
        with pytest.raises(SystemExit) as err:
            run.main([*argv, "--rehearse"])
        assert err.value.code == 2
    monkeypatch.setattr(ladder, "current_champion", lambda: (None, {}))
    monkeypatch.setattr(final_test, "load_daily", lambda **kwargs: pytest.fail("loaded without a champion"))
    with pytest.raises(final_test.PreflightError, match="decided model champion") as error:
        final_test.run_final(False, rehearse=True)
    assert isinstance(error.value.__cause__, ladder.LadderError)
    with pytest.raises(ValueError, match="mutually exclusive"):
        final_test.run_final(True, rehearse=True)


def _synthetic(n=16):
    rng = np.random.default_rng(24)
    x = rng.normal(size=(n, 3, 1))
    growth = 1 + x[:, :, 0] * .01
    mask = np.ones(growth.shape, dtype=bool)
    return x, mask, Dataset(pd.DataFrame(index=range(n)), x, growth, mask, ("momentum",))


def test_final_worker_trains_directly_on_synthetic_data():
    spec = ladder.step_config("L1")["spec"]
    x, mask, ds = _synthetic()
    config = {"lr": .02, "weight_decay": .01}
    model = final_test._train_seed(spec, config, x, ds, 2, 0, .0005, 3.)
    weights = train.predict_weights(model, x, mask)
    assert weights.dtype == np.float64 and np.std(weights, axis=1).max() > 0.


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_train_seed_takes_exactly_the_prescribed_updates(monkeypatch, kind):
    """_train_seed = fit_fixed with `updates` AdamW steps (no early stopping, no evaluation data)."""
    spec = {**ladder.step_config("L1")["spec"], "model.kind": kind}
    x, mask, ds = _synthetic()
    config = {"lr": .02, "weight_decay": .01, "width": 3, "depth": 1, "dropout": 0., "activation": "tanh"}
    monkeypatch.setattr(train, "fit", lambda *a, **k: pytest.fail("early stopping used"))
    states = []
    for updates in (0, 1, 4):
        model = final_test._train_seed(spec, config, x, ds, updates, 3, .0005, 3.)
        reference = tune._model(spec, config, x.shape[-1], 3)
        records = train.fit_fixed(reference, tune._batch(x, ds), lr=.02, weight_decay=.01, updates=updates,
                                  gamma=3., fee=.0005, k=1, seed=3)
        assert len(records) == updates
        for name, value in reference.state_dict().items():
            np.testing.assert_array_equal(model.state_dict()[name].numpy(), value.numpy())
        states.append(model.state_dict())
    weights = train.predict_weights(final_test._train_seed(spec, config, x, ds, 0, 3, .0005, 3.), x, mask)
    np.testing.assert_allclose(weights, 1 / 3)  # zero updates: the 1/N policy
    changed = [any(not np.array_equal(a[k].numpy(), b[k].numpy()) for k in a) for a, b in zip(states, states[1:])]
    assert changed == [True, True]  # more steps, a different model


def test_final_respects_start_year_and_warmup(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    selected = ladder.selection("L7")
    spec = {**spec, "data.start_year": "tuned"}
    selected["configs"]["T"] = {**selected["configs"]["T"], "train_start_year": 1997}
    selected["spec"] = spec
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    config = selected["configs"]["T"]
    starts, firsts = [], []
    def load(**kw):
        starts.append(kw["start"])
        return daily
    monkeypatch.setattr(final_test, "load_daily", load)
    original = final_test._train_seed
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        firsts.append(dev.weeks["execution"].min())
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    final_test.run_final(True)
    assert starts == [tune._warmup(spec, config, p)] and starts[0] < "1997-01-01"
    assert min(firsts) >= pd.Timestamp("1997-01-01")


@pytest.mark.parametrize("difference,share,verdict", [
    (.01, .049, "statistically supported edge"),
    (.01, .05, "suggestive but inconclusive"),
    (.01, .6, "suggestive but inconclusive"),
    (0., .01, "no out-of-sample edge"),
    (-.02, .001, "no out-of-sample edge"),
])
def test_final_test_interpretation_rule(difference, share, verdict):
    assert final_test.interpret(difference, share, .05) == verdict


def test_final_on_a_real_selection_json(tmp_path, monkeypatch):
    """The keys the final test reads (configs, updates) are the ones tune.run_step writes."""
    p, daily = toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    selected = tune.run_step("L1", workers=1)
    spec = selected["spec"]
    assert {"0", "T"} <= set(selected["configs"]) and set(selected["updates"]) == set(selected["configs"])
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L1", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    used = []
    original = final_test._train_seed
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        used.append((config, updates))
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    final_test.run_final(True)
    assert {(json.dumps(c, sort_keys=True), u) for c, u in used} == {
        (json.dumps(selected["configs"]["T"], sort_keys=True), int(selected["updates"]["T"]))}
    lock = json.loads((ladder.directory("final") / "LOCK").read_text(encoding="utf-8"))
    assert lock["selection_sha256"] == ladder.selection_sha256("L1")


# ---- Review round 1 --------------------------------------------------------------------------------


def test_final_with_zero_updates_is_exactly_one_over_n(tmp_path, monkeypatch):
    """R01: U_T = 0 -> the champion series is the weekly 1/N series (k = 1, alpha = 1), and nothing is trained."""
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    selected = ladder.selection("L7")
    selected["updates"]["T"] = 0
    assert tune._strategy(spec, selected["configs"]["T"]) == (2, .35)  # tuned, so the old code would use these
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    monkeypatch.setattr(final_test, "_train_seed", lambda *a, **k: pytest.fail("a training job for U_T = 0"))
    monkeypatch.setattr(train, "fit_fixed", lambda *a, **k: pytest.fail("a training job for U_T = 0"))
    monkeypatch.setattr(train, "fit", lambda *a, **k: pytest.fail("a training job for U_T = 0"))
    ctx = final_test.preflight(True)
    assert (ctx["k"], ctx["alpha"], ctx["updates"]) == (1, 1., 0)
    seen = []
    bootstrap = final_test.stationary_bootstrap
    def spy(champion, benchmark, **kw):
        seen.append((np.array(champion), np.array(benchmark)))
        return bootstrap(champion, benchmark, **kw)
    monkeypatch.setattr(final_test, "stationary_bootstrap", spy)
    final_test.run_final(True)
    (net, base), = seen
    assert net.shape == (1, len(base))
    np.testing.assert_array_equal(net[0], base)  # the exact 1/N series, not a tuned-k, tuned-alpha variant
    out = ladder.directory("final")
    summary = pd.read_csv(out / "summary.csv").set_index("policy")
    cost = pd.read_csv(out / "cost_table.csv").set_index("kappa_bp")
    boot = pd.read_csv(out / "bootstrap.csv").iloc[0]
    pd.testing.assert_series_equal(summary.loc["champion"].drop("champion_step"),
                                   summary.loc["1/N"].drop("champion_step"), check_names=False)
    assert (cost["frozen"] == cost["1/N"]).all() and (cost["retrained"] == cost["1/N"]).all()
    assert (cost["frozen_turnover"] == cost["retrained_turnover"]).all()
    assert boot.ce_difference_5bp == 0. and boot.verdict == "no out-of-sample edge"


def test_rehearsal_with_zero_updates_is_one_over_n(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    last = str(len(p["folds"]["validation_blocks"]) - 1)
    ladder.selection("L7")["updates"][last] = 0
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily.loc[:p["data"]["development_end"]])
    monkeypatch.setattr(final_test, "_train_seed", lambda *a, **k: pytest.fail("a training job for U = 0"))
    ctx = final_test.preflight(False, rehearse=True)
    assert (ctx["k"], ctx["alpha"]) == (1, 1.)
    final_test.run_final(False, rehearse=True)
    summary = pd.read_csv(ladder.directory("final", True) / "summary.csv").set_index("policy")
    assert summary.loc["champion", "annual_ce"] == summary.loc["1/N", "annual_ce"]


def test_stationary_bootstrap_statistic_is_the_mean_of_the_seed_ces():
    """R03: the statistic is mean over seeds of CE minus the benchmark CE (a hand computation, mean != median)."""
    rng = np.random.default_rng(5)
    n, gamma, block, resamples, seed = 40, 3., 5, 6, 11
    series = np.array([rng.normal(m, .01, n) for m in (0., .001, .03)])
    base = rng.normal(.0005, .01, n)
    def ce(x):
        return 52 * (x.mean() - gamma / 2 * x.var(ddof=1))
    assert not np.isclose(np.mean([ce(s) for s in series]), np.median([ce(s) for s in series]), atol=1e-3)
    gen = np.random.default_rng(seed)  # the same draws as stationary_bootstrap: starts, then restarts
    starts = gen.integers(n, size=(resamples, n))
    restart = gen.random((resamples, n)) < 1 / block
    expected = []
    for r in range(resamples):
        index, current = [], 0
        for t in range(n):
            current = starts[r, t] if (t == 0 or restart[r, t]) else (current + 1) % n
            index.append(current)
        index = np.array(index)
        expected.append(np.mean([ce(s[index]) for s in series]) - ce(base[index]))
    expected = np.array(expected)
    got = final_test.stationary_bootstrap(series, base, gamma=gamma, expected_block_weeks=block,
                                          n_resamples=resamples, seed=seed)
    assert got["mean"] == pytest.approx(expected.mean(), rel=1e-9, abs=1e-12)
    assert got["lower_90"] == pytest.approx(np.quantile(expected, .05), rel=1e-9, abs=1e-12)
    assert got["upper_90"] == pytest.approx(np.quantile(expected, .95), rel=1e-9, abs=1e-12)
    assert got["share_nonpositive"] == pytest.approx(np.mean(expected <= 0))


def test_final_reports_the_mean_over_seeds(tmp_path, monkeypatch):
    """R03: summary annual_ce, the cost table (frozen, retrained, turnover) and the plot use the mean over seeds."""
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    p["tuning"]["stage2_seeds"] = [0, 1, 2]
    gamma = p["objective"]["gamma"]
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    spec["strategy.ensemble"] = 1  # one policy per seed: the median and the mean over seeds can differ
    executed, nets, labels = [], [], []
    execute = tune.Policy.execute
    def record(policy, fee, k=None):
        result = execute(policy, fee, k)
        executed.append((fee, result))
        return result
    monkeypatch.setattr(tune.Policy, "execute", record)
    bootstrap = final_test.stationary_bootstrap
    def spy(champion, benchmark, **kw):
        nets.append(np.array(champion))
        return bootstrap(champion, benchmark, **kw)
    monkeypatch.setattr(final_test, "stationary_bootstrap", spy)
    from matplotlib.axes import Axes
    plot = Axes.plot
    def label_spy(ax, *a, **kw):
        labels.append(kw.get("label"))
        return plot(ax, *a, **kw)
    monkeypatch.setattr(Axes, "plot", label_spy)
    final_test.run_final(True)
    (net,) = nets
    assert net.shape[0] == 3
    ces = [metrics.annual_ce(s, gamma) for s in net]
    assert abs(np.mean(ces) - np.median(ces)) > 1e-9  # the guard: the two statistics differ here
    out = ladder.directory("final")
    summary = pd.read_csv(out / "summary.csv").set_index("policy")
    cost = pd.read_csv(out / "cost_table.csv").set_index("kappa_bp")
    assert summary.loc["champion", "annual_ce"] == pytest.approx(np.mean(ces), rel=1e-9)
    assert cost.loc[5, "frozen"] == pytest.approx(np.mean(ces), rel=1e-9)
    assert cost.loc[5, "retrained"] == pytest.approx(np.mean(ces), rel=1e-9)
    first = [r for fee, r in executed if fee == .0005][:3]  # the frozen champion runs come first
    np.testing.assert_array_equal(np.array([r.net for r in first]), net)
    turnover = np.mean([r.turnover.mean() for r in first])
    assert cost.loc[5, "frozen_turnover"] == pytest.approx(turnover, rel=1e-9)
    assert summary.loc["champion", "mean_turnover"] == pytest.approx(turnover, rel=1e-9)
    at_10 = [r for fee, r in executed if fee == .001]
    frozen, retrained = at_10[:3], at_10[3:6]
    assert cost.loc[10, "frozen"] == pytest.approx(np.mean([metrics.annual_ce(r.net, gamma) for r in frozen]), rel=1e-9)
    assert cost.loc[10, "retrained"] == pytest.approx(np.mean([metrics.annual_ce(r.net, gamma) for r in retrained]), rel=1e-9)
    assert cost.loc[10, "frozen_turnover"] == pytest.approx(np.mean([r.turnover.mean() for r in frozen]), rel=1e-9)
    assert cost.loc[10, "retrained_turnover"] == pytest.approx(np.mean([r.turnover.mean() for r in retrained]), rel=1e-9)
    assert any("mean wealth over seeds" in (label or "") for label in labels)
    assert not any("median" in (label or "") for label in labels)


@pytest.mark.real_gate
def test_run_final_called_directly_refuses_a_dirty_tree_before_the_lock(tmp_path, monkeypatch):
    """R05: run_final(final=True) is gated by itself (not only by run.py)."""
    _, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("data opened on a dirty tree"))
    monkeypatch.setattr(tune, "git_stamp", lambda *a, **k: dict(git_commit="abc", git_dirty=True))
    monkeypatch.setattr(manifest, "check", lambda: pytest.fail("the manifest is checked after the clean-tree test"))
    for kwargs in ({}, {"resume": True}):
        with pytest.raises(manifest.DirtyTree, match="committed code"):
            final_test.run_final(True, **kwargs)
    assert not ladder.directory("final").exists()  # no LOCK, no probe file, no results/final at all


@pytest.mark.real_gate
def test_rehearsal_is_not_gated(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily.loc[:p["data"]["development_end"]])
    monkeypatch.setattr(tune, "git_stamp", lambda *a, **k: dict(git_commit="abc", git_dirty=True))
    monkeypatch.setattr(manifest, "gate", lambda: pytest.fail("a rehearsal is not gated"))
    final_test.run_final(False, rehearse=True)
    assert (ladder.directory("final", True) / "summary.csv").is_file()
    assert not ladder.directory("final").exists()


def test_estimate_checks_the_lock_identity_before_any_fit(tmp_path, monkeypatch):
    """R09: estimate("T", resume_final=True) refuses a LOCK written for another champion before inner_fit runs."""
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: pytest.fail("a fit before the LOCK identity check"))
    lock = ladder.directory("final") / "LOCK"
    lock.parent.mkdir(parents=True)
    record = dict(status="started", test_metrics_computed=False, attempts=1, resumed_at=[],
                  **final_test.identity("L7", spec))
    record["champion_step"] = "L6"
    record["selection_sha256"] = "0" * 64
    lock.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"LOCK is final.*differs: champion_step, selection_sha256"):
        tune.estimate("T", 1, resume_final=True)
    # Control: the same LOCK for this champion is accepted and the fits are then measured.
    record.update(final_test.identity("L7", spec))
    lock.write_text(json.dumps(record), encoding="utf-8")
    calls = []
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: calls.append(a))
    estimate = tune.estimate("T", 1, resume_final=True)
    assert len(calls) == 3 and estimate["fits_remaining"] == 4  # 2 cost levels x 2 seeds


def _linear_champion(tmp_path, monkeypatch):
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    spec.update({"model.kind": "linear", "strategy.ensemble": 1})  # the same dict as selection["spec"]
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    return p, daily, spec


def test_final_with_a_linear_champion_trains_seed_zero_only(tmp_path, monkeypatch):
    """R15: a linear fit does not depend on the seed: preflight seeds == [0], one training job per cost level."""
    p, daily, spec = _linear_champion(tmp_path, monkeypatch)
    assert len(p["tuning"]["stage2_seeds"]) == 2
    assert final_test.preflight(True)["seeds"] == [0]
    jobs = []
    original = final_test._train_seed
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        jobs.append((seed, fee))
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    final_test.run_final(True)
    assert sorted(jobs) == [(0, .0005), (0, .001)]
    summary = pd.read_csv(ladder.directory("final") / "summary.csv")
    assert list(summary.policy)[0] == "champion"


def test_rehearsal_with_a_linear_champion_trains_seed_zero_only(tmp_path, monkeypatch):
    p, daily, spec = _linear_champion(tmp_path, monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily.loc[:p["data"]["development_end"]])
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    assert final_test.preflight(False, rehearse=True)["seeds"] == [0]
    jobs = []
    original = final_test._train_seed
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        jobs.append(seed)
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    final_test.run_final(False, rehearse=True)
    assert jobs == [0, 0]  # one job at each of the two cost levels


# ---- Review round 2 --------------------------------------------------------------------------------


def test_estimate_t_with_a_linear_champion_times_seed_zero_only(tmp_path, monkeypatch):
    """C5: a linear champion trains seed 0 only: fits = cost levels x 1."""
    p, daily, spec = _linear_champion(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: calls.append(a))
    assert len(p["tuning"]["stage2_seeds"]) == 2
    for rehearse in (False, True):
        calls.clear()
        monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
        estimate = tune.estimate("T", 1, rehearse=rehearse)
        assert estimate["fits_remaining"] == estimate["selection_fits_remaining"] == 2  # 2 cost levels x 1 seed
        assert len(calls) == 3
    # control: an MLP champion trains every seed
    spec.update({"model.kind": "mlp", "strategy.ensemble": 5})
    assert tune.estimate("T", 1)["fits_remaining"] == 4


def test_estimate_t_with_zero_updates_has_no_fits_and_no_timing(tmp_path, monkeypatch):
    """C5: U = 0 for the target -> 0 selection fits, and inner_fit is never called."""
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: pytest.fail("a timing fit although nothing is trained"))
    updates = ladder.selection("L7")["updates"]
    updates["T"] = 0
    estimate = tune.estimate("T", 1)
    assert estimate["fits_remaining"] == estimate["selection_fits_remaining"] == 0
    assert estimate["seconds_per_fit"] == 0 and estimate["estimated_wall_seconds"] == 0
    # the rehearsal looks at the last fold, not at T: U_T = 0 does not matter, U_last = 0 does
    calls = []
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    assert tune.estimate("T", 1, rehearse=True)["fits_remaining"] == 4 and len(calls) == 3
    updates[str(len(p["folds"]["validation_blocks"]) - 1)] = 0
    calls.clear()
    assert tune.estimate("T", 1, rehearse=True)["fits_remaining"] == 0 and not calls


def test_estimate_rehearsal_uses_the_last_fold_config_and_updates(tmp_path, monkeypatch):
    """C5: rehearse -> target = last outer fold; the timing fit gets that fold's configuration, not T's."""
    p, daily, spec = _tiny_final(tmp_path, monkeypatch)
    selected = ladder.selection("L7")
    last = str(len(p["folds"]["validation_blocks"]) - 1)
    assert selected["configs"][last] != selected["configs"]["T"]
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    seen = []
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: seen.append(a))
    tune.estimate("T", 1, rehearse=True)
    assert len(seen) == 3 and all(a[1] == selected["configs"][last] for a in seen)
    seen.clear()
    tune.estimate("T", 1)                                                   # control: the final test times T
    assert len(seen) == 3 and all(a[1] == selected["configs"]["T"] for a in seen)
    # the rehearsal's U is the last fold's: zero there means no fits although U_T > 0
    selected["updates"][last] = 0
    assert selected["updates"]["T"] > 0
    assert tune.estimate("T", 1, rehearse=True)["fits_remaining"] == 0
    assert tune.estimate("T", 1)["fits_remaining"] == 4
