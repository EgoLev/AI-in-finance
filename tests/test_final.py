import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aif import final_test, ladder, tune
from aif.data import Dataset, build_calendar
from aif.folds import make_folds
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


def test_final_costs_and_training_boundary(tmp_path, monkeypatch):
    p, daily = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = ["L0", "L1"]
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in ("L0", "L1"):
        tune.run_step(step, workers=1)
        ladder.decide(step)
    out = ladder.directory("final")
    loads = []
    def load(**kw):
        assert kw["final"] and not (out / "LOCK").exists()  # the preflight loads the data before the LOCK
        loads.append(True)
        return daily
    monkeypatch.setattr(final_test, "load_daily", load)
    original = final_test._train_seed
    fees = []
    def checked(spec, config, x, dev, updates, seed, fee, gamma):
        assert dev.weeks["next execution"].max() < pd.Timestamp(p["data"]["test_start"]) - pd.Timedelta(weeks=4)
        assert updates == int(ladder.selection("L1")["early_stop_median"])
        fees.append((fee, seed))
        return original(spec, config, x, dev, updates, seed, fee, gamma)
    monkeypatch.setattr(final_test, "_train_seed", checked)
    final_test.run_final(True)
    assert loads == [True]
    assert len(fees) == len(set(fees))
    assert set(fees) == {(bp / 10000, s) for bp in p["evaluation"]["cost_grid_bp"]
                         for s in p["tuning"]["stage2_seeds"]}
    assert set(x.name for x in out.iterdir()) == {"summary.csv", "cost_table.csv", "bootstrap.csv", "final.png", "LOCK"}
    cost = pd.read_csv(out / "cost_table.csv").set_index("kappa_bp")
    summary = pd.read_csv(out / "summary.csv").set_index("policy")
    boot = pd.read_csv(out / "bootstrap.csv").iloc[0]
    assert boot.ce_difference_5bp == pytest.approx(summary.loc["champion", "annual_ce"] - summary.loc["1/N", "annual_ce"])
    assert boot.verdict == final_test.interpret(boot.ce_difference_5bp, boot.share_nonpositive, .05)
    assert cost.loc[5, "frozen"] == pytest.approx(cost.loc[5, "retrained"])
    assert cost.loc[5, "frozen"] == pytest.approx(summary.loc["champion", "annual_ce"])
    lock = json.loads((out / "LOCK").read_text(encoding="utf-8"))
    assert lock["champion_step"] == "L1" and lock["status"] == "done"
    assert lock["test_metrics_computed"] is True and lock["attempts"] == 1 and lock["resumed_at"] == []
    assert lock["git_dirty"] in (True, False, "unknown")
    with pytest.raises(RuntimeError, match="locked.*done"):
        final_test.run_final(True)
    assert loads == [True]


def _tiny_final(tmp_path, monkeypatch):
    p, daily = toy_project(tmp_path, monkeypatch)
    p["tuning"]["stage2_seeds"] = [0, 1]
    p["training"]["max_updates"] = 2
    p["evaluation"]["bootstrap"]["n_resamples"] = 8
    p["evaluation"]["cost_grid_bp"] = [p["objective"]["kappa_bp"], 10]
    spec = dict(ladder.step_config("L1")["spec"])
    spec.update({"model.kind": "mlp", "strategy.alpha": "tuned", "strategy.rebalance_weeks": "tuned",
                 "strategy.ensemble": 5})
    config = {**tune.sample_configs(ladder.step_config("L1"), p, 1)[0],
              "alpha": .35, "rebalance_weeks": 2, "width": 3, "depth": 1, "dropout": 0., "activation": "tanh"}
    selected = dict(config=config, fold_best_update=[p["training"]["max_updates"]])
    monkeypatch.setattr(ladder, "selection", lambda step: selected)
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    monkeypatch.setattr(ladder, "current_champion", lambda: ("L7", spec))
    return p, daily, spec


def test_cli_rehearsal_uses_last_dev_fold_and_workers(tmp_path, monkeypatch):
    root = ladder.ROOT
    p, daily, _ = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.syspath_prepend(str(root))
    import run
    daily = daily.loc[:p["data"]["development_end"]]
    p["folds"]["validation_blocks"] = [[1996, 1996], [1997, 1997]]
    # The first block also needs an earlier training window to construct all folds.
    p["data"]["development_start"] = "1995-11-01"
    # The root spec fixes start_year 1996; the toy data needs the later start for the 26/52-week features.
    monkeypatch.setattr(tune, "_start", lambda spec, config, p: "1995-11-01")
    calendar = build_calendar(daily.index)
    split = make_folds(calendar, p)[-1]
    loads = []
    def load(**kw):
        assert kw["final"] is False
        loads.append(True)
        return daily
    monkeypatch.setattr(final_test, "load_daily", load)
    original = tune._jobs
    fees = []
    def checked(fn, jobs, workers):
        assert workers == 2 and list(jobs) == [0, 1] and fn is final_test._train_seed
        for seed, args in jobs.items():
            spec, config, _, development, updates, job_seed, fee, _ = args
            assert development.weeks.equals(calendar.iloc[split.train_idx])
            assert updates == 2 and seed == job_seed and tune._strategy(spec, config) == (2, .35)
        fees.append(fee)
        yield from original(fn, jobs, workers)
    monkeypatch.setattr(tune, "_jobs", checked)
    executions = []
    execute = tune.Policy.execute
    def observe(policy, *args, **kwargs):
        assert policy.data.weeks.equals(calendar.iloc[split.val_idx])
        executions.append((policy.k, policy.alpha))
        return execute(policy, *args, **kwargs)
    monkeypatch.setattr(tune.Policy, "execute", observe)
    assert run.main(["--step", "T", "--rehearse", "--workers", "2"]) == 0
    assert loads == [True] and fees == [.0005, .001]
    assert executions.count((2, .35)) == 3  # one ensemble per frozen/retrained cost evaluation
    out = ladder.directory("final", True)
    assert {f.name for f in out.iterdir()} == {"summary.csv", "cost_table.csv", "bootstrap.csv", "final.png"}
    assert pd.read_csv(out / "summary.csv").weeks.eq(len(split.val_idx)).all()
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


def test_final_worker_trains_directly_on_synthetic_data():
    spec = ladder.step_config("L1")["spec"]
    rng = np.random.default_rng(24)
    x = rng.normal(size=(16, 3, 1))
    growth = 1 + x[:, :, 0] * .01
    mask = np.ones(growth.shape, dtype=bool)
    ds = Dataset(pd.DataFrame(index=range(len(x))), x, growth, mask, ("momentum",))
    config = {"lr": .02, "weight_decay": .01}
    model = final_test._train_seed(spec, config, x, ds, 2, 0, .0005, 3.)
    weights = final_test.train.predict_weights(model, x, mask)
    assert weights.dtype == np.float64 and np.std(weights, axis=1).max() > 0.


def test_final_respects_start_year_and_warmup(tmp_path, monkeypatch):
    p, daily = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = ["L0", "L1"]
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in ("L0", "L1"):
        tune.run_step(step, workers=1)
        ladder.decide(step)
    real = ladder.selection
    spec = {**real("L1")["spec"], "data.start_year": "tuned"}
    config = {**real("L1")["config"], "train_start_year": 1997}
    def selection(step, dry_run=False):
        chosen = real(step, dry_run)
        return {**chosen, "spec": spec, "config": config} if step == "L1" else chosen
    monkeypatch.setattr(ladder, "selection", selection)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L1", spec))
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
