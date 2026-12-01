import csv
import json
import shutil
import subprocess
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from aif import ladder, tune
from aif.data import build_calendar


def toy_project(tmp_path, monkeypatch):
    """Real builders and optimizer, with a short synthetic calendar and budget."""
    root = ladder.ROOT
    shutil.copytree(root / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(root / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    p = ladder.protocol()
    p["folds"]["validation_blocks"] = [[1997, 1997]]
    p["data"].update(development_end="1997-12-31", test_start="1998-01-01", test_end="1998-12-31")
    p["tuning"].update(n_configs=2, shortlist=1, stage1_seeds=[0, 1], stage2_seeds=[0, 1, 2])
    p["training"].update(max_updates=20, patience=4)
    p["evaluation"]["subperiods"]["sample"] = ["1997-01-01", "1997-06-30"]
    p["evaluation"]["bootstrap"]["n_resamples"] = 20
    (tmp_path / "configs/protocol.yaml").write_text(yaml.safe_dump(p, sort_keys=False), encoding="utf-8")
    dates = pd.bdate_range("1994-11-01", p["data"]["test_end"])
    rng = np.random.default_rng(71)
    daily = pd.DataFrame(rng.normal(0.0002, 0.009, (len(dates), 4)), index=dates)
    dev = daily.loc[:p["data"]["development_end"]]
    monkeypatch.setattr(tune, "_daily", lambda root, start: (dev, build_calendar(dev.index)))
    return p, daily


def test_search_and_shrinkage():
    p = ladder.protocol()
    for step in p["ladder"]["order"]:
        cfg = ladder.step_config(step)
        draws = tune.sample_configs(cfg, p)
        assert len(draws) == p["tuning"]["n_configs"]
        assert draws == tune.sample_configs(cfg, p)
        for i, draw in enumerate(draws):
            assert draw["config_id"] == f"{step}-{i:02d}"
            if cfg["kind"] == "learn":
                assert 1e-3 <= draw["lr"] <= 5e-2
                assert 1e-4 <= draw["weight_decay"] <= 3
            for key, space in cfg.get("search", {}).items():
                if space["dist"] == "choice":
                    assert draw[key] in space["values"]
                else:
                    assert space["low"] <= draw[key] <= space["high"]
    table = tune.shrinkage_table(p)
    assert len(table) == 27
    assert 0 < table.shrinkage.min() < .0001 and table.shrinkage.max() > .5
    np.testing.assert_allclose(table.shrinkage, 1 - (1 - table.lr * table.weight_decay)**table.updates)


@pytest.mark.parametrize("linear", [True, False])
def test_stages_and_partial_resume(tmp_path, monkeypatch, linear):
    p, _ = toy_project(tmp_path, monkeypatch)
    cfg = ladder.step_config("L1")
    if not linear:
        cfg["spec"]["model.kind"] = "mlp"
        for k, value in dict(width=4, depth=1, activation="tanh", dropout=.1).items():
            cfg["search"][k] = {"dist": "choice", "values": [value]}
        (tmp_path / "configs/L1.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    original = tune.run_fit
    calls = []
    def interrupted(*args):
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        calls.append(args[2]["config_id"])
        return original(*args)
    monkeypatch.setattr(tune, "run_fit", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    before = path.read_bytes()
    def counted(*args):
        calls.append(args[2]["config_id"])
        return original(*args)
    monkeypatch.setattr(tune, "run_fit", counted)
    selection = tune.run_step("L1", workers=1)
    assert path.read_bytes().startswith(before)
    rows = pd.read_csv(path)
    assert rows.groupby("stage").size().to_dict() == {1: 4, 2: 1}
    assert not rows.duplicated(["step", "config_id", "seed", "fold"]).any()
    assert selection["n_configs_step"] == selection["n_configs_total"] == 2
    assert len(calls) == selection["n_fits"] == (2 if linear else 5)
    assert rows.seed_replicated.sum() == (3 if linear else 0)
    finalist = rows[rows.stage == 2].config_id.item()
    assert finalist == rows[rows.stage == 1].groupby("config_id").val_ce.median().idxmax()
    assert selection["config"]["config_id"] == finalist
    assert selection["score"] == pytest.approx(rows[rows.config_id == finalist].val_ce.median())
    assert tune.fit_budget("L1") == (len(calls), len(calls))
    for r in rows.itertuples():
        assert tune._curve_path(ladder.directory("L1"), r.config_id, r.seed, r.fold).is_file()
    saved = path.read_bytes()
    assert tune.run_step("L1", workers=1) == selection
    assert path.read_bytes() == saved
    estimate = tune.estimate("L1", 1)
    assert estimate["selection_fits_remaining"] == 0
    assert estimate["evaluation_refits"] == (1 if linear else 3)


def test_guard_requires_dated_amendment(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    path = tmp_path / "configs/protocol.yaml"
    digest = tune.protocol_hash(path)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert digest == tune.protocol_hash(path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/trials.csv").write_text("protocol_hash\nold\n", encoding="utf-8")
    doc = tmp_path / "docs/DECISIONS.md"
    doc.write_text(f"2026-12-01 {digest[:12]}\n## Protocol amendments\n{digest[:12]}\n", encoding="utf-8")
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()
    doc.write_text(doc.read_text(encoding="utf-8") + f"- 2026-12-01 revised {digest[:12]}\n", encoding="utf-8")
    tune.check_protocol_guard()


def test_estimate_times_three_last_fold_fits(monkeypatch):
    calls = []
    monkeypatch.setattr(ladder, "history", lambda: pd.DataFrame())
    monkeypatch.setattr(tune, "_rows", lambda path, **kwargs: [])
    monkeypatch.setattr(ladder, "directory", lambda *args: ladder.ROOT / "tests")
    monkeypatch.setattr(tune, "run_fit", lambda *args: calls.append(args))
    est = tune.estimate("L1", 2)
    assert len(calls) == 3
    assert all(args[-2:] == (0, 4) for args in calls)
    assert est["selection_fits_remaining"] == 250
    assert est["fits_remaining"] == 255
    assert est["estimated_wall_seconds"] == est["seconds_per_fit"] * 255 / 2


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
    monkeypatch.setattr(tune, "run_fit", lambda *args: pytest.fail("unverified resume"))
    with pytest.raises(tune.ResumeMismatch) as error:
        tune.run_step("L1", workers=1)
    for text in ("L1", old["config_id"], json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True),
                 "dated amendment", "trials.csv"):
        assert text in str(error.value)
    assert path.read_bytes() == saved and out.read_bytes() == before


def test_step_file_hash_and_amendment(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    protocol = tmp_path / "configs/protocol.yaml"
    step = tmp_path / "configs/L4.yaml"
    original = tune.protocol_hash(protocol)
    lf = step.read_bytes().replace(b"\r\n", b"\n")
    step.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert tune.protocol_hash(protocol) == original
    (tmp_path / "results").mkdir()
    (tmp_path / "results/trials.csv").write_text(f"protocol_hash\n{original}\n", encoding="utf-8")
    step.write_bytes(lf + b"# reviewed search change\n")
    digest = tune.protocol_hash(protocol)
    assert digest != original
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()
    doc = tmp_path / "docs/DECISIONS.md"
    with doc.open("a", encoding="utf-8") as dest:
        dest.write(f"\n- 2026-12-01 {digest[:12]} amended L4\n")
    tune.check_protocol_guard()


@pytest.mark.parametrize("suffix", [b'L1,1,"partial', b"L1,1\r\n"])
def test_resume_repairs_tail_and_refits_nonfinite(tmp_path, monkeypatch, capsys, suffix):
    toy_project(tmp_path, monkeypatch)
    selected = tune.run_step("L1", workers=1)
    path = tmp_path / "results/trials.csv"
    rows = tune._rows(path)
    rows[0]["val_ce"] = "nan"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with path.open("ab") as stream:
        stream.write(suffix)
    original = tune.run_fit
    calls = []
    def refit(*args):
        calls.append((args[2]["config_id"], args[3], args[4]))
        return original(*args)
    monkeypatch.setattr(tune, "run_fit", refit)
    tune.check_protocol_guard()
    assert tune.run_step("L1", workers=1) == selected
    assert calls == [tune._key(rows[0])]
    assert "incomplete last trial row" in capsys.readouterr().err
    repaired = pd.read_csv(path)
    assert len(repaired) == len(rows) and np.isfinite(repaired.val_ce).all()
    assert not repaired.duplicated(["step", "config_id", "seed", "fold"]).any()


def test_worker_failure_drains_completed_and_cancels(monkeypatch):
    # Deliver the failure first while a second future is already complete and a third is queued.
    events, futures = [], []
    def failing(value):
        if value == 0:
            raise ValueError("bad fit")
        return value
    monkeypatch.setattr(tune, "run_fit", failing)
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
        for pair in tune._jobs(tune.run_fit, {"broken": (0,), "saved": (1,), "queued": (2,)}, workers=2):
            events.append(pair)
    assert isinstance(failure.value.__cause__, ValueError)
    # One cancel in the failure branch, one in the final cleanup.
    assert events == [("saved", 1), "cancel", "cancel"] and futures[-1].cancelled()


def test_consumer_error_cancels_queued_fits(monkeypatch):
    events, futures = [], []
    monkeypatch.setattr(tune, "run_fit", lambda value: value)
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
        for _ in tune._jobs(tune.run_fit, {"a": (0,), "b": (1,), "c": (2,)}, workers=2):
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


def test_spawned_worker_reports_key_and_preserves_success(monkeypatch):
    monkeypatch.setattr(tune, "run_fit", _worker_probe)
    before = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())
    saved = {}
    with pytest.raises(RuntimeError, match="broken.*invalid literal") as error:
        for key, result in tune._jobs(tune.run_fit, {"ok": ("7",), "broken": ("bad",)}, workers=2):
            saved[key] = result
    assert isinstance(error.value.__cause__, ValueError)
    assert saved == {"ok": (7, 1, True)}
    assert before == (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())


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


def test_launcher_releases_pid_if_start_throws(tmp_path):
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ladder.ROOT / "scripts/run.ps1", scripts)
    command = """
    function python { $global:LASTEXITCODE = 0 }
    function Start-Process { throw 'injected launch failure' }
    try { & ./scripts/run.ps1 -Step L1 -Workers 1 } catch { Write-Output $_.Exception.Message }
    """
    proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command], cwd=tmp_path,
                          capture_output=True, text=True, check=True)
    assert "injected launch failure" in proc.stdout and not (tmp_path / ".run/pid").exists()


def test_guard_without_trials_uses_selection_hashes(tmp_path, monkeypatch):
    # No results/trials.csv yet: the hash stored in a step's selection.json must still be enforced.
    shutil.copytree(ladder.ROOT / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(ladder.ROOT / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    protocol = tmp_path / "configs/protocol.yaml"
    protocol.write_text(protocol.read_text(encoding="utf-8") + "\n# unamended change\n", encoding="utf-8")
    tune.check_protocol_guard()
    digest = tune.protocol_hash(protocol)
    step = tmp_path / "results/L0"
    step.mkdir(parents=True)
    (step / "selection.json").write_text(json.dumps({"protocol_hash": digest}), encoding="utf-8")
    assert not (tmp_path / "results/trials.csv").exists()
    tune.check_protocol_guard()
    (step / "selection.json").write_text(json.dumps({"protocol_hash": "0" * 64}), encoding="utf-8")
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.check_protocol_guard()
    doc = tmp_path / "docs/DECISIONS.md"
    doc.write_text(doc.read_text(encoding="utf-8") + f"\n- 2026-12-01 amendment {digest[:12]}\n", encoding="utf-8")
    tune.check_protocol_guard()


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


def test_status_lists_every_step_of_the_ladder(capsys):
    import run
    assert run.main(["--status"]) == 0
    text = capsys.readouterr().out
    for step in ladder.protocol()["ladder"]["order"]:
        assert any(line.startswith(step + " ") for line in text.splitlines()), step


def _linear_champion(tmp_path, monkeypatch, order):
    p, daily = toy_project(tmp_path, monkeypatch)
    p["ladder"]["order"] = order
    monkeypatch.setattr(ladder, "protocol", lambda: p)
    for step in order[:2]:
        tune.run_step(step, workers=1)
        ladder.decide(step)
    return p


def test_market_state_is_refused_for_a_linear_champion(tmp_path, monkeypatch):
    # The old N1 situation: a feature that is constant across industries cancels in a linear softmax.
    p = _linear_champion(tmp_path, monkeypatch, ["L0", "L1", "L3", "L5", "L6", "L7"])
    parent = ladder.selection("L1")
    spec = ladder.resolve_spec(ladder.step_config("L7"), parent["spec"])
    assert tune.feature_effect(ladder.step_config("L7"), parent, spec, p) < ladder.NO_EFFECT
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
    assert run.main(["--step", "L7", "--estimate"]) == 0          # estimate only reports, records nothing
    assert "not applicable" in capsys.readouterr().out and len(ladder.history()) == 2
    assert run.main(["--step", "L7", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "recorded as not applicable" in out
    rows = ladder.history().set_index("step")
    assert rows.loc["L7", "decision"] == "not applicable" and "linear softmax" in rows.loc["L7", "reason"]
    assert ladder.current_champion()[0] == "L1"


def test_ensemble_of_a_linear_champion_is_refused():
    parent = dict(spec=ladder.resolve_spec(ladder.step_config("L1"), {}), config={})
    challenger = ladder.resolve_spec(ladder.step_config("L9"), parent["spec"])
    with pytest.raises(ladder.NoOpStep, match="ensemble of a linear model"):
        ladder.check_effect(ladder.step_config("L9"), parent, challenger, ladder.protocol())
    mlp = dict(spec=ladder.resolve_spec(ladder.step_config("L6"), parent["spec"]), config={})
    ladder.check_effect(ladder.step_config("L9"), mlp, ladder.resolve_spec(ladder.step_config("L9"), mlp["spec"]),
                        ladder.protocol())
