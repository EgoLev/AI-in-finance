"""Tests for the generic study runner."""

from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from aatc.study5 import cli
from aatc.study5.runner import RunSpec, execute, request_stop, run_lock, status
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit


def test_unit_store(tmp_path):
    store = UnitStore(tmp_path)
    unit = Unit("example", 2000, "all", 0)
    store.write(unit, {"a": np.array([1.0])}, {"x": 1})
    before = (tmp_path / unit.relative_path).read_bytes()
    store.write(unit, {"a": np.array([1.0])}, {"x": 1})
    assert (tmp_path / unit.relative_path).read_bytes() == before
    assert store.completed() == {unit}
    with pytest.raises(ValueError):
        store.write(unit, {"a": np.array([2.0])}, {"x": 1})
    assert not list((tmp_path / ".staging").iterdir())


def synthetic(unit):
    return {"a": np.arange(unit.seed + 1, dtype=np.float64)}, {"seed": unit.seed}


def failing(unit):
    if unit.seed == 1:
        raise RuntimeError("failed unit")
    return synthetic(unit)


def interrupting(unit):
    raise KeyboardInterrupt


def spec(function=synthetic):
    return RunSpec("dummy", [Unit("task", 2000, "all", i) for i in range(3)], function, 1024, 2)


def test_resume_manifest_status(tmp_path):
    run = spec()
    first = execute(run, tmp_path, 1)
    paths = [tmp_path / u.relative_path for u in run.units]
    before = [p.read_bytes() for p in paths]
    manifest = (tmp_path / "manifest.json").read_bytes()
    second = execute(run, tmp_path, 1)
    assert first.done == 3 and second.done == 0
    assert [p.read_bytes() for p in paths] == before
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    info = status(tmp_path, run.units)
    assert (info["done"], info["pending"]) == (3, 0)
    assert info["tasks"]["task"]["2000"] == {"done": 3, "pending": 0}


def test_failure_and_interrupt(tmp_path):
    run = spec(failing)
    with pytest.raises(RuntimeError, match="failed unit"):
        execute(run, tmp_path, 1)
    assert UnitStore(tmp_path).completed() == {run.units[0]}
    assert not list((tmp_path / ".staging").iterdir())
    result = execute(spec(interrupting), tmp_path / "interrupt", 1)
    assert result.reason == "interrupted" and result.done == 0
    import json

    end = tmp_path / "interrupt" / "sessions" / result.session_id / "end.json"
    assert json.loads(end.read_text(encoding="utf-8"))["reason"] == "interrupted"


def test_stop_and_lock(tmp_path):
    run = spec()
    calls = iter([False, True])
    result = execute(run, tmp_path, 1, lambda: next(calls))
    assert result.reason == "stopped" and result.done == 1
    assert status(tmp_path, run.units)["pending"] == 2
    request_stop(tmp_path)
    assert execute(run, tmp_path, 1).done == 0
    with run_lock(tmp_path):
        assert status(tmp_path, run.units)["locked"]
        with pytest.raises(ValueError), run_lock(tmp_path):
            pass


def test_parallel_matches_serial(tmp_path):
    run = spec()
    execute(run, tmp_path / "serial", 1)
    execute(run, tmp_path / "parallel", 2)
    for unit in run.units:
        assert (tmp_path / "serial" / unit.relative_path).read_bytes() == (
            tmp_path / "parallel" / unit.relative_path
        ).read_bytes()


def test_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path)
    monkeypatch.setitem(cli.RUNS, "dummy", spec)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["run", "dummy", "--workers", "1"]).exit_code == 0
    result = runner.invoke(cli.app, ["run", "missing"])
    assert result.exit_code == 2 and "not implemented in this build" in result.output


@pytest.mark.parametrize(
    "field,value",
    [("config_hash", "new"), ("protocol_hash", "new"), ("input_hashes", {"data": "new"})],
)
def test_resume_rejects_changed_binding(tmp_path, field, value):
    run = spec()
    execute(run, tmp_path, 1)
    with pytest.raises(ValueError, match="manifest mismatch"):
        execute(replace(run, **{field: value}), tmp_path, 1)


def test_completion_hook_failure_records_failure(tmp_path):
    def fail(_folder):
        raise RuntimeError("verdict failed")

    with pytest.raises(RuntimeError, match="verdict failed"):
        execute(replace(spec(), on_complete=fail), tmp_path, 1)
    import json

    end = next((tmp_path / "sessions").glob("*/end.json"))
    assert json.loads(end.read_text(encoding="utf-8"))["reason"] == "failed"


def test_cli_lock_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path)
    monkeypatch.setitem(cli.RUNS, "dummy", spec)
    folder = tmp_path / "dummy"
    request_stop(folder)
    with run_lock(folder):
        assert CliRunner().invoke(cli.app, ["run", "dummy", "--workers", "1"]).exit_code != 0
        assert (folder / "STOP").exists()
    assert CliRunner().invoke(cli.app, ["run", "dummy", "--workers", "1"]).exit_code == 0
    assert len(UnitStore(folder).completed()) == 3
