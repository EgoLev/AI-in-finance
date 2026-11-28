"""Tests for the generic study runner."""

from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from aatc.study5 import cli
from aatc.study5 import runner as runner_mod
from aatc.study5.runner import RunSpec, execute, request_stop, run_lock, status
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_repo_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))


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


@pytest.mark.parametrize("dirty", [False, True])
def test_scratch_resume_cannot_contaminate_official_run(tmp_path, monkeypatch, dirty):
    import json

    run = spec()
    calls = iter([False, True])
    assert execute(run, tmp_path, 1, lambda: next(calls)).done == 1
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest["scratch"] is False and manifest["dirty"] is False
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, dirty))

    def contaminated(unit):
        return {"a": np.array([999.0])}, {"seed": unit.seed}

    with pytest.raises(ValueError, match="official"):
        execute(replace(run, function=contaminated, allow_dirty=True), tmp_path, 1)
    assert before == {
        p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    }
    assert UnitStore(tmp_path).completed() == {run.units[0]}


def test_cli_scratch_refuses_resolved_official_directory(tmp_path, monkeypatch):
    official = tmp_path / "official"
    monkeypatch.setattr(cli, "RUN_ROOT", official)
    monkeypatch.setitem(cli.RUNS, "dummy", spec)
    alias = tmp_path / "unused" / ".." / "official"
    result = CliRunner().invoke(cli.app, ["run", "dummy", "--scratch", str(alias)])
    assert result.exit_code == 2
    assert "official run directory" in result.output
    assert not official.exists()


def test_dirty_scratch_run_can_resume_in_its_own_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, True))
    run = replace(spec(), allow_dirty=True)
    calls = iter([False, True])
    assert execute(run, tmp_path, 1, lambda: next(calls)).done == 1
    assert execute(run, tmp_path, 1).done == 2


@pytest.mark.parametrize("session_dirty", [True, None])
def test_provenance_rejects_dirty_or_unstamped_session(tmp_path, session_dirty):
    import json

    from aatc.study5 import provenance

    manifest = {"dirty": False, "scratch": False, "git_sha": "a" * 40, "lock_sha256": "lock"}
    (tmp_path / "manifest.json").write_bytes(json.dumps(manifest).encode("utf-8"))
    session = tmp_path / "sessions" / "old"
    session.mkdir(parents=True)
    start = {"time": "2026-01-01"}
    if session_dirty is not None:
        start["dirty"] = session_dirty
    (session / "start.json").write_bytes(json.dumps(start).encode("utf-8"))
    latest = tmp_path / "sessions" / "latest"
    latest.mkdir()
    (latest / "start.json").write_bytes(
        json.dumps({"time": "2026-01-02", "dirty": False}).encode("utf-8")
    )
    with pytest.raises(provenance.ProvenanceError, match="session"):
        provenance.validate_run(tmp_path, [], {"lock_sha256": "lock"})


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
    from aatc.study5 import runner as runner_mod

    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))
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
    assert not (tmp_path / "completion.json").exists()


def test_cli_lock_and_resume(tmp_path, monkeypatch):
    from aatc.study5 import runner as runner_mod

    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))
    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path)
    monkeypatch.setitem(cli.RUNS, "dummy", spec)
    folder = tmp_path / "dummy"
    request_stop(folder)
    with run_lock(folder):
        assert CliRunner().invoke(cli.app, ["run", "dummy", "--workers", "1"]).exit_code != 0
        assert (folder / "STOP").exists()
    assert CliRunner().invoke(cli.app, ["run", "dummy", "--workers", "1"]).exit_code == 0
    assert len(UnitStore(folder).completed()) == 3


def test_manifest_session_completion_and_lock_hash_binding(tmp_path):
    import json

    run = replace(spec(), lock_hash="abc123")
    calls = iter([False, True])
    first = execute(run, tmp_path, 1, lambda: next(calls))
    assert first.reason == "stopped" and first.done == 1
    assert not (tmp_path / "completion.json").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["lock_sha256"] == "abc123"
    assert manifest["peak_bytes"] == 1024
    assert {
        "python",
        "numpy",
        "pandas",
        "torch",
        "pydantic",
        "joblib",
        "psutil",
        "scikit-learn",
        "scipy",
        "threadpoolctl",
    } <= set(manifest["packages"])
    assert manifest["family_l_env_lock_sha256"] == runner_mod.family_l_env_lock_sha256()
    second = execute(run, tmp_path, 1)
    assert second.reason == "completed" and second.done == 2
    end = json.loads((tmp_path / "sessions" / second.session_id / "end.json").read_text("utf-8"))
    assert end["wall_seconds"] >= 0.0 and end["rss_mib"] > 0.0 and end["workers"] == 1
    completion = json.loads((tmp_path / "completion.json").read_text(encoding="utf-8"))
    assert completion["sessions"] == 2 and completion["total_units"] == 3
    assert completion["total_wall_seconds"] >= 0.0 and completion["max_rss_mib"] > 0.0
    assert completion["lock_sha256"] == "abc123"
    assert completion["workers_by_session"] == [1, 1]
    # Zero-unit manifest mismatch on lock_sha256 is refused on resume.
    empty_dir = tmp_path / "empty_lock"
    execute(replace(run, units=[]), empty_dir, 1)
    with pytest.raises(ValueError, match="lock_sha256"):
        execute(replace(run, units=[], lock_hash="different"), empty_dir, 1)


def test_dirty_tree_guard_blocks_non_scratch_and_allows_scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, True))
    monkeypatch.setattr(cli, "RUN_ROOT", tmp_path / "official")
    monkeypatch.setitem(cli.RUNS, "dummy", spec)
    assert spec().allow_dirty is False
    with pytest.raises(ValueError, match="dirty git working tree"):
        execute(spec(), tmp_path / "direct", 1)
    assert execute(replace(spec(), allow_dirty=True), tmp_path / "explicit_scratch", 1).done == 3
    runner = CliRunner()
    blocked = runner.invoke(cli.app, ["run", "dummy", "--workers", "1"])
    assert blocked.exit_code != 0
    allowed = runner.invoke(
        cli.app, ["run", "dummy", "--workers", "1", "--scratch", str(tmp_path / "scratch")]
    )
    assert allowed.exit_code == 0, allowed.output


def test_blas_threads_pinned_in_workers(tmp_path, monkeypatch):
    import os

    from aatc.study5.runner import BLAS_THREAD_VARS

    for var in BLAS_THREAD_VARS:
        monkeypatch.setenv(var, "8")

    def inspect_env(unit):
        return {"ok": np.array([1.0])}, {var: os.environ.get(var) for var in BLAS_THREAD_VARS}

    run = RunSpec("env", [Unit("task", 2000, "all", 0)], inspect_env, 1024, 1)
    execute(run, tmp_path, 1)
    _, meta = UnitStore(tmp_path).read(run.units[0])
    for var in BLAS_THREAD_VARS:
        assert meta[var] == "1"


def test_resume_checks_family_l_packages_and_env_lock(tmp_path, monkeypatch):
    import json

    run = spec()
    execute(run, tmp_path, 1)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    env_lock = runner_mod.family_l_env_lock_sha256()
    assert isinstance(env_lock, str) and len(env_lock) == 64
    assert manifest["family_l_env_lock_sha256"] == env_lock
    for pkg in ("scikit-learn", "scipy", "threadpoolctl"):
        assert pkg in manifest["packages"]

    # Matching environment resumes cleanly.
    assert execute(run, tmp_path, 1).done == 0

    # Changed Family L environment lock digest is refused on resume.
    with pytest.raises(ValueError, match="family_l_env_lock_sha256"):
        execute(replace(run, env_lock_sha256="0" * 64), tmp_path, 1)

    # Changed scikit-learn / scipy / threadpoolctl version is refused on resume.
    real_versions = runner_mod._package_versions()
    for pkg in ("scikit-learn", "scipy", "threadpoolctl"):
        altered = dict(real_versions)
        altered[pkg] = "0.0.0-altered"
        monkeypatch.setattr(runner_mod, "_package_versions", lambda v=altered: v)
        with pytest.raises(ValueError, match=f"package {pkg} version differs"):
            execute(run, tmp_path, 1)


@pytest.mark.parametrize("missing", ["packages", "scipy", "family_l_env_lock_sha256"])
def test_l_resume_requires_complete_environment_schema(tmp_path, missing):
    import json

    run = replace(spec(), name="tuning_l")
    execute(run, tmp_path, 1)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if missing == "scipy":
        manifest["packages"].pop(missing)
    else:
        manifest.pop(missing)
    path.write_bytes(json.dumps(manifest).encode("utf-8"))
    with pytest.raises(ValueError, match="incomplete Family L environment"):
        execute(run, tmp_path, 1)


def test_historical_core_resume_accepts_old_environment_schema(tmp_path):
    import json

    run = spec()
    execute(run, tmp_path, 1)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.pop("family_l_env_lock_sha256")
    for package in ("scikit-learn", "scipy", "threadpoolctl"):
        manifest["packages"].pop(package)
    path.write_bytes(json.dumps(manifest).encode("utf-8"))
    assert execute(run, tmp_path, 1).done == 0
