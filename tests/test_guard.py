"""Run guards: final-test preflight and resumable LOCK, process lock, environment, git stamps, launcher."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import pytest

from aif import final_test, ladder, runlock, tune
from test_final import _tiny_final
from test_tune import toy_project

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run  # noqa: E402


# ---- Final test: preflight, LOCK flag, --resume-final ----------------------------------------


def _final(tmp_path, monkeypatch):
    _, daily, spec = _tiny_final(tmp_path, monkeypatch)
    monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", spec))
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: daily)
    return ladder.directory("final")


def _lock(out):
    return json.loads((out / "LOCK").read_text(encoding="utf-8"))


def _no_test_work(monkeypatch):
    monkeypatch.setattr(final_test, "_train_seed", lambda *a: pytest.fail("trained"))
    monkeypatch.setattr(tune.Policy, "execute", lambda *a, **k: pytest.fail("evaluated"))


@pytest.mark.parametrize("failure", ["zip", "matplotlib", "config", "unwritable"])
def test_preflight_failure_leaves_no_lock(tmp_path, monkeypatch, failure):
    out = _final(tmp_path, monkeypatch)
    _no_test_work(monkeypatch)
    if failure == "zip":
        def load(**kw):
            raise ValueError("ZIP SHA-256 differs from the frozen protocol")
        monkeypatch.setattr(final_test, "load_daily", load)
    elif failure == "matplotlib":
        monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    elif failure == "config":
        selected = ladder.selection("L7")
        monkeypatch.setattr(ladder, "selection", lambda step: {**selected, "config": {"lr": .01}})
    else:
        write = Path.write_bytes
        def refuse(path, data):
            if path.suffix == ".probe":
                raise PermissionError("read-only results")
            return write(path, data)
        monkeypatch.setattr(Path, "write_bytes", refuse)
    with pytest.raises(final_test.PreflightError, match="nothing was locked"):
        final_test.run_final(True)
    assert not (out / "LOCK").exists()
    assert not out.exists() or not list(out.iterdir())


def test_flag_false_during_training_and_true_before_first_test_metric(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    events = []
    train_seed, execute = final_test._train_seed, tune.Policy.execute
    def training(*args):
        events.append(("train", _lock(out)["test_metrics_computed"]))
        return train_seed(*args)
    def metric(policy, *args, **kwargs):
        events.append(("metric", _lock(out)["test_metrics_computed"]))
        return execute(policy, *args, **kwargs)
    monkeypatch.setattr(final_test, "_train_seed", training)
    monkeypatch.setattr(tune.Policy, "execute", metric)
    final_test.run_final(True)
    first = [kind for kind, _ in events].index("metric")
    assert events[:first] == [("train", False)] * 4  # 2 seeds x 2 cost levels, all before any metric
    assert set(events[first:]) == {("metric", True)}
    assert _lock(out)["status"] == "done"


@pytest.mark.parametrize("error", [ValueError("Nonfinite final training loss"), KeyboardInterrupt()])
def test_failure_before_metrics_is_resumable(tmp_path, monkeypatch, error):
    out = _final(tmp_path, monkeypatch)
    original, calls = final_test._train_seed, []
    def failing(*args):
        calls.append(args)
        if len(calls) == 3:  # during the retraining at the second cost level
            raise error
        return original(*args)
    monkeypatch.setattr(final_test, "_train_seed", failing)
    with pytest.raises(type(error)):
        final_test.run_final(True)
    record = _lock(out)
    assert record["status"] == "started" and record["test_metrics_computed"] is False
    assert record["attempts"] == 1 and record["resumed_at"] == []
    for refused in (lambda: final_test.run_final(True), lambda: tune.estimate("T", 1)):
        with pytest.raises(RuntimeError, match="--resume-final"):
            refused()
    assert _lock(out) == record
    monkeypatch.setattr(final_test, "_train_seed", original)
    assert run.main(["--step", "T", "--final", "--resume-final", "--workers", "1"]) == 0
    resumed = _lock(out)
    assert resumed["status"] == "done" and resumed["attempts"] == 2 and len(resumed["resumed_at"]) == 1
    assert resumed["test_metrics_computed"] is True and resumed["timestamp"] == record["timestamp"]
    assert {f.name for f in out.iterdir()} == {*final_test.OUTPUTS, "LOCK"}
    assert not (tmp_path / ".run/run.lock").exists()
    with pytest.raises(RuntimeError, match="LOCK is final"):
        final_test.run_final(True, resume=True)


def test_failure_after_first_test_metric_is_final(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    def fail(*args, **kwargs):
        raise MemoryError("out of memory")
    monkeypatch.setattr(tune.Policy, "execute", fail)
    with pytest.raises(MemoryError):
        final_test.run_final(True)
    assert _lock(out)["test_metrics_computed"] is True
    _no_test_work(monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("reopened final data"))
    for resume in (False, True):
        with pytest.raises(RuntimeError, match="LOCK is final: a test-period metric was already computed"):
            final_test.run_final(True, resume=resume)
    with pytest.raises(RuntimeError, match="LOCK is final"):
        tune.estimate("T", 1, resume_final=True)


@pytest.mark.parametrize("case,message", [
    ("done", r"locked \(done\).*LOCK is final"),
    ("old", "LOCK is final: it predates the test_metrics_computed flag"),
    ("outputs", r"LOCK is final: test outputs exist \(summary.csv\)"),
    ("tmp", r"LOCK is final: test outputs exist \(cost_table.csv.tmp\)"),
    ("missing", "no .*LOCK to resume"),
])
def test_resume_refusals(tmp_path, monkeypatch, case, message):
    out = _final(tmp_path, monkeypatch)
    out.mkdir(parents=True)
    record = dict(status="started", champion_step="L7", test_metrics_computed=False, attempts=1, resumed_at=[])
    if case == "done":
        record.update(status="done", test_metrics_computed=True)
    elif case == "old":
        del record["test_metrics_computed"]
    elif case == "outputs":
        (out / "summary.csv").write_text("policy\n", encoding="utf-8")
    elif case == "tmp":
        (out / "cost_table.csv.tmp").write_text("kappa_bp\n", encoding="utf-8")
    if case != "missing":
        (out / "LOCK").write_text(json.dumps(record), encoding="utf-8")
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    _no_test_work(monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded final data"))
    with pytest.raises(RuntimeError, match=message):
        final_test.run_final(True, resume=True)
    with pytest.raises(RuntimeError, match=message):
        tune.estimate("T", 1, resume_final=True)
    with pytest.raises(SystemExit) as error:
        run.main(["--step", "T", "--final", "--resume-final", "--workers", "1"])
    assert error.value.code == 1
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_resume_refuses_a_different_champion(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    out.mkdir(parents=True)
    (out / "LOCK").write_text(json.dumps(dict(status="started", champion_step="L6", spec_hash="0" * 64,
                                              test_metrics_computed=False, attempts=1, resumed_at=[])),
                              encoding="utf-8")
    _no_test_work(monkeypatch)
    with pytest.raises(RuntimeError, match="LOCK is final: it was written for L6"):
        final_test.run_final(True, resume=True)
    assert _lock(out)["attempts"] == 1


@pytest.mark.parametrize("argv", [["--step", "L1", "--resume-final"], ["--step", "T", "--resume-final"],
                                  ["--step", "T", "--rehearse", "--resume-final"],
                                  ["--step", "T", "--final", "--dry-run", "--resume-final"]])
def test_resume_final_flag_requires_step_t_final(argv):
    with pytest.raises(SystemExit) as error:
        run.main(argv)
    assert error.value.code == 2


def test_yes_flag_was_removed():
    with pytest.raises(SystemExit) as error:
        run.main(["--step", "L1", "--yes"])
    assert error.value.code == 2


# ---- Process lock --------------------------------------------------------------------------


def _write(path, **record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_run_lock_is_exclusive_and_released(tmp_path):
    path = tmp_path / ".run/run.lock"
    assert not path.parent.exists()
    with runlock.hold(path, "run.py --step L1") as record:
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored == record and stored["pid"] == os.getpid() and stored["command"] == "run.py --step L1"
        assert stored["create_time"] == psutil.Process().create_time() and stored["started"]
        with pytest.raises(runlock.LockHeld, match=f"pid {os.getpid()}"):
            with runlock.hold(path, "second"):
                pass
        assert json.loads(path.read_text(encoding="utf-8")) == record
    assert not path.exists()
    with pytest.raises(OSError, match="boom"):
        with runlock.hold(path, "x"):
            raise OSError("boom")
    assert not path.exists()


def test_live_lock_of_another_record_refuses(tmp_path):
    path = tmp_path / ".run/run.lock"
    _write(path, pid=os.getpid(), create_time=psutil.Process().create_time(), command="run.py --step L3",
           started="2026-12-02T10:00:00+00:00")
    with pytest.raises(runlock.LockHeld, match=rf"pid {os.getpid()} \(run.py --step L3"):
        with runlock.hold(path, "run.py --step L4"):
            pytest.fail("acquired a live lock")
    assert json.loads(path.read_text(encoding="utf-8"))["command"] == "run.py --step L3"


def test_stale_locks_are_replaced(tmp_path, capsys):
    path = tmp_path / ".run/run.lock"
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    stale = [dict(pid=finished.pid, create_time=1.0),                       # dead process
             dict(pid=os.getpid(), create_time=psutil.Process().create_time() - 100)]  # reused pid
    for record in stale:
        _write(path, command="old", started="earlier", **record)
        with runlock.hold(path, "new"):
            assert json.loads(path.read_text(encoding="utf-8"))["command"] == "new"
        assert "stale run lock" in capsys.readouterr().err
    path.write_text("{garbled", encoding="utf-8")
    with pytest.raises(runlock.LockHeld, match="another start in progress"):
        with runlock.hold(path, "new"):
            pass
    old = time.time() - 60
    os.utime(path, (old, old))
    with runlock.hold(path, "new"):
        pass
    assert not path.exists()


def test_cli_takes_the_lock_only_for_writing_runs(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    path = tmp_path / ".run/run.lock"
    seen = []
    def step(args, p, step, workers):
        seen.append(json.loads(path.read_text(encoding="utf-8"))["command"])
        return 0
    monkeypatch.setattr(run, "_run_step", step)
    assert run.main(["--step", "L1", "--dry-run", "--workers", "1"]) == 0
    assert seen == ["run.py --step L1 --dry-run --workers 1"] and not path.exists()
    _write(path, pid=os.getpid(), create_time=psutil.Process().create_time(), command="run.py --step L2")
    for argv in (["--step", "L1", "--workers", "1"], ["--step", "T", "--rehearse", "--workers", "1"],
                 ["--step", "T", "--final", "--workers", "1"]):
        with pytest.raises(SystemExit) as error:
            run.main(argv)
        assert error.value.code == 1
    assert len(seen) == 1
    monkeypatch.setattr(tune, "estimate", lambda *a, **k: dict(
        estimated_wall_seconds=1, fits_remaining=1, selection_fits_remaining=1, evaluation_refits=0,
        seconds_per_fit=1.))
    assert run.main(["--print-runtime"]) == 0
    assert run.main(["--step", "L1", "--estimate", "--workers", "1"]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["command"] == "run.py --step L2"


def test_cli_lock_refusal_names_the_pid(tmp_path, monkeypatch, capsys):
    toy_project(tmp_path, monkeypatch)
    _write(tmp_path / ".run/run.lock", pid=os.getpid(), create_time=psutil.Process().create_time(),
           command="run.py --step L2")
    with pytest.raises(SystemExit):
        run.main(["--step", "L1", "--workers", "1"])
    err = capsys.readouterr().err
    assert "Another run holds" in err and f"pid {os.getpid()} (run.py --step L2" in err


# ---- Environment pins ----------------------------------------------------------------------


def test_environment_matches_requirements():
    run.check_environment()


def test_environment_mismatch_lists_expected_and_installed(tmp_path):
    pins = tmp_path / "requirements.txt"
    pins.write_text("# comment\nnumpy==2.5.5\npandas==3.1.1\ntorch==2.15.0\npsutil==7.2.2\n", encoding="utf-8")
    good = {"numpy": "2.5.5", "pandas": "3.1.1", "torch": "2.15.0+cpu"}
    run.check_environment(pins, python=(3, 12, 9), installed=good.get)
    with pytest.raises(RuntimeError) as error:
        run.check_environment(pins, python=(3, 13, 1), installed={**good, "torch": "2.14.0+cpu",
                                                                  "pandas": "not installed"}.get)
    text = str(error.value)
    for line in ("python: expected 3.12.x, installed 3.13.1", "torch: expected 2.15.0, installed 2.14.0+cpu",
                 "pandas: expected 3.1.1, installed not installed", "uv venv .venv --python 3.12",
                 "py -3.12 -m venv .venv", "pip install -r requirements.txt"):
        assert line in text
    assert "numpy:" not in text


@pytest.mark.parametrize("argv", [["--print-runtime"], ["--status"], ["--step", "L1", "--estimate"]])
def test_cli_stops_on_a_mismatched_environment(monkeypatch, capsys, argv):
    monkeypatch.setattr(run, "_installed", lambda name: "1.0" if name == "numpy" else
                        {"pandas": "3.1.1", "torch": "2.15.0"}[name])
    monkeypatch.setattr(tune, "check_protocol_guard", lambda: pytest.fail("ran past the environment check"))
    with pytest.raises(SystemExit) as error:
        run.main(argv)
    assert error.value.code == 1
    assert "numpy: expected 2.5.5, installed 1.0" in capsys.readouterr().err
    monkeypatch.setattr(run, "_python_version", lambda: (3, 11, 4))
    monkeypatch.setattr(run, "_installed", lambda name: {"numpy": "2.5.5", "pandas": "3.1.1", "torch": "2.15.0"}[name])
    with pytest.raises(SystemExit):
        run.main(argv)
    assert "python: expected 3.12.x, installed 3.11.4" in capsys.readouterr().err


# ---- Git stamps ----------------------------------------------------------------------------


def test_git_without_repository_or_binary(tmp_path, monkeypatch):
    assert tune.git_commit(tmp_path) == "no-git"
    assert tune.git_stamp(tmp_path) == dict(git_commit="no-git", git_dirty="unknown")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert tune.git_stamp(tmp_path) == dict(git_commit="no-git", git_dirty="unknown")  # no commit yet
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(tune.subprocess, "check_output", missing)
    assert tune.git_stamp() == dict(git_commit="no-git", git_dirty="unknown")


def test_git_dirty_counts_only_code_that_affects_results(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "src"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=tmp_path, check=True)
    assert tune.git_stamp(tmp_path)["git_dirty"] is False and len(tune.git_commit(tmp_path)) == 40
    for other in ("results/L1/selection.json", "docs/notes.md"):
        (tmp_path / other).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / other).write_text("{}", encoding="utf-8")
    assert tune.git_dirty(tmp_path) is False
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/L1.yaml").write_text("new: 1\n", encoding="utf-8")  # untracked code counts
    assert tune.git_dirty(tmp_path) is True
    (tmp_path / "configs/L1.yaml").unlink()
    (tmp_path / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    assert tune.git_dirty(tmp_path) is True


def test_trials_and_selection_carry_git_dirty(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=True))
    selection = tune.run_step("L1", workers=1)
    rows = pd.read_csv(tmp_path / "results/trials.csv")
    assert list(rows.columns) == tune.TRIAL_COLUMNS and rows.git_dirty.all()
    assert selection["git_dirty"] is True and selection["git_commit"] == "a" * 40
    saved = (ladder.directory("L1") / "selection.json").read_bytes()
    # A rerun from another commit or a clean tree is not a changed selection.
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="b" * 40, git_dirty=False))
    assert tune.run_step("L1", workers=1) == selection
    assert (ladder.directory("L1") / "selection.json").read_bytes() == saved


def test_old_trials_header_is_refused(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    path = tmp_path / "results/trials.csv"
    path.parent.mkdir(parents=True)
    old = [c for c in tune.TRIAL_COLUMNS if c != "git_dirty"]
    path.write_text(",".join(old) + "\n", encoding="utf-8")
    monkeypatch.setattr(tune, "run_fit", lambda *a: pytest.fail("fitted before the header check"))
    with pytest.raises(ValueError, match="columns.*git_dirty"):
        tune.run_step("L1", workers=1)
    assert path.read_text(encoding="utf-8") == ",".join(old) + "\n"


# ---- Launcher (scripts/run.ps1) --------------------------------------------------------------


@pytest.fixture(scope="module")
def venv(tmp_path_factory):
    if sys.platform != "win32":
        pytest.skip("scripts/run.ps1 is the Windows launcher")
    if not (shutil.which("powershell") or shutil.which("pwsh")):
        pytest.skip("PowerShell is unavailable")
    path = tmp_path_factory.mktemp("venv") / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(path)], check=True)
    return path


STUB = "import sys\nwith open('calls.txt', 'a') as f:\n    f.write(' '.join(sys.argv) + '\\n')\n"


def _project(tmp_path, venv=None):
    """A copy of the launcher; `venv` adds a minimal real interpreter and a run.py stub that logs calls."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts/run.ps1", tmp_path / "scripts")
    if venv is not None:
        shutil.copytree(venv, tmp_path / ".venv")
        (tmp_path / "run.py").write_text(STUB, encoding="utf-8")
    return tmp_path


def _launch(tmp_path, arguments, answer=None):
    shell = shutil.which("powershell") or shutil.which("pwsh")
    prompt = "" if answer is None else (
        "function Read-Host { param($Prompt) Add-Content asked.txt $Prompt; '%s' }" % answer)
    command = f"""
    {prompt}
    function Start-Process {{ throw 'injected launch failure' }}
    try {{ & ./scripts/run.ps1 {arguments}; Write-Output "exit=$LASTEXITCODE" }}
    catch {{ Write-Output $_.Exception.Message }}
    """
    proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command], cwd=tmp_path,
                          capture_output=True, text=True, check=True)
    calls = tmp_path / "calls.txt"
    return proc.stdout, calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


def test_launcher_releases_pid_if_start_throws(tmp_path, venv):
    root = _project(tmp_path, venv)
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert "injected launch failure" in out and not (root / ".run/pid").exists()
    assert calls == ["run.py --step L1 --workers 1 --estimate"]


def test_launcher_requires_the_project_venv(tmp_path, venv):
    root = _project(tmp_path)
    for arguments in ("-Status", "-Step L1 -Workers 1"):
        out, calls = _launch(root, arguments)
        assert "The project environment is missing" in out and "uv venv .venv --python 3.12 --seed --prompt aif" in out
        assert "py -3.12 -m venv .venv --prompt aif" in out and calls == []


@pytest.mark.parametrize("arguments", ["-Step T -Final -Workers 1", "-Step T -Final -Yes -Workers 1",
                                       "-Step T -Final -ResumeFinal -Yes -Workers 1"])
def test_launcher_final_needs_typed_confirmation(tmp_path, venv, arguments):
    root = _project(tmp_path, venv)
    for wrong in ("run final test", "RUN FINAL TEST ", "y"):
        out, calls = _launch(root, arguments, answer=wrong)
        assert "exit=1" in out and "nothing was run" in out and calls == []
    assert len((root / "asked.txt").read_text(encoding="utf-8").splitlines()) == 3
    out, calls = _launch(root, arguments, answer="RUN FINAL TEST")
    assert "injected launch failure" in out
    expected = "run.py --step T --workers 1 --final" + (" --resume-final" if "ResumeFinal" in arguments else "")
    assert calls == [expected + " --estimate"]


@pytest.mark.parametrize("arguments,message", [("-Step L3 -Final", "-Final is only valid with -Step T"),
                                               ("-Step T -ResumeFinal", "requires -Final"),
                                               ("-Step L3 -ResumeFinal", "-ResumeFinal requires -Step T -Final")])
def test_launcher_rejects_final_switch_combinations(tmp_path, venv, arguments, message):
    root = _project(tmp_path, venv)
    out, calls = _launch(root, arguments, answer="RUN FINAL TEST")
    assert message in out and calls == [] and not (root / "asked.txt").exists()


def test_launcher_pid_file_recovery(tmp_path, venv):
    root = _project(tmp_path, venv)
    pid = root / ".run/pid"
    pid.parent.mkdir()
    for content in ("", "garbage\r\n"):
        pid.write_text(content, encoding="ascii")
        out, _ = _launch(root, "-Stop")
        assert "exit=0" in out and "does not contain a process id" in out and not pid.exists()
    pid.write_text("", encoding="ascii")  # just created by another start
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert "Another start is in progress" in out and pid.exists() and calls == []
    old = time.time() - 60
    os.utime(pid, (old, old))
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert "Removing stale .run/pid" in out and "injected launch failure" in out and len(calls) == 1
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    pid.write_text(str(finished.pid), encoding="ascii")
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert f"process {finished.pid} is no longer running" in out and not pid.exists() and len(calls) == 2
