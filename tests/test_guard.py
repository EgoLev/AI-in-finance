"""Run guards: final-test preflight and resumable LOCK, process lock, environment, git stamps, launcher."""

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import psutil
import pytest

from aif import final_test, ladder, manifest, runlock, tune
from test_final import _tiny_final
from test_tune import toy_project

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run  # noqa: E402


CONFIRM = ["--confirm", "RUN FINAL TEST"]

# ---- Final test: preflight, LOCK flag, --resume-final ----------------------------------------


def _ungated(monkeypatch):
    """Tests that drive a real run through run.main are not about the clean-tree and manifest gates."""
    monkeypatch.setattr(manifest, "require_clean", lambda: dict(git_commit="a" * 40, git_dirty=False))
    monkeypatch.setattr(manifest, "check", lambda: {})


def _final(tmp_path, monkeypatch):
    _, daily, spec = _tiny_final(tmp_path, monkeypatch)
    _ungated(monkeypatch)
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
        monkeypatch.setattr(ladder, "selection", lambda step, dry_run=False, **kw: {
            **selected, "configs": {**selected["configs"], "T": {"lr": .01}}})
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
    assert run.main(["--step", "T", "--final", "--resume-final", "--workers", "1", *CONFIRM]) == 0
    resumed = _lock(out)
    assert resumed["status"] == "done" and resumed["attempts"] == 2 and len(resumed["resumed_at"]) == 1
    assert resumed["test_metrics_computed"] is True and resumed["timestamp"] == record["timestamp"]
    assert {f.name for f in out.iterdir()} == {*final_test.OUTPUTS, "LOCK"}
    with runlock.hold(tmp_path / ".run/run.lock", "check"):  # the run lock was released
        pass
    with pytest.raises(RuntimeError, match="LOCK is final"):
        final_test.run_final(True, resume=True)


def test_leftover_lock_tmp_does_not_block_resume(tmp_path, monkeypatch):
    """A stop during the resume bookkeeping leaves LOCK (started, false) and LOCK.tmp."""
    out = _final(tmp_path, monkeypatch)
    original = final_test._train_seed
    def failing(*args):
        raise ValueError("Nonfinite final training loss")
    monkeypatch.setattr(final_test, "_train_seed", failing)
    with pytest.raises(ValueError):
        final_test.run_final(True)
    monkeypatch.setattr(final_test, "_train_seed", original)
    replace = final_test.os.replace
    def stop(src, dest):
        if Path(dest).name == "LOCK":
            raise KeyboardInterrupt
        return replace(src, dest)
    monkeypatch.setattr(final_test.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        final_test.run_final(True, resume=True)
    monkeypatch.setattr(final_test.os, "replace", replace)
    assert {f.name for f in out.iterdir()} == {"LOCK", "LOCK.tmp"} and _lock(out)["attempts"] == 1
    assert final_test.check_final_lock(out / "LOCK", resume=True)["test_metrics_computed"] is False
    with pytest.raises(RuntimeError, match="--resume-final"):
        final_test.run_final(True)  # without --resume-final the LOCK still refuses
    final_test.run_final(True, resume=True)
    record = _lock(out)
    assert record["status"] == "done" and record["attempts"] == 2 and len(record["resumed_at"]) == 1
    assert {f.name for f in out.iterdir()} == {*final_test.OUTPUTS, "LOCK"}


def test_stop_between_lock_write_and_link_leaves_no_lock(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    link = final_test.os.link
    def stop(src, dest):
        raise KeyboardInterrupt
    monkeypatch.setattr(final_test.os, "link", stop)
    with pytest.raises(KeyboardInterrupt):
        final_test.run_final(True)
    monkeypatch.setattr(final_test.os, "link", link)
    assert not (out / "LOCK").exists()
    assert json.loads((out / "LOCK.tmp").read_text(encoding="utf-8"))["status"] == "started"  # never published
    assert final_test.check_final_lock(out / "LOCK") is None  # a leftover LOCK.tmp alone is no test output
    final_test.run_final(True)
    assert _lock(out)["status"] == "done" and _lock(out)["attempts"] == 1
    assert {f.name for f in out.iterdir()} == {*final_test.OUTPUTS, "LOCK"}


def test_lock_requires_hard_links(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    _no_test_work(monkeypatch)
    def unsupported(src, dest):
        raise OSError("hard links are not supported")
    monkeypatch.setattr(final_test.os, "link", unsupported)
    with pytest.raises(final_test.PreflightError, match="hard link failed.*Nothing was locked or evaluated"):
        final_test.run_final(True)
    assert not list(out.iterdir())


@pytest.mark.parametrize("leftover", ["summary.csv", "final.png", "bootstrap.csv.tmp", "final.png.tmp"])
def test_outputs_without_lock_refuse_a_fresh_start(tmp_path, monkeypatch, leftover):
    out = _final(tmp_path, monkeypatch)
    out.mkdir(parents=True)
    (out / leftover).write_bytes(b"x")
    _no_test_work(monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded final data"))
    message = rf"test outputs exist .*\({re.escape(leftover)}\) although LOCK is missing.*dated entry.*DECISIONS.md"
    for refused in (lambda: final_test.run_final(True), lambda: tune.estimate("T", 1)):
        with pytest.raises(RuntimeError, match=message):
            refused()
    with pytest.raises(SystemExit) as error:
        run.main(["--step", "T", "--final", "--workers", "1", *CONFIRM])
    assert error.value.code == 1
    assert [f.name for f in out.iterdir()] == [leftover]


def test_failure_after_first_test_metric_is_final(tmp_path, monkeypatch):
    """The flag (test evaluation may have started) is set; here one test-period metric completed."""
    out = _final(tmp_path, monkeypatch)
    execute, calls = tune.Policy.execute, []
    def fail_second(policy, *args, **kwargs):
        calls.append(policy)
        if len(calls) == 2:
            raise MemoryError("out of memory")
        return execute(policy, *args, **kwargs)
    monkeypatch.setattr(tune.Policy, "execute", fail_second)
    with pytest.raises(MemoryError):
        final_test.run_final(True)
    assert len(calls) == 2  # the first test-period execution completed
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
    ("tmp+lock_tmp", r"LOCK is final: test outputs exist \(final.png.tmp\)"),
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
    elif case == "tmp+lock_tmp":  # LOCK.tmp is ignored, other temp files still count
        (out / "final.png.tmp").write_bytes(b"png")
        (out / "LOCK.tmp").write_text("{", encoding="utf-8")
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
        run.main(["--step", "T", "--final", "--resume-final", "--workers", "1", *CONFIRM])
    assert error.value.code == 1
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def _started_lock(out, spec, **changes):
    """A resumable LOCK (started, no test metric) written for the identity of champion L7, with changes."""
    record = dict(status="started", **final_test.identity("L7", spec), test_metrics_computed=False,
                  attempts=1, resumed_at=[])
    record.update(changes)
    out.mkdir(parents=True, exist_ok=True)
    (out / "LOCK").write_text(json.dumps(record), encoding="utf-8")
    return out / "LOCK"


def test_resume_refuses_a_different_champion(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    _, spec = ladder.final_champion()
    lock = _started_lock(out, spec, champion_step="L6")
    before = lock.read_bytes()
    _no_test_work(monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded final data"))
    with pytest.raises(RuntimeError, match=r"LOCK is final: it was written for L6.*not for L7 \(differs: champion_step\)"):
        final_test.run_final(True, resume=True)
    assert lock.read_bytes() == before and _lock(out)["attempts"] == 1


@pytest.mark.parametrize("field", ["champion_step", "spec_hash", "selection_sha256", "manifest_id"])
def test_lock_records_and_resume_checks_the_identity(tmp_path, monkeypatch, capsys, field):
    """The LOCK binds champion step, spec, selection.json bytes and manifest; a mismatch is refused first."""
    out = _final(tmp_path, monkeypatch)
    _, spec = ladder.final_champion()
    original = final_test._train_seed
    def stop(*args):
        raise ValueError("Nonfinite final training loss")
    monkeypatch.setattr(final_test, "_train_seed", stop)
    with pytest.raises(ValueError):
        final_test.run_final(True)  # a resumable LOCK written by a real (failed) start
    monkeypatch.setattr(final_test, "_train_seed", original)
    record = _lock(out)
    assert {k: record[k] for k in ("champion_step", "spec_hash", "selection_sha256", "manifest_id")} == \
        final_test.identity("L7", spec)
    assert record["status"] == "started" and record["test_metrics_computed"] is False
    if field == "selection_sha256":  # the selection.json bytes changed after the LOCK
        path = ladder.directory("L7") / "selection.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif field == "manifest_id":
        current = manifest.current()
        monkeypatch.setattr(manifest, "current", lambda: {**current, "manifest_id": "f" * 64})
    elif field == "spec_hash":
        changed = {**spec, "strategy.rebalance_weeks": 7}
        monkeypatch.setattr(ladder, "final_champion", lambda: ("L7", changed))
    else:  # another champion step whose selection.json has the same bytes
        (ladder.directory("L8") / "selection.json").parent.mkdir(parents=True)
        shutil.copy(ladder.directory("L7") / "selection.json", ladder.directory("L8") / "selection.json")
        monkeypatch.setattr(ladder, "final_champion", lambda: ("L8", spec))
    before = (out / "LOCK").read_bytes()
    _no_test_work(monkeypatch)
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded final data before the identity check"))
    with pytest.raises(RuntimeError, match=rf"LOCK is final: it was written for L7.*differs: {field}\)"):
        final_test.run_final(True, resume=True)
    assert (out / "LOCK").read_bytes() == before  # attempts and resumed_at untouched
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        run.main(["--step", "T", "--final", "--resume-final", "--workers", "1", *CONFIRM])
    assert error.value.code == 1
    assert f"differs: {field})" in capsys.readouterr().err
    assert (out / "LOCK").read_bytes() == before and {f.name for f in out.iterdir()} == {"LOCK"}


def test_resume_refuses_a_lock_without_identity_fields(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    out.mkdir(parents=True)
    old = dict(status="started", champion_step="L7", test_metrics_computed=False, attempts=1, resumed_at=[])
    (out / "LOCK").write_text(json.dumps(old), encoding="utf-8")
    before = (out / "LOCK").read_bytes()
    monkeypatch.setattr(final_test, "load_daily", lambda **kw: pytest.fail("loaded final data"))
    with pytest.raises(RuntimeError, match=r"LOCK is final: it was written for L7.*differs: spec_hash, selection_sha256, manifest_id"):
        final_test.run_final(True, resume=True)
    assert (out / "LOCK").read_bytes() == before


def test_resume_with_the_same_identity_is_accepted(tmp_path, monkeypatch):
    out = _final(tmp_path, monkeypatch)
    _, spec = ladder.final_champion()
    _started_lock(out, spec)
    final_test.run_final(True, resume=True)
    record = _lock(out)
    assert record["status"] == "done" and record["attempts"] == 2 and len(record["resumed_at"]) == 1
    assert record["selection_sha256"] == ladder.selection_sha256("L7")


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


# runlock imports only the standard library, so a holder process can load it without the project.
HOLDER = ("import os, sys\nsys.path.insert(0, sys.argv[1])\nimport runlock\n"
          "with runlock.hold(sys.argv[2], 'run.py --step L5'):\n"
          "    print('locked', os.getpid(), flush=True)\n"
          "    sys.stdin.readline()\n")


def _holder(path):
    """Another process that holds the run lock until a line arrives on its stdin.

    Returns (process, pid of the interpreter): a venv python.exe may be a redirector with another pid.
    """
    proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(REPO / "src/aif"), str(path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    line = []
    reader = threading.Thread(target=lambda: line.append(proc.stdout.readline()), daemon=True)
    reader.start()
    reader.join(60)  # a stuck start must fail the test, not hang CI
    if reader.is_alive() or not line:
        proc.kill()
        pytest.fail("the lock holder did not report within 60 s")
    word, pid = line[0].split()
    assert word == "locked"
    return proc, int(pid)


def test_run_lock_held_by_another_process_blocks(tmp_path):
    path = tmp_path / ".run/run.lock"
    holder, pid = _holder(path)
    try:
        with pytest.raises(runlock.LockHeld, match=rf"pid {pid} \(run.py --step L5, started "):
            with runlock.hold(path, "run.py --step L6"):
                pytest.fail("acquired a held lock")
        assert json.loads(path.read_text(encoding="utf-8"))["pid"] == pid
    finally:
        holder.communicate("\n", timeout=60)
    assert holder.returncode == 0
    assert path.read_text(encoding="utf-8") == ""  # released and emptied, never deleted
    with runlock.hold(path, "run.py --step L6") as record:
        assert json.loads(path.read_text(encoding="utf-8")) == record and record["pid"] == os.getpid()


def test_dead_holder_leaves_the_lock_free(tmp_path):
    path = tmp_path / ".run/run.lock"
    holder, pid = _holder(path)
    interpreter = psutil.Process(pid)
    interpreter.kill()  # like taskkill /F: no cleanup runs in the holder
    interpreter.wait(timeout=60)
    holder.communicate(timeout=60)
    assert json.loads(path.read_text(encoding="utf-8"))["pid"] == pid  # killed: its details remain
    with runlock.hold(path, "new"):
        assert json.loads(path.read_text(encoding="utf-8"))["command"] == "new"


def test_run_lock_content_does_not_decide(tmp_path):
    path = tmp_path / ".run/run.lock"
    path.parent.mkdir()
    path.write_text("{garbled", encoding="utf-8")  # no holder: free whatever the content
    with runlock.hold(path, "first") as record:
        assert record["command"] == "first" and record["started"]
        with pytest.raises(runlock.LockHeld, match=rf"pid {os.getpid()} \(first"):
            with runlock.hold(path, "second"):  # a second open file in the same process is refused too
                pass
        path.write_text("{garbled", encoding="utf-8")
        with pytest.raises(runlock.LockHeld, match="details are not readable yet"):
            with runlock.hold(path, "second"):
                pass


def test_run_lock_released_on_exception(tmp_path):
    path = tmp_path / ".run/run.lock"
    with pytest.raises(OSError, match="boom"):
        with runlock.hold(path, "x"):
            raise OSError("boom")
    with runlock.hold(path, "y"):
        pass
    assert path.exists()


def test_cli_takes_the_lock_only_for_writing_runs(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    _ungated(monkeypatch)  # the lock refusal, not the clean-tree gate, must stop the real runs below
    path = tmp_path / ".run/run.lock"
    seen = []
    def step(args, p, step, workers):
        seen.append(json.loads(path.read_text(encoding="utf-8"))["command"])
        with pytest.raises(runlock.LockHeld):
            with runlock.hold(path, "probe"):
                pass
        return 0
    monkeypatch.setattr(run, "_run_step", step)
    assert run.main(["--step", "L1", "--dry-run", "--workers", "1"]) == 0
    assert seen == ["run.py --step L1 --dry-run --workers 1"] and path.read_text(encoding="utf-8") == ""
    monkeypatch.setattr(tune, "estimate", lambda *a, **k: dict(
        estimated_wall_seconds=1, fits_remaining=1, selection_fits_remaining=1, evaluation_refits=0,
        seconds_per_fit=1.))
    with runlock.hold(path, "run.py --step L2"):
        for argv in (["--step", "L1", "--workers", "1"], ["--step", "T", "--rehearse", "--workers", "1"],
                     ["--step", "T", "--final", "--workers", "1", *CONFIRM]):
            with pytest.raises(SystemExit) as error:
                run.main(argv)
            assert error.value.code == 1
        assert len(seen) == 1
        assert run.main(["--print-runtime"]) == 0
        assert run.main(["--step", "L1", "--estimate", "--workers", "1"]) == 0
        assert json.loads(path.read_text(encoding="utf-8"))["command"] == "run.py --step L2"


def test_cli_lock_refusal_names_the_other_process(tmp_path, monkeypatch, capsys):
    toy_project(tmp_path, monkeypatch)
    _ungated(monkeypatch)
    holder, pid = _holder(tmp_path / ".run/run.lock")
    try:
        with pytest.raises(SystemExit):
            run.main(["--step", "L1", "--workers", "1"])
    finally:
        holder.communicate("\n", timeout=60)
    err = capsys.readouterr().err
    assert "Another run holds" in err and f"pid {pid} (run.py --step L5" in err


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


# A fresh interpreter in which torch is neither importable nor an installed distribution.
NO_TORCH = """
import importlib.abc, sys
from importlib import metadata
class Missing(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Missing())
version = metadata.version
def fake(name):
    if name == "torch":
        raise metadata.PackageNotFoundError(name)
    return version(name)
metadata.version = fake
sys.path.insert(0, sys.argv[1])
import run
assert "torch" not in sys.modules
sys.exit(run.main(["--print-runtime"]))
"""


def test_missing_torch_gives_the_guidance_message():
    proc = subprocess.run([sys.executable, "-c", NO_TORCH, str(REPO)], capture_output=True, text=True,
                          cwd=REPO, timeout=120)
    assert proc.returncode == 1, proc.stderr
    assert "torch: expected" in proc.stderr and "installed not installed" in proc.stderr
    assert "uv venv .venv --python 3.12" in proc.stderr
    assert "Traceback" not in proc.stderr and "ModuleNotFoundError" not in proc.stderr


# ---- Git stamps ----------------------------------------------------------------------------


def test_git_without_repository_or_binary(tmp_path, monkeypatch):
    # Also isolated when pytest's basetemp is inside the checkout.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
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


# The columns of the previous (fold-based) design; its files cannot be resumed by the nested design.
OLD_COLUMNS = ["step", "stage", "config_id", "config_json", "lr", "weight_decay", "seed", "fold", "val_ce", "train_ce",
               "val_turnover", "best_update", "stopped_update", "flagged_dead", "git_commit", "git_dirty",
               "protocol_hash", "timestamp", "seed_replicated"]


@pytest.mark.parametrize("columns", [OLD_COLUMNS, [c for c in tune.TRIAL_COLUMNS if c != "git_dirty"]])
def test_old_trials_header_is_refused(tmp_path, monkeypatch, columns):
    toy_project(tmp_path, monkeypatch)
    path = tmp_path / "results/trials.csv"
    path.parent.mkdir(parents=True)
    path.write_text(",".join(columns) + "\n", encoding="utf-8")
    monkeypatch.setattr(tune, "inner_fit", lambda *a, **k: pytest.fail("fitted before the header check"))
    monkeypatch.setattr(tune, "outer_fit", lambda *a, **k: pytest.fail("fitted before the header check"))
    with pytest.raises(ValueError, match=r"has the columns.*expected.*written by an older version"):
        tune.run_step("L1", workers=1)
    assert path.read_text(encoding="utf-8") == ",".join(columns) + "\n"
    if columns is OLD_COLUMNS:
        with pytest.raises(ValueError, match=r"columns.*'fold'.*'seed_replicated'"):
            tune.run_step("L1", workers=1)


# ---- Gates of a real run: committed code and the manifest -------------------------------------------


def _gated(tmp_path, monkeypatch):
    """A toy project whose run.main never reaches the work or the run lock; the gates are the real ones."""
    toy_project(tmp_path, monkeypatch)
    ran = []
    monkeypatch.setattr(run, "_run_step", lambda *a: ran.append("step") or 0)
    monkeypatch.setattr(final_test, "run_final", lambda **kw: ran.append("final") or [])
    return ran


REAL_RUNS = [["--step", "L1", "--workers", "1"], ["--step", "T", "--final", "--workers", "1", *CONFIRM],
             ["--step", "T", "--final", "--resume-final", "--workers", "1", *CONFIRM]]


@pytest.mark.real_gate
@pytest.mark.parametrize("dirty", [True, "unknown"])
@pytest.mark.parametrize("argv", REAL_RUNS)
def test_real_runs_are_refused_on_a_dirty_or_unknown_tree(tmp_path, monkeypatch, capsys, argv, dirty):
    ran = _gated(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=dirty))
    monkeypatch.setattr(manifest, "check", lambda: pytest.fail("the manifest was checked on a dirty tree"))
    monkeypatch.setattr(runlock, "hold", lambda *a, **k: pytest.fail("took the run lock on a dirty tree"))
    with pytest.raises(SystemExit) as error:
        run.main(argv)
    assert error.value.code == 1
    assert "git_dirty" in capsys.readouterr().err
    assert ran == [] and not (tmp_path / "results").exists() and not (tmp_path / ".run").exists()


@pytest.mark.real_gate
def test_a_clean_tree_passes_the_gate_and_writes_the_manifest(tmp_path, monkeypatch):
    ran = _gated(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=False))
    assert run.main(["--step", "L1", "--workers", "1"]) == 0
    assert ran == ["step"]
    record = json.loads((tmp_path / "results/manifest.json").read_text(encoding="utf-8"))
    assert record["manifest_id"] == manifest.current()["manifest_id"] and record["history"] == []
    assert run.main(["--step", "L1", "--workers", "1"]) == 0 and ran == ["step", "step"]


@pytest.mark.parametrize("argv", [["--step", "L1", "--dry-run", "--workers", "1"],
                                  ["--step", "T", "--rehearse", "--workers", "1"], ["--print-runtime"], ["--status"],
                                  ["--step", "L1", "--estimate", "--workers", "1"]])
@pytest.mark.real_gate
def test_dry_runs_and_reports_are_not_gated(tmp_path, monkeypatch, argv):
    ran = _gated(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "_status", lambda p: ran.append("status"))
    monkeypatch.setattr(tune, "estimate", lambda *a, **k: dict(
        estimated_wall_seconds=1, fits_remaining=1, selection_fits_remaining=1, evaluation_refits=0,
        seconds_per_fit=1.))
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=True))
    monkeypatch.setattr(manifest, "require_clean", lambda: pytest.fail("gated a run that writes no results"))
    monkeypatch.setattr(manifest, "check", lambda: pytest.fail("bound a run that writes no results"))
    assert run.main(argv) == 0
    assert not (tmp_path / "results/manifest.json").exists()


@pytest.mark.real_gate
@pytest.mark.parametrize("argv", REAL_RUNS)
def test_a_manifest_mismatch_is_refused_under_the_run_lock_before_any_work(tmp_path, monkeypatch, capsys, argv):
    """The manifest is compared while the run lock is held (no second run can write it in between)."""
    ran = _gated(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=False))
    first = manifest.check()  # results/manifest.json of the earlier results
    before = (tmp_path / "results/manifest.json").read_bytes()
    other = {**first, "source_hash": "9" * 64}
    other["manifest_id"] = manifest.identity(other)
    monkeypatch.setattr(manifest, "current", lambda: other)
    held = []
    real_hold = runlock.hold

    @contextlib.contextmanager
    def hold(*a, **k):
        with real_hold(*a, **k):
            held.append(True)
            yield
    monkeypatch.setattr(runlock, "hold", hold)
    with pytest.raises(SystemExit) as error:
        run.main(argv)
    assert error.value.code == 1
    err = capsys.readouterr().err
    assert "manifest" in err and "changed: source_hash" in err and "Protocol amendments" in err
    assert held == [True] and ran == [] and (tmp_path / "results/manifest.json").read_bytes() == before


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


def _launch(tmp_path, arguments, answer=None, console=False, stdin=""):
    """Run the launcher with Start-Process (and optionally Read-Host) stubbed.

    By default standard input is a pipe carrying `stdin` (redirected). With console=True PowerShell
    gets its own hidden console, so standard input is not redirected, as for a person at a terminal;
    its output then goes through a file.
    """
    shell = shutil.which("powershell") or shutil.which("pwsh")
    prompt = "" if answer is None else (
        "function Read-Host { param($Prompt) Add-Content asked.txt $Prompt; '%s' }" % answer)
    body = f"""
    {prompt}
    function Start-Process {{ param($FilePath, $ArgumentList) Add-Content startargs.txt ($ArgumentList -join '|'); throw 'injected launch failure' }}
    try {{ & ./scripts/run.ps1 {arguments}; Write-Output "exit=$LASTEXITCODE" }}
    catch {{ Write-Output $_.Exception.Message }}
    """
    if console:
        log = tmp_path / "launch.txt"
        log.unlink(missing_ok=True)
        command = f"& {{ {body} }} *>&1 | Out-File -Encoding utf8 launch.txt"
        subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command], cwd=tmp_path,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True, timeout=120)
        out = log.read_text(encoding="utf-8-sig")
    else:
        out = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", body], cwd=tmp_path,
                             input=stdin, capture_output=True, text=True, check=True, timeout=120).stdout
    calls = tmp_path / "calls.txt"
    return out, calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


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
        out, calls = _launch(root, arguments, answer=wrong, console=True)
        assert "exit=1" in out and "nothing was run" in out and calls == []
        assert not (root / ".run").exists()
    assert len((root / "asked.txt").read_text(encoding="utf-8").splitlines()) == 3
    out, calls = _launch(root, arguments, answer="RUN FINAL TEST", console=True)
    assert "injected launch failure" in out and "standard input is redirected" not in out
    expected = "run.py --step T --workers 1 --final" + (" --resume-final" if "ResumeFinal" in arguments else "")
    assert calls == [expected + " --estimate"]
    started = (root / "startargs.txt").read_text(encoding="utf-8").strip()
    assert started.endswith('--final|--confirm|"RUN FINAL TEST"') or started.endswith('--resume-final|--confirm|"RUN FINAL TEST"')


@pytest.mark.parametrize("arguments", ["-Step T -Final -Workers 1", "-Step T -Final -Yes -Workers 1",
                                       "-Step T -Final -ResumeFinal -Yes -Workers 1"])
def test_launcher_final_refuses_redirected_input(tmp_path, venv, arguments):
    root = _project(tmp_path, venv)
    for answer in (None, "RUN FINAL TEST"):  # the real prompt, and a stub that would confirm
        out, calls = _launch(root, arguments, answer=answer, stdin="RUN FINAL TEST\n")
        assert "The final test must be confirmed at an interactive console (standard input is redirected)." in out
        assert "exit=1" in out and calls == []
        assert not (root / "asked.txt").exists() and not (root / ".run").exists()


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
    old = time.time() - 60
    pid.write_text("", encoding="ascii")  # just created by a start that has not written its pid yet
    ahead = time.time() + 3600
    os.utime(pid, (ahead, ahead))  # "young" however slowly PowerShell starts on CI
    out, _ = _launch(root, "-Stop")
    assert "A run is starting; try -Stop again in a few seconds." in out and "exit=1" in out and pid.exists()
    for content in ("", "garbage\r\n"):
        pid.write_text(content, encoding="ascii")
        os.utime(pid, (old, old))  # an empty file older than 5 s is stale; garbage is stale at any age
        out, _ = _launch(root, "-Stop")
        assert "exit=0" in out and "does not contain a process id" in out and not pid.exists()
    pid.write_text("garbage", encoding="ascii")
    out, _ = _launch(root, "-Stop")
    assert "exit=0" in out and not pid.exists()
    pid.write_text("", encoding="ascii")  # just created by another start
    os.utime(pid, (ahead, ahead))
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert "Another start is in progress" in out and pid.exists() and calls == []
    os.utime(pid, (old, old))
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert "Removing stale .run/pid" in out and "injected launch failure" in out and len(calls) == 1
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    pid.write_text(str(finished.pid), encoding="ascii")
    out, calls = _launch(root, "-Step L1 -Workers 1")
    assert f"process {finished.pid} is no longer running" in out and not pid.exists() and len(calls) == 2


def test_final_needs_explicit_confirmation_argument(tmp_path, monkeypatch):
    """run.py --step T --final is refused without --confirm "RUN FINAL TEST", before any lock or data access."""
    monkeypatch.syspath_prepend(str(ladder.ROOT))
    import run
    called = []
    monkeypatch.setattr(final_test, "run_final", lambda **kw: called.append(kw) or [])
    monkeypatch.setattr(runlock, "hold", lambda *a, **k: pytest.fail("took the run lock without confirmation"))
    for extra in ([], ["--confirm", "run final test"], ["--confirm", "RUN FINAL TEST "], ["--confirm", ""],
                  ["--resume-final"]):
        with pytest.raises(SystemExit) as error:
            run.main(["--step", "T", "--final", "--workers", "1", *extra])
        assert error.value.code == 2
    with pytest.raises(SystemExit) as error:  # --confirm without --final is a mistake, not a bypass
        run.main(["--step", "T", "--rehearse", "--workers", "1", *CONFIRM])
    assert error.value.code == 2
    assert called == []


# ---- A decided step is never re-run (C4) ------------------------------------------------------


def _tree(root):
    """Every file under results/ plus DECISIONS.md, as bytes (the tree a re-run must leave alone)."""
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted((root / "results").rglob("*"))
             if p.is_file()}
    files["docs/DECISIONS.md"] = (root / "docs/DECISIONS.md").read_bytes()
    return files


def _decided(tmp_path, monkeypatch, outcome, stub_search=True):
    """A toy project with L0, L1 (root) decided and L2 recorded as ``outcome``; no step may do any work."""
    from test_ladder import _select
    toy_project(tmp_path, monkeypatch)
    _ungated(monkeypatch)
    _select("L0", None, [10] * 5)
    ladder.decide("L0")
    _select("L1", "L0", [1, 2, 7, 9, 10])
    ladder.decide("L1")
    if outcome == "not applicable":
        ladder.record_not_applicable("L2", "no effect for this champion")
    elif outcome != "root":
        _select("L2", "L1", [2, 3, 9, 9, 10] if outcome == "kept" else [9, 9, 7, 8, 8])
        assert ladder.decide("L2")["decision"] == outcome
    if stub_search:
        monkeypatch.setattr(tune, "run_step", lambda *a, **k: pytest.fail("a decided step was searched again"))
    monkeypatch.setattr("aif.evaluate.evaluate_step", lambda *a, **k: pytest.fail("a decided step was re-evaluated"))
    monkeypatch.setattr(ladder, "decide", lambda *a, **k: pytest.fail("a decided step was decided again"))
    return "L1" if outcome == "root" else "L2"


@pytest.mark.parametrize("outcome", ["root", "kept", "reverted", "not applicable"])
def test_a_decided_step_is_reported_and_nothing_is_written(tmp_path, monkeypatch, capsys, outcome):
    step = _decided(tmp_path, monkeypatch, outcome)
    before = _tree(tmp_path)
    assert run.main(["--step", step, "--workers", "1"]) == 0
    assert f"{step} already decided: {outcome}" in capsys.readouterr().out
    assert _tree(tmp_path) == before
    assert run.main(["--step", step, "--workers", "1"]) == 0 and _tree(tmp_path) == before  # and again


def test_an_edited_selection_of_a_decided_step_is_refused(tmp_path, monkeypatch, capsys):
    step = _decided(tmp_path, monkeypatch, "reverted")
    path = tmp_path / f"results/{step}/selection.json"
    path.write_bytes(path.read_bytes().replace(b"fold_val_ce", b"fold_val_ce ", 1))
    before = _tree(tmp_path)
    with pytest.raises(SystemExit) as error:
        run.main(["--step", step, "--workers", "1"])
    assert error.value.code == 1
    err = capsys.readouterr().err
    assert "differs from the version decided" in err and "already decided" not in err
    assert _tree(tmp_path) == before


def test_tune_run_step_refuses_a_decided_step(tmp_path, monkeypatch):
    step = _decided(tmp_path, monkeypatch, "kept", stub_search=False)
    monkeypatch.setattr(tune, "_context", lambda *a, **k: pytest.fail("reached the run"))
    before = _tree(tmp_path)
    with pytest.raises(ladder.LadderError, match="already decided"):
        tune.run_step(step, workers=1)
    assert _tree(tmp_path) == before


def test_a_dry_run_of_a_decided_step_still_runs(tmp_path, monkeypatch, capsys):
    step = _decided(tmp_path, monkeypatch, "kept")
    calls = []
    monkeypatch.setattr(tune, "run_step", lambda s, **k: calls.append(("search", s, k["dry_run"])) or dict(
        score=0.1, n_configs_step=2))
    monkeypatch.setattr("aif.evaluate.evaluate_step", lambda s, **k: calls.append(("evaluate", s, k["dry_run"])))
    before = _tree(tmp_path)
    assert run.main(["--step", step, "--dry-run", "--workers", "1"]) == 0
    assert calls == [("search", step, True), ("evaluate", step, True)]
    out = capsys.readouterr().out
    assert f"{step} dry run" in out and "already decided" not in out
    assert _tree(tmp_path) == before  # the stubs wrote nothing; a decided row is untouched by a dry run
