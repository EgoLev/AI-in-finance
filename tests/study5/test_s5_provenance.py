"""Unit provenance and resume checks."""

from dataclasses import replace

import numpy as np
import pytest

from aatc.study5 import provenance
from aatc.study5 import runner as runner_mod
from aatc.study5.runner import RunSpec, execute
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_repo_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "repository_state", lambda: ("a" * 40, False))


def test_resume_stamps_and_rejects_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "current_git_sha", lambda: "a" * 40)
    calls = []

    def calculate(unit):
        calls.append(unit)
        return {"x": np.array([1])}, {}

    units = [Unit("task", 2000, "all", i) for i in range(2)]
    spec = RunSpec("test", units, calculate, 1024, 1, lock_hash="lock")
    execute(replace(spec, units=units[:1]), tmp_path, 1)
    store = UnitStore(tmp_path)
    path = tmp_path / units[0].relative_path
    before = path.read_bytes()
    assert store.read(units[0])[1] == {"git_sha": "a" * 40, "lock_sha256": "lock"}
    execute(spec, tmp_path, 1)
    assert calls == units
    calls.clear()
    for changed_sha, changed_spec in [
        ("b" * 40, spec),
        ("a" * 40, replace(spec, lock_hash="other")),
    ]:
        monkeypatch.setattr(provenance, "current_git_sha", lambda sha=changed_sha: sha)
        with pytest.raises(provenance.ProvenanceError) as error:
            execute(changed_spec, tmp_path, 1)
        assert units[0].unit_id in str(error.value)
        assert f"delete {provenance._shown(tmp_path)}/ and start" in str(error.value)
        assert not calls and path.read_bytes() == before


def test_unstamped_and_reserved_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "current_git_sha", lambda: "sha")
    unit = Unit("task", 2000, "all", 0)
    spec = RunSpec("test", [unit], lambda _: ({"x": np.array([1])}, {}), 1024, 1)
    execute(replace(spec, units=[]), tmp_path, 1)
    UnitStore(tmp_path).write(unit, {"x": np.array([1])}, {})
    with pytest.raises(provenance.ProvenanceError):
        execute(spec, tmp_path, 1)
    bad = replace(spec, function=lambda _: ({"x": np.array([1])}, {"git_sha": "fake"}))
    with pytest.raises(ValueError, match="reserved"):
        execute(bad, tmp_path / "bad", 1)


def test_lock_hash_normalizes_newlines(tmp_path):
    path = tmp_path / "configs" / "study5.lock"
    with pytest.raises(ValueError):
        provenance.lock_sha256(tmp_path)
    path.parent.mkdir()
    path.write_bytes(b"a\nb\n")
    digest = provenance.lock_sha256(tmp_path)
    path.write_bytes(b"a\r\nb\r\n")
    assert provenance.lock_sha256(tmp_path) == digest
