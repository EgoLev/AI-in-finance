"""Synthetic-input tests of the read-only Study 2 integrity audit helpers (no real run data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/study2_eval/integrity.py"


@pytest.fixture(scope="module")
def integrity():
    spec = importlib.util.spec_from_file_location("study2_integrity_audit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_unit(folder: Path, name: str, *, lie: bool = False, extra: bool = False) -> None:
    directory = folder / "units" / name
    directory.mkdir(parents=True)
    unit = {"id": name, "year": 2013}
    np.savez(
        directory / "arrays.npz", x=np.arange(3), __metadata__=np.array(json.dumps({"unit": unit}))
    )
    from aatc.study2.seal import digest

    sha = "0" * 64 if lie else digest(directory / "arrays.npz")
    (directory / "complete.json").write_text(json.dumps({"unit": unit, "arrays_sha256": sha}))
    if extra:
        (directory / "stray.tmp").write_text("x")


def test_unit_audit_accepts_sound_units(integrity, tmp_path):
    make_unit(tmp_path, "2013-a")
    make_unit(tmp_path, "2013-b")
    result = integrity.unit_audit(tmp_path)
    assert result["count"] == 2 and result["problems"] == []
    assert sorted(result["hashes"]) == ["2013-a", "2013-b"]


def test_unit_audit_flags_hash_mismatch_and_stray_file(integrity, tmp_path):
    make_unit(tmp_path, "2013-a", lie=True)
    make_unit(tmp_path, "2013-b", extra=True)
    problems = integrity.unit_audit(tmp_path)["problems"]
    assert any("2013-a: hash mismatch" in p for p in problems)
    assert any("2013-b: files" in p for p in problems)


def write_session(folder: Path, name: str, start: str, end: str | None, wall: float = 0.0) -> None:
    directory = folder / "sessions" / name
    directory.mkdir(parents=True)
    (directory / "start.json").write_text(json.dumps({"start_utc": start, "host": "h"}))
    if end:
        data = {"end_utc": end, "wall_seconds": wall, "elapsed_is_lower_bound": False}
        (directory / "end.json").write_text(json.dumps(data))


def test_session_audit_sums_wall_time_and_counts_resumes(integrity, tmp_path):
    (tmp_path / "progress.log").write_text(
        json.dumps({"utc": "2026-01-01T02:00:00+00:00", "unit": "u"}) + "\n"
    )
    write_session(tmp_path, "a", "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00", 3600.0)
    write_session(tmp_path, "b", "2026-01-01T01:30:00+00:00", None)
    result = integrity.session_audit(tmp_path)
    assert result["count"] == 2 and result["resumes"] == 1
    assert result["total_is_lower_bound"] is True
    assert result["total_wall_seconds"] == pytest.approx(3600.0 + 1800.0)


def test_session_audit_exact_when_every_session_ended(integrity, tmp_path):
    (tmp_path / "progress.log").write_text("")
    write_session(tmp_path, "a", "2026-01-01T00:00:00+00:00", "2026-01-01T00:10:00+00:00", 600.0)
    result = integrity.session_audit(tmp_path)
    assert result["resumes"] == 0 and result["total_is_lower_bound"] is False


def test_hash_inventory_reports_missing_extra_and_wrong(integrity, tmp_path):
    from aatc.study2.seal import digest

    (tmp_path / "a.json").write_text("a")
    (tmp_path / "b.json").write_text("b")
    (tmp_path / "hashes.json").write_text("{}")
    recorded = {"a.json": digest(tmp_path / "a.json"), "b.json": "1" * 64, "gone.json": "2" * 64}
    result = integrity.hash_inventory(tmp_path, recorded, {"hashes.json"})
    assert result["missing"] == ["gone.json"]
    assert result["wrong"] == ["b.json"]
    assert result["extra"] == []


def test_audit_records_failed_check_as_finding(integrity):
    audit = integrity.Audit()
    assert audit.check("s", "equal", 1, 1) is True
    assert audit.check("s", "unequal", 1, 2, paths=["p"]) is False
    assert audit.all_passed is False
    report = audit.report()
    assert report["checks_total"] == 2 and report["checks_failed"] == 1
    assert report["findings"][0]["paths"] == ["p"]
    assert report["runs"]["s"]["checks"][1]["passed"] is False
