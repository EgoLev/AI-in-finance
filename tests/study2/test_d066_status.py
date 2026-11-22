"""Missing session end is unknown, never fabricated as zero-duration complete timing."""

import pytest

from aatc.study2.artifacts import publish_json
from aatc.study2.status import describe

pytestmark = pytest.mark.unit


def test_lost_session_timing_is_a_lower_bound_and_status_is_read_only(tmp_path):
    folder = tmp_path / "results/study2/runs/example"
    start = folder / "sessions/a/start.json"
    publish_json(start, dict(pid=1, start_utc="2000-01-01T00:00:00+00:00"))
    ending = folder / "sessions/b/end.json"
    publish_json(ending.parent / "start.json", dict(pid=2, start_utc="2000-01-02T00:00:00+00:00"))
    publish_json(ending, dict(wall_seconds=12.5, elapsed_is_lower_bound=False))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}
    value = describe(
        folder, [dict(unit=dict(year=2013)), dict(unit=dict(year=2013, reference=True))]
    )
    assert value["elapsed_wall_seconds"] == 12.5
    assert value["elapsed_is_lower_bound"] and not value["active"]
    assert value["completed_by_fold"] == {"2013": 1}
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
