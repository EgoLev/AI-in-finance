"""Synthetic publication/inference completion, exact coverage and A1a-only opening receipt."""

from pathlib import Path

import numpy as np
import pytest

from aatc.config import load_protocol
from aatc.schedule import build_schedule
from aatc.study2 import production
from aatc.study2.artifacts import publish_json, write_arrays
from aatc.study2.inputs import draft
from aatc.study2.seal import digest
from aatc.study2.walk import walk_units

pytestmark = pytest.mark.integration


def test_complete_publication_resumes_and_binds_primary_receipt(
    tmp_path, monkeypatch, synthetic_market
):
    config = load_protocol()
    config = config.model_copy(
        update={
            "walkforward": config.walkforward.model_copy(
                update={"first_test_year": 2011, "last_test_year": 2012}
            ),
            "evaluation": config.evaluation.model_copy(
                update={"bootstrap": config.evaluation.bootstrap.model_copy(update={"draws": 31})}
            ),
        }
    )
    spec = draft(Path.cwd())
    spec["data"]["cutoff"] = "2012-12-31"
    market = synthetic_market(64)
    schedule = build_schedule(market.calendar, config.schedule.primary_weekday)
    schedule = schedule.loc[
        schedule["evaluable"] & schedule["execution"].dt.year.isin([2011, 2012])
    ]
    monkeypatch.setattr(production, "load_protocol", lambda: config)
    monkeypatch.setattr(production, "draft", lambda root: spec)
    monkeypatch.setattr(production, "load_primary", lambda root, until: market._frames)
    monkeypatch.setattr(production, "freeze_proof", lambda root: dict(commit="synthetic-freeze"))
    # Inference plumbing only: the registered placebo generator has its own original hand tests.
    monkeypatch.setattr(production, "placebo_null", lambda *args: np.tile([100.0, 100.0], (8, 1)))
    actual = []
    rng = np.random.default_rng(73)
    yearly = {}
    for year in (2011, 2012):
        dates = schedule.loc[schedule["execution"].dt.year == year]
        n = len(dates)
        yearly[year] = dict(
            allocations=np.full((n, 3), 1 / 3),
            sleeves=np.broadcast_to(np.eye(4)[:3], (n, 3, 4)),
            returns=rng.normal(0.001, 0.01, (n, 4)),
            normalizer_mean=np.zeros(35),
            normalizer_std=np.ones(35),
            **{
                key: dates[key].to_numpy(dtype="datetime64[ns]").astype(np.int64)
                for key in ("decision", "execution", "exit")
            },
        )
    for step, years in (("scratch-A1a", [2011]), ("A1a", [2011, 2012])):
        for unit in walk_units(spec, "A1a", years):
            folder = tmp_path / "results/study2/runs" / step / "units" / unit["id"]
            write_arrays(tmp_path, folder / "arrays.npz", yearly[unit["year"]], dict(step=step))
            record = dict(unit=unit, arrays_sha256=digest(folder / "arrays.npz"))
            publish_json(folder / "complete.json", record)
            if step == "A1a":
                actual.append(record)
    result = production.finish_walk(tmp_path, "A1a", actual)
    assert result["passed"] and len(result["unit_hashes"]) == 42
    np.testing.assert_allclose(result["primary_CI"], np.zeros((2, 2)), atol=1e-12)
    assert production.finish_walk(tmp_path, "A1a", actual) == result
    folder = tmp_path / "results/study2/runs/A1a"
    publish_json(folder / "DONE.json", result)
    production.primary_receipt(tmp_path)
    import json

    receipt = json.loads((tmp_path / "results/study2/primary_complete.json").read_text())
    assert receipt["variants"] == {"A1a": "complete"}
    assert receipt["artifact_sha256"] == digest(folder / "summary.json")
    (folder / "stitched.npz").write_bytes(b"tampered synthetic artifact")
    with pytest.raises(ValueError, match="stitched output hash differs"):
        production.finish_walk(tmp_path, "A1a", actual)
