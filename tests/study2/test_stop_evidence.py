"""Committed hard-stop evidence remains faithful to the registered criterion; no fits or retries."""

import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration


def test_committed_risk_failure_and_no_refit_replay_agree():
    directory = Path("docs/study2/evidence")
    evidence = json.loads((directory / "risk-linear.json").read_text("utf-8"))
    replay = json.loads((directory / "risk-linear-replay.json").read_text("utf-8"))
    failed = evidence["BLOCKED.json"]
    assert evidence["status"]["state"] == "blocked"
    assert evidence["status"]["done"] == evidence["status"]["total"] == 20
    assert failed == replay["failed_gate"]
    assert replay["model_fits_performed"] == 0
    assert replay["partial_outputs_used"] is False
    assert replay["maximum_absolute_replay_error"] == 0
    for variant in ("A1a", "A1b"):
        values = np.array(failed[variant]["deltas"])
        assert len(values) == 20
        assert values.mean() == failed[variant]["mean_delta_CEQ"]
        assert values.std(ddof=1) / np.sqrt(20) == failed[variant]["SE"]
    assert failed["A1a"]["mean_delta_CEQ"] <= 2 * failed["A1a"]["SE"]
    assert not failed["A1b"]["mean_delta_CEQ"] > 2 * failed["A1b"]["SE"]
    assert failed["passed"] is False


def test_forecaster_failure_kept_and_har_is_only_predeclared_fallback():
    evidence = json.loads(Path("docs/study2/evidence/forecaster-control.json").read_text("utf-8"))
    choice = evidence["DONE.json"]
    assert choice["synthetic_passed"] is False
    assert choice["forecaster"] == "HAR-RV"
    assert choice["mean_QLIKE_improvement"] <= 2 * choice["SE"]
    assert len(evidence["units"]) == 20
