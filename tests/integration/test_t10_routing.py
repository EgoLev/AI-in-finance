"""Exercise the production T10 route entirely with a synthetic market and tiny frozen fixture."""

from types import SimpleNamespace

import pytest

from aatc import walkforward as wf
from aatc.config import load_protocol
from aatc.execution import GIB

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_production_route_uses_live_measured_pools_and_logs_eta(tmp_path, monkeypatch):
    # No snapshot/OOS observations are loaded, and no production results directory is touched.
    config = wf.mini_design(load_protocol())
    calibration = config.calibration.model_copy(update={"n_jobs": 1})
    config = config.model_copy(update={"calibration": calibration})
    digest = wf.check_protocol(wf.Path("configs/protocol.yaml"))[1]
    monkeypatch.setattr(wf, "check_protocol", lambda path: (config, digest))
    monkeypatch.setattr(wf, "load_snapshot", lambda path: wf.synthetic_market(config))
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    monkeypatch.setattr(
        wf.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * GIB, total=16 * GIB)
    )
    original = wf.measured_execution
    plans = []

    def measure(year, rows, ceiling):
        plan = original(year, rows, ceiling)
        plans.append((year, plan))
        return plan

    monkeypatch.setattr(wf, "measured_execution", measure)
    root = tmp_path / "runs"
    reference = wf.run_walkforward(root=root, workers=1, fold=2013)
    run_id = wf.start_t10(root=root, reference=root / reference)
    status = wf.t10_status(root)
    assert status["run_id"] == run_id and status["complete"]
    assert {year for year, _ in plans} == {2013, 2014, 2015}
    assert all(plan.available_bytes == 8 * GIB and plan.workers == 1 for _, plan in plans)
    assert wf.remaining_runtime(root / run_id, 8 * GIB) >= 0
