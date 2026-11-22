"""Registered sensitivities preserve targets, chronological fitting and continuous turnover."""

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.evaluation import robustness
from aatc.models.static import fit_static

pytestmark = pytest.mark.integration


def test_cost_repricing_and_concentration():
    positions = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]])
    R = np.array([[0.1, -0.1, 0.0, 0.0], [0.02, 0.04, 0.0, 0.0], [-0.01, 0.01, 0.0, 0.0]])
    low, high = [robustness.rescore(positions, R, bp) for bp in (2, 10)]
    assert np.all(high["net_returns"] <= low["net_returns"])
    np.testing.assert_array_equal(high["turnover"], low["turnover"])
    assert high["turnover"][0] == 0 and high["turnover"][1] == 2
    # Last period must use the prior portfolio's drift, not another first-period reset.
    assert high["turnover"][2] == 1
    stats, top, bottom = robustness.concentration(np.array([0.01, -0.03, 0.02, -0.01]), 1)
    assert top.tolist() == [2] and bottom.tolist() == [1]
    assert stats["total_paired_return_sum"] == pytest.approx(-0.01)
    assert stats["top_share"] == pytest.approx(-2)


@pytest.mark.slow
def test_weekday_static_train_exits_and_future_poisoning(synthetic_market, monkeypatch):
    from conftest import poison_after

    config = load_protocol()
    config = config.model_copy(
        update={
            "walkforward": config.walkforward.model_copy(
                update={"first_test_year": 2011, "last_test_year": 2012}
            ),
            "training": config.training.model_copy(
                update={
                    "static_optimal": config.training.static_optimal.model_copy(update={"steps": 4})
                }
            ),
        }
    )
    seen = []

    def capture(Q, R, c, lambda_):
        seen.append((Q.numpy().copy(), R.numpy().copy()))
        return fit_static(Q, R, c, lambda_)

    monkeypatch.setattr(robustness, "fit_static", capture)
    market = synthetic_market(8)
    data, positions, anchors = robustness.weekday_paths(market, config, 0, 0.4)
    first_train = seen[0]
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(data["exit"][:-1]), pd.DatetimeIndex(data["execution"][1:])
    )
    assert set(positions) == {
        "static_optimal",
        "ew",
        "sleeve_A",
        "sleeve_B",
        "sleeve_C",
        "spy",
        "60_40",
        "risk_matched",
    }
    assert all(a["train_last_exit"] <= a["train_end"] < f"{a['year']}-01-01" for a in anchors)
    for value in positions.values():
        np.testing.assert_allclose(value.sum(-1), 1, atol=1e-12, rtol=0)
    poisoned = poison_after(market, "2010-12-31")
    _, _, later = robustness.weekday_paths(poisoned, config, 0, 0.4)
    np.testing.assert_array_equal(first_train[0], seen[2][0])
    np.testing.assert_array_equal(first_train[1], seen[2][1])
    assert anchors[0] == later[0]
