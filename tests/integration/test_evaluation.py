"""Synthetic saved-path evaluation, exclusion reporting and hard-stop preservation."""

import json

import numpy as np
import pytest
import torch

from aatc.config import load_protocol
from aatc.evaluation import primary
from aatc.evaluation.metrics import paired_estimands
from aatc.portfolio.simulator import combine, simulate

pytestmark = pytest.mark.integration


def test_risk_free_uses_decision_quote_and_actual_days(synthetic_market, monkeypatch):
    import pandas as pd

    market = synthetic_market()
    config = load_protocol()
    decision = pd.Timestamp("2010-05-07")
    quote = float(market.frame("^IRX").loc[decision, "Close"])
    monkeypatch.setattr(primary, "load_snapshot", lambda _: market)
    data = {
        "decision": np.array([decision], dtype="datetime64[ns]"),
        "execution": np.array(["2010-05-10"], dtype="datetime64[ns]"),
        "exit": np.array(["2010-05-18"], dtype="datetime64[ns]"),
    }
    actual = primary.risk_free(data, config)
    np.testing.assert_allclose(actual, [(1 + quote / 100) ** (8 / 365) - 1], rtol=0, atol=1e-12)


def test_hard_stops_have_strict_boundaries():
    primary.check_deltas({"a": 0.5, "excluded": float("nan")})
    primary.check_percentiles(np.array([99.0, 0.0]))
    with pytest.raises(primary.SuspiciousResultError):
        primary.check_deltas({"individual_seed": np.nextafter(0.5, 1.0)})
    with pytest.raises(primary.SuspiciousResultError):
        primary.check_percentiles(np.array([0.0, np.nextafter(99.0, 100.0)]))


@pytest.mark.parametrize("stop", [False, True])
def test_saved_path_writer_exclusions_and_no_overwrite(tmp_path, monkeypatch, stop):
    config = load_protocol()
    evaluation = config.evaluation.model_copy(
        update={
            "bootstrap": config.evaluation.bootstrap.model_copy(update={"draws": 40}),
            "placebo": config.evaluation.placebo.model_copy(update={"n": 10}),
        }
    )
    config = config.model_copy(update={"evaluation": evaluation})
    rng = np.random.default_rng(10)
    R = rng.normal(0.001, 0.01, (30, 4))
    dates = np.arange("2013-01-07", "2013-08-12", dtype="datetime64[7D]").astype("datetime64[ns]")[
        :31
    ]
    Q = np.tile(np.eye(3, 4), (30, 1, 1))
    data = {
        "R": R,
        "Q": Q,
        "execution": dates[:-1],
        "exit": dates[1:],
        "decision": dates[:-1] - np.timedelta64(3, "D"),
    }
    names = (
        "ew",
        "static_optimal",
        "linear_ensemble",
        "mlp_ensemble",
        "transformer_ensemble",
        "linear_flat_ensemble",
    )
    allocs = {name: np.tile([1.0, 0.0, 0.0], (30, 1)) for name in names}
    positions = {
        name: combine(torch.tensor(a), torch.tensor(Q)).numpy() for name, a in allocs.items()
    }
    folder = tmp_path / "results/runs/synthetic"
    fold = folder / "folds/2013"
    fold.mkdir(parents=True)
    (fold / "anchor.json").write_text(json.dumps({"allocation": [1.0, 0.0, 0.0]}), encoding="utf-8")
    (folder / "completion.json").write_text("{}", encoding="utf-8")
    np.savez(fold / "allocations.npz", **allocs)
    np.savez(fold / "test.npz", Q=Q)
    (folder / "stitched/returns").mkdir(parents=True)
    np.savez(folder / "stitched/positions.npz", **positions)
    for name, weights in positions.items():
        result = simulate(torch.tensor(weights), torch.tensor(R), 0.0005)
        np.savez(
            folder / f"stitched/returns/{name}.npz",
            net_returns=result.net_returns.numpy(),
            turnover=result.turnover.numpy(),
            costs=result.costs.numpy(),
        )
    manifest = {"protocol_hash": "test", "data_hash": "test", "git_sha": "abc"}
    monkeypatch.setattr(primary, "load_run", lambda _: (config, manifest, {"years": [2013]}, data))
    monkeypatch.setattr(primary, "risk_free", lambda *_: np.zeros(30))
    base = paired_estimands(R[:, 0], np.zeros(30), 52, 0.5)
    null = np.tile(base, (10, 1)) + np.linspace(-0.1, 0.1, 10)[:, None]
    if stop:
        null = np.tile(base - 1, (10, 1))
    monkeypatch.setattr(primary, "placebo_null", lambda *_: null)
    monkeypatch.chdir(tmp_path)
    if stop:
        with pytest.raises(primary.SuspiciousResultError):
            primary.write_primary("synthetic")
        assert (tmp_path / "results/final/BLOCKED.json").exists()
        assert not (tmp_path / "results/final/primary.json").exists()
    else:
        result = primary.write_primary("synthetic")
        assert result["delta_sharpe"] == 0 and result["placebo_percentiles"] == [50.0, 50.0]
        import pandas as pd

        table = pd.read_csv(tmp_path / "results/final/ladder.csv")
        assert table.loc[table.policy == "linear_ensemble", "vertex_share"].iloc[0] == 1
        excluded = table[table.status == "excluded"]
        assert set(excluded.policy) == {"mlp_flat", "lstm"}
        assert excluded.sharpe.isna().all() and excluded.vertex_share.isna().all()
    for csv in (tmp_path / "results/final").glob("*.csv"):
        assert b"\r\n" not in csv.read_bytes(), csv.name
    with pytest.raises(FileExistsError):
        primary.write_primary("synthetic")
