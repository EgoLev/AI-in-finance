"""Hand accounting/forecast cases and actual trained-state poisoning, without real OOS fits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aatc.config import load_protocol
from aatc.portfolio.simulator import combine, simulate
from aatc.study2.accounting import engine
from aatc.study2.artifacts import read_arrays, write_arrays
from aatc.study2.forecaster import ForecastSpec, Pool, Volatility, ewma, fit_volatility, qlike
from aatc.study2.inputs import breadth_signals, capped_inverse
from aatc.study2.policy import Policy, fit_policy
from aatc.study2.seal import digest
from aatc.study2.workflow import control_data, plan, validation_loss

pytestmark = pytest.mark.unit


def test_original_code_objects_unchanged_and_hand_five_asset_accounting():
    original_assets = simulate.__globals__["ASSETS"]
    loss, bound = engine(4, 3)
    assert bound.__code__ is simulate.__code__
    assert loss.__globals__["combine"].__code__ is combine.__code__
    q = torch.eye(4, dtype=torch.float64)[:3].expand(2, -1, -1)
    a = torch.full((2, 3), 1 / 3, dtype=torch.float64)
    r = torch.tensor([[0.1, -0.1, 0, 0.02], [0, 0.03, -0.01, 0.02]], dtype=torch.float64)
    torch.testing.assert_close(
        bound(combine(a, q), r, 0.0005).net_returns,
        simulate(combine(a, q), r, 0.0005).net_returns,
        atol=0,
        rtol=0,
    )
    _, five = engine(5, 4)
    p = torch.tensor([[0.5, 0, 0, 0, 0.5], [0.5, 0, 0, 0, 0.5]], dtype=torch.float64)
    returns = torch.tensor([[0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0.02]], dtype=torch.float64)
    result = five(p, returns, 0.001)
    # First gross=.05. Drift=(.55/1.05, .5/1.05), turnover=1/21; second gross=.01.
    assert float(result.net_returns[0]) == pytest.approx(0.05, abs=1e-12)
    assert float(result.net_returns[1]) == pytest.approx((1 - 0.001 / 21) * 1.01 - 1, abs=1e-12)
    assert simulate.__globals__["ASSETS"] is original_assets


def test_breadth_positive_scores_caps_and_cash():
    vol = np.array([1.0, 2.0, 4.0, 4.0])
    # Inverse scores 1,.5,.25,.25 -> normalized .5,.25,.125,.125.
    np.testing.assert_allclose(capped_inverse(vol, 0.25, redistribute=True), [0.25] * 4)
    momentum = np.array([[1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)
    q = breadth_signals(momentum, vol, 0.25)
    # Mean signs: 1,0,-1,0. A invests only capped .25 in first, .75 remains cash.
    np.testing.assert_array_equal(q[0], [0.25, 0, 0, 0])
    np.testing.assert_allclose(q[1], [0.25] * 4)
    np.testing.assert_array_equal(capped_inverse(np.zeros(4), 0.25, redistribute=True), [0] * 4)


def test_forecaster_hand_losses_ewma_and_settled_stride():
    np.testing.assert_allclose(
        qlike(np.array([1.0, 2.0]), np.array([1.0, 1.0]), 1e-12), [0, 1 - np.log(2)], atol=1e-12
    )
    np.testing.assert_allclose(ewma(np.array([1.0, 2.0, 3.0]), 0.5), [1.0, 2.5, 5.75])
    dates = pd.bdate_range("2000-01-01", periods=12)
    spec = ForecastSpec(lookback=2, horizon=2, stride=2, windows=(1, 2))
    pool = Pool({"one": pd.Series(np.arange(1.0, 13.0), index=dates)}, dates[8], spec)
    # Earliest offset=maxwindow+lookback-2=2, then4,6; future two labels end<=day8.
    assert [t for _, t, _ in pool.offsets] == [2, 4, 6]
    assert pool.offsets[0][2] == np.log(4**2 + 5**2)
    assert pool[0][0].dtype == torch.float32


def test_forecaster_trained_parameters_ignore_all_future_series():
    dates = pd.bdate_range("1900-01-01", periods=120)
    rng = np.random.default_rng(19)
    series = {
        name: pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
        for name in ("French-market", "industry", "ETF")
    }
    spec = ForecastSpec(lookback=3, windows=(2, 3), hidden=4, batch_size=64)
    cutoff = dates[80]
    first = Pool(series, cutoff, spec)
    poisoned = {name: values.copy() for name, values in series.items()}
    for values in poisoned.values():
        values.loc[dates[81] :] = np.nan
    second = Pool(poisoned, cutoff, spec)
    assert first.mean.tobytes() == second.mean.tobytes()
    assert first.std.tobytes() == second.std.tobytes()
    assert first.offsets == second.offsets
    one, _ = fit_volatility(first, epochs=2, device="cpu")
    two, _ = fit_volatility(second, epochs=2, device="cpu")
    assert all(
        a.numpy().tobytes() == two.state_dict()[key].numpy().tobytes()
        for key, a in one.state_dict().items()
    )


@pytest.mark.parametrize("name", ["linear", "mlp", "transformer", "linear_flat"])
def test_controller_uniform_init_and_cold_trained_identity(name):
    config = load_protocol()
    batch = control_data("A1b", 15, "last", periods=6)
    model = Policy(name, 39, 4, config).eval()
    torch.testing.assert_close(
        model(batch[0]), torch.full((6, 4), 0.25, dtype=torch.float64), atol=0, rtol=0
    )
    args = dict(epochs=2, seed=2, lambda_=0.5, lr=0.001, decay=0.01)
    one, _ = fit_policy(name, batch, config, **args)
    two, _ = fit_policy(name, tuple(t.clone() for t in batch), config, **args)
    assert all(
        a.numpy().tobytes() == two.state_dict()[key].numpy().tobytes()
        for key, a in one.state_dict().items()
    )


def test_atomic_primitive_artifacts_reject_other_namespace_and_changed_hash(tmp_path):
    path = tmp_path / "results/study2/runs/test/value.npz"
    write_arrays(tmp_path, path, {"hand": np.array([1.0, 2.0])}, {"synthetic": True})
    expected = digest(path)
    np.testing.assert_array_equal(read_arrays(tmp_path, path, expected)["hand"], [1, 2])
    with pytest.raises(FileExistsError):
        write_arrays(tmp_path, path, {"hand": np.array([3.0])}, {})
    with pytest.raises(PermissionError):
        read_arrays(tmp_path, tmp_path / "other/value.npz", expected)
    path.write_bytes(b"changed synthetic fixture")
    with pytest.raises(ValueError):
        read_arrays(tmp_path, path, expected)


def test_isolated_gpu_probe_preserves_default_resolution():
    record = json.loads(Path("docs/study2/hardware.json").read_text("utf-8"))
    for name, expected in record["default_environment_sha256"].items():
        assert digest(Path(name)) == expected
    if record["device"] == "cuda":
        assert record["identical"] is True
        assert len(set(record["state_sha256"])) == 1


def test_initial_control_plan_preserves_registered_grid_and_all_datasets():
    for variant in ("A1a", "A1b"):
        units = plan(Path.cwd(), "controls-" + variant)
        assert len(units) == 28
        assert {u["epochs"] for u in units} == {max(load_protocol().training.epoch_grid)}
        assert sorted(u["seed"] for u in units if u["control"] == "noise") == list(range(20))
        assert {u["model"] for u in units if u["control"] == "overfit"} == {
            "linear",
            "mlp",
            "transformer",
            "linear_flat",
        }


def test_dev_qlike_equal_asset_mean_uses_settled_daily_validation_only():
    dates = pd.bdate_range("1900-01-01", periods=100)
    fspec = ForecastSpec(lookback=3, horizon=2, stride=1, windows=(1, 2))
    pool = Pool(
        {"a": pd.Series(1.0, index=dates), "b": pd.Series(2.0, index=dates)}, dates[-1], fspec
    )

    class Constant(Volatility):
        def forward(self, x):
            return torch.zeros(len(x), dtype=torch.float32)

    # Forecast variance=exp(0)=1; realized variances2 and8; equal asset mean=4-log(4).
    score = validation_loss(Constant(fspec), pool, dates[50], ["a", "b"], "cpu")
    assert score == pytest.approx(4 - np.log(4), abs=1e-12)
