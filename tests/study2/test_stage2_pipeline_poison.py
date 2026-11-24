"""Actual new-controller trained-state poisoning through the bounded production input builder."""

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.data.returns import close_to_close
from aatc.study2.inputs import draft, prepare
from aatc.study2.policy import fit_policy

pytestmark = [pytest.mark.leakage, pytest.mark.slow]


@pytest.mark.parametrize("variant", ["A1a", "A1b"])
def test_future_poison_cannot_change_actual_prepared_or_trained_state(synthetic_market, variant):
    from pathlib import Path

    market = synthetic_market(321)
    config = load_protocol()
    spec = draft(Path.cwd())
    frames = {t: f.copy() for t, f in market._frames.items()}
    frames["^VIX"] = pd.DataFrame(
        {"Close": np.full(len(market.calendar), 20.0)}, index=market.calendar
    )
    cutoff = pd.Timestamp("2011-12-30")
    forecasts = pd.DataFrame(
        {
            f"risk_{t}": np.sqrt(close_to_close(frames[t], log=True).pow(2).rolling(22).mean() * 5)
            for t in ("SPY", "IEF", "GLD")
        }
    )
    first = prepare(
        frames,
        config,
        spec,
        variant,
        until=cutoff,
        fit_end=cutoff,
        forecasts=None if variant == "A1a" else forecasts,
    )
    poisoned = {t: f.copy() for t, f in frames.items()}
    for frame in poisoned.values():
        frame.loc[frame.index > cutoff] = np.nan
    future = forecasts.copy()
    future.loc[future.index > cutoff] = np.nan
    second = prepare(
        poisoned,
        config,
        spec,
        variant,
        until=cutoff,
        fit_end=cutoff,
        forecasts=None if variant == "A1a" else future,
    )
    assert first.normalizer.mean.to_numpy().tobytes() == second.normalizer.mean.to_numpy().tobytes()
    assert first.normalizer.std.to_numpy().tobytes() == second.normalizer.std.to_numpy().tobytes()
    assert all(
        a.numpy().tobytes() == b.numpy().tobytes()
        for a, b in zip(first.batch, second.batch, strict=True)
    )
    for name in spec["runtime"]["models"]:
        options = dict(epochs=2, seed=3, lambda_=0.5, lr=0.001, decay=0.01)
        one, _ = fit_policy(name, first.batch, config, **options)
        two, _ = fit_policy(name, second.batch, config, **options)
        assert all(
            value.numpy().tobytes() == two.state_dict()[key].numpy().tobytes()
            for key, value in one.state_dict().items()
        )
