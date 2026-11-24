"""Hand cases and future poisoning for draft risk preprocessing; no research model fits."""

import numpy as np
import pandas as pd
import pytest
import torch

from aatc.study2.risk import HarSpec, align_vix, fit_har, forecast_har, training_inputs

pytestmark = pytest.mark.leakage


def test_har_settled_labels_and_hand_forecast():
    dates = pd.bdate_range("2000-01-03", periods=10)
    logs = pd.Series(np.sqrt(np.arange(1.0, 11.0)), index=dates)
    spec = HarSpec((1, 2, 3), 2, 4)
    fit = fit_har(logs, dates[7], spec)
    # v is linear, so next-two variance = (v+1)+(v+2)=2*v+3: at v=8, forecast 19.
    assert fit.rows == 4 and fit.last_target == dates[7]
    with pytest.raises(ValueError, match="settled after"):
        forecast_har(fit, logs, dates[6], spec)
    assert forecast_har(fit, logs, dates[7], spec) == pytest.approx(np.sqrt(19), abs=1e-12)
    poisoned = logs.copy()
    poisoned.loc[dates[8] :] = 1e8
    np.testing.assert_array_equal(fit.coefficients, fit_har(poisoned, dates[7], spec).coefficients)
    assert forecast_har(fit, poisoned, dates[7], spec) == forecast_har(fit, logs, dates[7], spec)


def test_vix_only_past_quotes_and_staleness():
    days = pd.bdate_range("2000-01-03", periods=8)
    quotes = pd.Series([10.0, 900.0], index=days[[0, 2]])
    pd.testing.assert_series_equal(
        align_vix(quotes, days[:3], 5), pd.Series([10.0, 10.0, 900.0], index=days[:3], name="VIX")
    )
    with pytest.raises(ValueError, match="past quote"):
        align_vix(quotes.iloc[1:], days[:3], 5)
    with pytest.raises(ValueError, match="stale"):
        align_vix(quotes.iloc[:1], days, 5)


def materials():
    rng = np.random.default_rng(412)
    dates = pd.bdate_range("2000-01-03", periods=80)
    base = pd.DataFrame(rng.normal(size=(80, 35)), index=dates)
    logs = pd.DataFrame(rng.normal(0, 0.01, (80, 3)), index=dates, columns=["equity", "IEF", "GLD"])
    vix = pd.Series(rng.uniform(10, 30, 80), index=dates)
    return base, logs, vix, dates[54]


def bounded_pair():
    base, logs, vix, end = materials()
    poisoned = [x.copy() for x in (base, logs, vix)]
    for x in poisoned:
        x.loc[x.index > end] = 1e6
    spec = HarSpec((1, 5, 22), 5, 4)
    return [
        training_inputs(*sources, end, spec, 5.0, 5) for sources in ((base, logs, vix), poisoned)
    ]


def test_fold_poisoning_har_normalizer_arrays_and_initial_parameters():
    first, second = bounded_pair()
    assert first.normalized.shape[1] == 39
    pd.testing.assert_frame_equal(first.features, second.features, check_exact=True)
    pd.testing.assert_series_equal(first.normalizer.mean, second.normalizer.mean, check_exact=True)
    pd.testing.assert_series_equal(first.normalizer.std, second.normalizer.std, check_exact=True)
    np.testing.assert_array_equal(first.normalized, second.normalized)
    for name in first.fits:
        np.testing.assert_array_equal(first.fits[name].coefficients, second.fits[name].coefficients)
    # No training in stage 1. Fresh parameters must also ignore poisoned future observations.
    for outputs in (3, 4):
        states = []
        for _ in (first, second):
            torch.manual_seed(0)
            layer = torch.nn.Linear(39 if outputs == 4 else 35, outputs).double()
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
            states.append(layer.state_dict())
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)


@pytest.mark.slow
def test_bounded_inputs_tiny_trained_parameter_poisoning():
    """Deferred until S04: tiny synthetic regression, not a real-data or admission-control fit.

    Actual Study 2 trainer/each-architecture poisoning remains an additional S04 acceptance check.
    """
    first, second = bounded_pair()
    for outputs in (3, 4):
        states = []
        for inputs in (first, second):
            torch.manual_seed(0)
            model = torch.nn.Linear(39 if outputs == 4 else 35, outputs).double()
            torch.nn.init.zeros_(model.weight)
            torch.nn.init.zeros_(model.bias)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
            x = torch.tensor(inputs.normalized[:, : model.in_features])
            target = x[:, :outputs].tanh()
            for _ in range(3):
                optimizer.zero_grad()
                loss = (model(x) - target).square().mean()
                loss.backward()
                optimizer.step()
            assert torch.count_nonzero(model.weight) > 0
            states.append(model.state_dict())
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)
