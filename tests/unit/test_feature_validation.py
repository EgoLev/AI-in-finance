"""Non-frozen feature validation: availability, ordering and constant training columns."""

import numpy as np
import pandas as pd
import pytest

from aatc.features.daily import shadow_returns
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs

pytestmark = pytest.mark.unit


def test_invalid_windows_and_empty_inputs():
    dates = pd.bdate_range("2020-01-01", periods=3)
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=dates)
    with pytest.raises(ValueError, match="positive"):
        build_inputs(frame, dates, 0)
    with pytest.raises(ValueError, match="observation"):
        build_inputs(frame, pd.DatetimeIndex(["1999-01-01"]), 2)
    assert build_inputs(frame * float("nan"), dates, 2).sequences.shape == (0, 2, 1)
    with pytest.raises(ValueError, match="dimensions"):
        shadow_returns(frame, dates, np.zeros((2, 3, 4)))


def test_normalizer_bad_training_and_order():
    dates = pd.bdate_range("2020-01-01", periods=3)
    frame = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=dates)
    normalizer = Normalizer.fit(frame, dates[-1], 5.0)
    assert normalizer.std.iloc[0] == 1.0
    assert (normalizer.transform(frame) == 0).all().all()
    with pytest.raises(ValueError, match="complete"):
        Normalizer.fit(frame, dates[0], 5.0)
    with pytest.raises(ValueError, match="order"):
        normalizer.transform(frame.rename(columns={"a": "other"}))
