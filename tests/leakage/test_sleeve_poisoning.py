"""Fixed sleeve decisions must be independent of all future prices/dividends/IRX."""

import numpy as np
import pandas as pd
import pytest
from conftest import poison_after

from aatc.config import load_protocol
from aatc.data.view import MarketData
from aatc.strategies.sleeves import sleeve_targets, sleeve_tensor

pytestmark = pytest.mark.leakage


@pytest.mark.parametrize("cutoff", ["2010-01-04", "2010-04-02", "2011-04-22"])
def test_future_poisoning_sleeves(synthetic_market, cutoff):
    market, config = synthetic_market(1), load_protocol()
    decisions = market.calendar[200::50]
    decisions = decisions[decisions <= pd.Timestamp(cutoff)]
    clean = sleeve_tensor(market, decisions, config)
    np.testing.assert_array_equal(
        clean, sleeve_tensor(poison_after(market, cutoff, 4), decisions, config)
    )
    truncated = MarketData(
        {ticker: market.view(cutoff).history(ticker) for ticker in market.tickers}
    )
    np.testing.assert_array_equal(clean, sleeve_tensor(truncated, decisions, config))


def test_sleeve_warmup(synthetic_market):
    with pytest.raises(ValueError, match="insufficient"):
        sleeve_targets(synthetic_market(0).view("2009-01-02"), load_protocol())
