"""Development-only data boundaries are enforced before constructing schedules or outcomes."""

from aatc.config import Protocol
from aatc.data.view import DataView, MarketData


def development_view(market: MarketData, config: Protocol) -> DataView:
    """Expose only observations through the pre-registered development end close."""
    return market.view(until=config.calibration.dev_end)


def development_market(market: MarketData, config: Protocol) -> MarketData:
    """Physically copy only dev history, so all realized exits and downstream reads stay in dev."""
    view = development_view(market, config)
    return MarketData({ticker: view.history(ticker) for ticker in market.tickers})
