"""Access the shared portfolio simulator for arbitrary asset counts."""

from collections.abc import Callable
from functools import cache
from typing import cast

from aatc.portfolio.simulator import SimResult
from aatc.study2.accounting import engine


@cache
def get_simulator(n_assets: int) -> Callable[..., SimResult]:
    """Return simulate(p[T,N], R[T,N], kappa, smooth_eps=None) for a continuous path.

    Results contain net_returns, gross_returns, turnover, costs, pre_trade_weights and wealth.
    """
    return cast(Callable[..., SimResult], engine(n_assets, 1)[1])
