"""Weekly portfolio statistics and arithmetic annualization under the protocol."""

import numpy as np
import numpy.typing as npt

from .backtest import BacktestResult
from .data import load_protocol


_YEAR = load_protocol()["objective"]["periods_per_year"]


def net_ce(net: npt.ArrayLike, gamma: float) -> float:
    """Weekly certainty equivalent using sample variance."""
    values = np.asarray(net, dtype=np.float64)
    return float(values.mean() - gamma / 2 * values.var(ddof=1))


def annual_ce(net: npt.ArrayLike, gamma: float) -> float:
    """Annualized weekly certainty equivalent."""
    return _YEAR * net_ce(net, gamma)


def annual_return(net: npt.ArrayLike) -> float:
    """Arithmetic annual return."""
    return float(_YEAR * np.asarray(net, dtype=np.float64).mean())


def annual_vol(net: npt.ArrayLike) -> float:
    """Annualized sample standard deviation."""
    return float(np.sqrt(_YEAR) * np.asarray(net, dtype=np.float64).std(ddof=1))


def sharpe(net: npt.ArrayLike) -> float:
    """Ratio of annual arithmetic return to annual volatility."""
    vol = annual_vol(net)
    return annual_return(net) / vol if vol else np.nan


def max_drawdown(net: npt.ArrayLike) -> float:
    """Largest peak-to-trough loss as a positive fraction, including initial wealth."""
    wealth = np.r_[1.0, (1 + np.asarray(net, dtype=np.float64)).cumprod()]
    return float((1 - wealth / np.maximum.accumulate(wealth)).max())


def mean_turnover(turnover: npt.ArrayLike) -> float:
    """Mean weekly sum of absolute portfolio weight changes."""
    return float(np.asarray(turnover, dtype=np.float64).mean())


def effective_n(weights: npt.ArrayLike) -> float:
    """Mean inverse Herfindahl index of the executed portfolio."""
    w = np.asarray(weights, dtype=np.float64)
    return float((1 / np.square(w).sum(axis=1)).mean())


def avg_max_weight(weights: npt.ArrayLike) -> float:
    """Mean of the largest target weight in each week."""
    return float(np.asarray(weights, dtype=np.float64).max(axis=1).mean())


def cost_share_of_gross_edge(gross: npt.ArrayLike, cost: npt.ArrayLike, benchmark_gross: npt.ArrayLike) -> float:
    """Average cost divided by the gross edge, undefined for a nonpositive edge."""
    edge = annual_return(gross) - annual_return(benchmark_gross)
    return annual_return(cost) / edge if edge > 0 else np.nan


def summary(result: BacktestResult, benchmark_result: BacktestResult, gamma: float) -> dict[str, float]:
    """Compute the frozen protocol statistics for one contiguous backtest."""
    net = result.net
    return {
        "net_ce": net_ce(net, gamma), "annual_ce": annual_ce(net, gamma),
        "annual_return": annual_return(net), "annual_vol": annual_vol(net),
        "sharpe": sharpe(net), "max_drawdown": max_drawdown(net),
        "mean_turnover": mean_turnover(result.turnover), "effective_n": effective_n(result.weights),
        "avg_max_weight": avg_max_weight(result.target_weights),
        "cost_share_of_gross_edge": cost_share_of_gross_edge(result.gross, result.cost, benchmark_result.gross),
    }
