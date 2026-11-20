"""Explicit shares and cash accounting; synthetic asset prices encode the supplied total returns."""

import numpy as np


def share_simulate(p, returns, kappa, initial_wealth=1.0):
    prices = np.ones(p.shape[1], dtype=np.float64)
    shares = initial_wealth * p[0] / prices
    cash = 0.0
    wealth = [initial_wealth]
    net, gross, turnover, costs, pre_trade = [], [], [], [], []
    for t in range(len(p)):
        before = sum(shares * prices) + cash
        drift = shares * prices / before
        traded = sum(abs(p[t] - drift)) if t else 0.0
        fee = before * kappa * traded
        # Liquidate shares at this open; pay the fee in cash before buying the new targets.
        cash += sum(shares * prices)
        cash -= fee
        shares = cash * p[t] / prices
        cash = 0.0
        post_trade = sum(shares * prices)
        prices = prices * (1 + returns[t])
        after = sum(shares * prices) + cash
        pre_trade.append(drift)
        turnover.append(traded)
        costs.append(fee / before)
        gross.append(after / post_trade - 1)
        net.append(after / before - 1)
        wealth.append(after)
    return {
        "net_returns": np.array(net),
        "gross_returns": np.array(gross),
        "turnover": np.array(turnover),
        "costs": np.array(costs),
        "pre_trade_weights": np.array(pre_trade),
        "wealth": np.array(wealth),
    }
