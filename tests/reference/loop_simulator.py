"""Deliberately sequential arithmetic reference, independent of production accounting."""

import numpy as np


def loop_simulate(p, returns, kappa, initial_wealth=1.0):
    wealth = [initial_wealth]
    net, gross, turnover, costs, pre_trade = [], [], [], [], []
    for t in range(len(p)):
        drift = (
            p[t].copy()
            if t == 0
            else p[t - 1] * (1 + returns[t - 1]) / (1 + sum(p[t - 1] * returns[t - 1]))
        )
        traded = sum(abs(p[t] - drift))
        cost = kappa * traded
        gain = sum(p[t] * returns[t])
        net_gain = (1 - cost) * (1 + gain) - 1
        pre_trade.append(drift)
        turnover.append(traded)
        costs.append(cost)
        gross.append(gain)
        net.append(net_gain)
        wealth.append(wealth[-1] * (1 + net_gain))
    return {
        "net_returns": np.array(net),
        "gross_returns": np.array(gross),
        "turnover": np.array(turnover),
        "costs": np.array(costs),
        "pre_trade_weights": np.array(pre_trade),
        "wealth": np.array(wealth),
    }
