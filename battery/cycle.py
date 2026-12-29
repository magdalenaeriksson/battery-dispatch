"""What one full battery cycle earns on a given day."""

import numpy as np
import pandas as pd

from battery.data import prices_by_day

POWER_MW = 1.0
ENERGY_MWH = 2.0
EFFICIENCY = 0.85

# MWh traded in each hour, best hour first: buy 1 + 1, sell 1 + 0.7.
BUY = np.array([1.0, 1.0])
SELL = np.array([1.0, ENERGY_MWH * EFFICIENCY - 1.0])


def cycle_earnings(prices):
    """Best earnings (EUR) from one full cycle, charging before discharging.

    Tries every moment to switch from charging to discharging: buy the two
    cheapest hours before it, sell in the two dearest hours after it. The result
    can be negative. It is NaN if the day has too few prices.
    """
    prices = np.asarray(prices, dtype=float)
    best = np.nan
    for switch in range(len(BUY), len(prices) - len(SELL) + 1):
        cheapest = np.sort(prices[:switch])[: len(BUY)]
        dearest = np.sort(prices[switch:])[::-1][: len(SELL)]
        best = np.fmax(best, SELL @ dearest - BUY @ cheapest)
    return float(best)


def daily_earnings(prices):
    """Series of cycle earnings, one value per calendar day (NaN if the day is missing)."""
    days = prices_by_day(prices)
    return pd.Series([cycle_earnings(p) for p in days], index=days.index, name="earnings")
