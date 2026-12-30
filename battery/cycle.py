"""What one full battery cycle earns on a given day.

The battery has a power of 1 MW and a capacity of 2 MWh, so it needs two hours to charge
and two hours to discharge. The 15% energy loss is taken when discharging: 2 MWh are
bought but only 1.7 MWh are sold.

Assumption: the battery is empty at the start and end of every day. No energy is stored
overnight, so what a day can earn does not depend on what was done the day before.
"""

import numpy as np
import pandas as pd

from battery.data import prices_by_day

POWER_MW = 1.0
ENERGY_MWH = 2.0
EFFICIENCY = 0.85  # round trip: share of the energy bought that can be sold again

# MWh traded per hour, starting with the best hour. At 1 MW, one hour is at most 1 MWh.
# Buy 1 + 1 = 2 MWh. Sell 1 + 0.7 = 1.7 MWh, with the full hour at the highest price.
BUY = np.array([1.0, 1.0])
SELL = np.array([1.0, ENERGY_MWH * EFFICIENCY - 1.0])


def cycle_earnings(prices):
    """Highest possible earnings (EUR) from one full cycle, given a day's hourly prices.

    The battery must finish charging before it starts discharging. So for every hour at
    which it could switch from one to the other: buy in the two cheapest hours before the
    switch, sell in the two most expensive hours after it. Return the best result.

    It can be negative, because a cycle has to buy more energy than it sells. It is NaN if
    the day has fewer than four prices.
    """
    prices = np.asarray(prices, dtype=float)
    best = np.nan
    for switch in range(len(BUY), len(prices) - len(SELL) + 1):
        cheapest = np.sort(prices[:switch])[: len(BUY)]
        dearest = np.sort(prices[switch:])[::-1][: len(SELL)]
        best = np.fmax(best, SELL @ dearest - BUY @ cheapest)  # fmax ignores the initial NaN
    return float(best)


def daily_earnings(prices):
    """Earnings of one cycle (EUR) for every calendar day, NaN if the day is missing."""
    days = prices_by_day(prices)
    return pd.Series([cycle_earnings(p) for p in days], index=days.index, name="earnings")
