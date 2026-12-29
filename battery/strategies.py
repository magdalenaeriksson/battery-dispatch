"""Decide, day by day, whether to use a cycle.

Everything works on a table of earnings with one row per path (a real year is one
row) and one column per day. "Today" is the delivery day whose prices were just
published, so today's earnings are known and later days are not.
"""

import numpy as np

YEARLY_CYCLES = 250


def run(decide, earnings, cycles=YEARLY_CYCLES):
    """Go through the year one day at a time. Returns a table of traded days.

    decide(i, seen, cycles_left) says which paths want to trade on day i. It only
    receives the earnings up to and including day i. No strategy trades at a loss,
    on a missing day, or without cycles left.
    """
    earnings = np.atleast_2d(np.asarray(earnings, dtype=float))
    left = np.full(len(earnings), cycles)
    traded = np.zeros(earnings.shape, dtype=bool)
    for i in range(earnings.shape[1]):
        possible = (earnings[:, i] > 0) & (left > 0)
        traded[:, i] = possible & decide(i, earnings[:, : i + 1].copy(), left)
        left -= traded[:, i]
    return traded


def total(earnings, traded):
    """Earnings per path (EUR)."""
    return np.where(traded, np.atleast_2d(earnings), 0.0).sum(axis=1)


def naive():
    """Reference line: trade every positive day until the cycles run out."""
    return lambda i, seen, left: np.ones(len(seen), dtype=bool)


def deterministic(forecast):
    """Trade if today ranks among the best k of today and the forecast days, k = cycles left.

    forecast(i, seen) returns the expected earnings of days i+1, i+2, ... per path.
    """

    def decide(i, seen, left):
        better_days_ahead = (forecast(i, seen) > seen[:, -1:]).sum(axis=1)
        return better_days_ahead < left

    return decide


def seasonal_forecast(model, days):
    """Strategy 1's forecast: season plus today's fading deviation."""

    def forecast(i, seen):
        return model.forecast(model.deviation(seen[:, -1], days[i]), days[i + 1 :])

    return forecast
