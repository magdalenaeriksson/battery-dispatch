"""Decide, day by day, whether to use a cycle.

Everything works on a table of earnings with one row per path (a real year is one
row) and one column per day. "Today" is the delivery day whose prices were just
published, so today's earnings are known and later days are not.
"""

import numpy as np

from battery.ou import to_euros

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


def level_for(earnings, cycles=YEARLY_CYCLES):
    """The bar that would have given this many cycles a year over full past years."""
    years = earnings.index.year.nunique()
    return float(np.sort(earnings.dropna())[::-1][cycles * years - 1])


def fixed_bar(bar, n_days):
    """Reference line: trade days that earn at least the bar, the same bar all year.

    Once there are enough cycles for all days left, trade every positive day.
    """
    return lambda i, seen, left: (seen[:, -1] >= bar) | (left >= n_days - i)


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


class DynamicProgram:
    """Strategy 2: weigh the whole range of future outcomes.

    Works backwards from the last day. For each day, number of cycles left and
    deviation from season, it stores what the remaining days are worth on average.
    Using a cycle today costs the difference between having n and n - 1 cycles for
    the days that follow. That difference is the least a day must earn to be traded.
    """

    def __init__(self, model, days, cycles=YEARLY_CYCLES, grid_points=121, nodes=21):
        self.model, self.days = model, days
        half_width = max(6 * model.stationary_sd, 3.0)
        self.grid = np.linspace(-half_width, half_width, grid_points)
        next_day = self._transition(nodes)
        season = model.season(days)

        # later[i, n, g]: value of days i+1, i+2, ... with n cycles left after today
        # and today's deviation equal to grid[g].
        self.later = np.zeros((len(days), cycles + 1, grid_points))
        for i in range(len(days) - 1, 0, -1):
            today = to_euros(season[i] + self.grid, model.scale)
            value = self.later[i].copy()
            value[1:] = np.maximum(value[1:], today + self.later[i, :-1])
            self.later[i - 1] = value @ next_day.T

    def _transition(self, nodes):
        """Matrix that averages a function on the grid over tomorrow's deviation."""
        points, weights = np.polynomial.hermite_e.hermegauss(nodes)
        weights = weights / weights.sum()
        matrix = np.zeros((len(self.grid), len(self.grid)))
        rows = np.arange(len(self.grid))
        step = self.grid[1] - self.grid[0]
        for point, weight in zip(points, weights):
            tomorrow = self.model.phi * self.grid + self.model.sigma * point
            position = np.clip((tomorrow - self.grid[0]) / step, 0, len(self.grid) - 1)
            low = np.minimum(position.astype(int), len(self.grid) - 2)
            matrix[rows, low] += weight * (low + 1 - position)
            matrix[rows, low + 1] += weight * (position - low)
        return matrix

    def value_later(self, i, cycles_left, deviation):
        """Average value of the days after day i, interpolated in the deviation."""
        step = self.grid[1] - self.grid[0]
        position = np.clip((deviation - self.grid[0]) / step, 0, len(self.grid) - 1)
        low = np.minimum(position.astype(int), len(self.grid) - 2)
        share = position - low
        table = self.later[i]
        return (1 - share) * table[cycles_left, low] + share * table[cycles_left, low + 1]

    def cost_of_a_cycle(self, i, cycles_left, deviation):
        """The least day i must earn to be worth a cycle (EUR)."""
        cycles_left, deviation = np.asarray(cycles_left), np.asarray(deviation, dtype=float)
        return self.value_later(i, cycles_left, deviation) - self.value_later(
            i, cycles_left - 1, deviation
        )

    def decide(self, i, seen, left):
        trade = np.zeros(len(seen), dtype=bool)
        able = (left > 0) & (seen[:, -1] > 0)
        deviation = self.model.deviation(seen[able, -1], self.days[i])
        trade[able] = seen[able, -1] >= self.cost_of_a_cycle(i, left[able], deviation)
        return trade


def perfect_foresight(earnings, cycles=YEARLY_CYCLES):
    """Strategy 3: the best positive days of the year, picked with hindsight."""
    earnings = np.nan_to_num(np.atleast_2d(np.asarray(earnings, dtype=float)), nan=-1.0)
    rank = np.argsort(np.argsort(-earnings, axis=1, kind="stable"), axis=1)
    return (rank < cycles) & (earnings > 0)
