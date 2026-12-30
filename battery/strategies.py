"""The strategies: decide day by day whether to use one of the remaining cycles.

A strategy is a function decide(i, seen, left), called once per day, where
    i      number of the day, starting at 0
    seen   earnings (EUR) up to and including day i, one row per path
    left   cycles left before today's decision, one value per path
It returns True for every path that wants to trade today. The function run() calls it for
each day and enforces the battery's limits.

Perfect foresight (strategy 3) needs the whole year at once, so it is a separate function.
"""

import numpy as np

from battery.ou import to_euros

YEARLY_CYCLES = 250


def run(decide, earnings, cycles=YEARLY_CYCLES):
    """Apply a strategy one day at a time. Returns True for every day that was traded.

    The strategy only receives the earnings up to today, so it cannot use the future. It
    is never allowed to trade at a loss, on a missing day, or without cycles left.
    """
    earnings = np.atleast_2d(np.asarray(earnings, dtype=float))
    left = np.full(len(earnings), cycles)
    traded = np.zeros(earnings.shape, dtype=bool)
    for i in range(earnings.shape[1]):
        possible = (earnings[:, i] > 0) & (left > 0)  # a missing day (NaN) counts as False
        traded[:, i] = possible & decide(i, earnings[:, : i + 1].copy(), left)
        left -= traded[:, i]
    return traded


def total(earnings, traded):
    """Sum of the earnings of all traded days (EUR), one value per path."""
    return np.where(traded, np.atleast_2d(earnings), 0.0).sum(axis=1)


def naive():
    """For comparison: trade on every profitable day until the cycles are used up."""
    return lambda i, seen, left: np.ones(len(seen), dtype=bool)


def threshold_for_cycles(earnings, cycles=YEARLY_CYCLES):
    """The threshold (EUR) that would have given this many cycles a year in past years.

    For two past years and 250 cycles, this is the 500th-highest daily earnings.
    """
    years = earnings.index.year.nunique()
    return float(np.sort(earnings.dropna())[::-1][cycles * years - 1])


def fixed_threshold(threshold, n_days):
    """For comparison: trade if today earns at least the threshold, the same all year.

    Once there are at least as many cycles left as days, saving cycles has no value, so
    every profitable day is traded. n_days is the number of days in the year.
    """
    return lambda i, seen, left: (seen[:, -1] >= threshold) | (left >= n_days - i)


def deterministic(forecast):
    """Decision rule of strategies 1 and 4: treat a forecast as if it were certain.

    If the forecast were exactly right, the best plan would be to use the n cycles left on
    the n best remaining days. So trade today if fewer than n later days are forecast to
    earn more than today.

    forecast(i, seen) returns the forecast earnings (EUR) of days i+1, i+2, ... as a table
    with one row per path.
    """

    def decide(i, seen, left):
        better_days_ahead = (forecast(i, seen) > seen[:, -1:]).sum(axis=1)
        return better_days_ahead < left

    return decide


def seasonal_forecast(model, days):
    """Forecast of strategy 1: seasonal value plus what remains of today's deviation."""

    def forecast(i, seen):
        return model.forecast(model.deviation(seen[:, -1], days[i]), days[i + 1 :])

    return forecast


class DynamicProgram:
    """Strategy 2: stochastic dynamic programming.

    Unlike strategy 1, this takes into account that later days may turn out better or worse
    than forecast. It computes the expected earnings from all later days, assuming the best
    decision on each of them, for every combination of
        day, number of cycles left, and today's deviation from the seasonal value.

    This is done backwards. After the last day there is nothing left to earn. On any
    earlier day, the best decision is the better of two options:
        wait    expected earnings of the later days with n cycles left
        trade   today's earnings + expected earnings of the later days with n - 1 cycles left

    So trading is worthwhile when today's earnings are at least the difference between the
    two expectations. That difference is the opportunity cost of a cycle.

    The deviation can take any value, so it is represented by a grid of grid_points values,
    with linear interpolation in between. nodes is the number of possible shocks used to
    average over tomorrow's deviation (see _transition).
    """

    def __init__(self, model, days, cycles=YEARLY_CYCLES, grid_points=121, nodes=21):
        self.model, self.days = model, days
        # The grid covers six standard deviations on each side of zero. The minimum of 3
        # keeps the grid usable in tests where the model has no randomness.
        half_width = max(6 * model.stationary_sd, 3.0)
        self.grid = np.linspace(-half_width, half_width, grid_points)
        next_day = self._transition(nodes)
        season = model.season(days)

        # later[i, n, g] is the expected earnings (EUR) from days i+1, i+2, ... if n cycles
        # are left after today's decision and today's deviation is grid[g].
        self.later = np.zeros((len(days), cycles + 1, grid_points))
        for i in range(len(days) - 1, 0, -1):
            today = to_euros(season[i] + self.grid, model.scale)
            value = self.later[i].copy()  # wait
            value[1:] = np.maximum(value[1:], today + self.later[i, :-1])  # or trade
            # value belongs to day i. Seen from day i - 1, the deviation of day i is still
            # unknown, so average over what it could be.
            self.later[i - 1] = value @ next_day.T

    def _transition(self, nodes):
        """Probabilities of moving from today's deviation (row) to tomorrow's (column).

        The normally distributed shock is replaced by a few values with matching weights
        (Gauss-Hermite quadrature). Each resulting deviation falls between two grid points,
        and its weight is split between them according to distance.
        """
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
        """Expected earnings (EUR) from the days after day i, for any deviation."""
        step = self.grid[1] - self.grid[0]
        position = np.clip((deviation - self.grid[0]) / step, 0, len(self.grid) - 1)
        low = np.minimum(position.astype(int), len(self.grid) - 2)
        share = position - low  # how far between grid points low and low + 1
        table = self.later[i]
        return (1 - share) * table[cycles_left, low] + share * table[cycles_left, low + 1]

    def opportunity_cost(self, i, cycles_left, deviation):
        """How much less the later days are expected to earn if a cycle is used on day i (EUR)."""
        cycles_left, deviation = np.asarray(cycles_left), np.asarray(deviation, dtype=float)
        return self.value_later(i, cycles_left, deviation) - self.value_later(
            i, cycles_left - 1, deviation
        )

    def decide(self, i, seen, left):
        """Trade if today's earnings are at least the opportunity cost of a cycle."""
        trade = np.zeros(len(seen), dtype=bool)
        able = (left > 0) & (seen[:, -1] > 0)
        deviation = self.model.deviation(seen[able, -1], self.days[i])
        trade[able] = seen[able, -1] >= self.opportunity_cost(i, left[able], deviation)
        return trade


def perfect_foresight(earnings, cycles=YEARLY_CYCLES):
    """Strategy 3: the most profitable days of the year, chosen with hindsight.

    Not possible in practice. It gives the highest earnings any strategy could reach.
    """
    earnings = np.nan_to_num(np.atleast_2d(np.asarray(earnings, dtype=float)), nan=-1.0)
    rank = np.argsort(np.argsort(-earnings, axis=1, kind="stable"), axis=1)  # 0 = best day
    return (rank < cycles) & (earnings > 0)
