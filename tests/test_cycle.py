"""Earnings of one cycle, checked against slower or hand-made calculations."""

from itertools import combinations

import numpy as np
import pytest

from battery.cycle import cycle_earnings, daily_earnings
from battery.data import load_prices


def brute_force(prices):
    """Try every pair of charging hours followed by every pair of discharging hours."""
    best = -np.inf
    for a, b, c, d in combinations(range(len(prices)), 4):
        sell = max(prices[c] + 0.7 * prices[d], 0.7 * prices[c] + prices[d])
        best = max(best, sell - prices[a] - prices[b])
    return best


@pytest.mark.parametrize("hours", [23, 24, 25])
def test_matches_brute_force(hours):
    rng = np.random.default_rng(hours)
    for _ in range(5):
        prices = rng.normal(60, 50, hours).round(2)
        assert cycle_earnings(prices) == pytest.approx(brute_force(prices))


def test_simple_day_by_hand():
    # Buy at 10 and 20, sell 1 MWh at 100 and 0.7 MWh at 90.
    assert cycle_earnings([50, 10, 20, 90, 100, 50]) == pytest.approx(100 + 63 - 30)


def test_flat_prices_lose_the_efficiency():
    # Buy 2 MWh for 200, sell 1.7 MWh for 170.
    assert cycle_earnings([100.0] * 24) == pytest.approx(-30)


def test_cannot_discharge_before_charging():
    # Prices only fall, so a cycle loses money. Selling first and buying later would not.
    assert cycle_earnings(np.linspace(100, 0, 24)) < 0


def test_too_few_hours_gives_nan():
    assert np.isnan(cycle_earnings([]))
    assert np.isnan(cycle_earnings([1, 2, 3]))


def test_calibration_years():
    earnings = daily_earnings(load_prices())
    assert len(earnings) == 731
    assert list(earnings.index[earnings.isna()].strftime("%Y-%m-%d")) == ["2024-10-08"]
    assert earnings.max() == pytest.approx(622.223)
