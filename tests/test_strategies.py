"""The simpler strategies, on small examples that can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from battery.strategies import (
    deterministic,
    fixed_threshold,
    naive,
    run,
    seasonal_forecast,
    threshold_for_cycles,
    total,
)


def test_naive_uses_the_first_positive_days():
    traded = run(naive(), [[5, -1, 3, np.nan, 2, 9]], cycles=3)
    assert traded.tolist() == [[True, False, True, False, True, False]]


def test_deterministic_waits_for_better_forecast_days():
    # Forecast equals the truth here, so it must pick the two best days.
    earnings = np.array([[10.0, 50.0, 20.0, 40.0]])
    traded = run(deterministic(lambda i, seen: earnings[:, i + 1 :]), earnings, cycles=2)
    assert traded.tolist() == [[False, True, False, True]]
    assert total(earnings, traded) == pytest.approx([90])


def test_limit_is_respected(model, year):
    earnings = model.simulate(year, 20, seed=1)
    traded = run(deterministic(seasonal_forecast(model, year)), earnings, cycles=100)
    assert (traded.sum(axis=1) <= 100).all()
    assert (earnings[traded] > 0).all()


def test_fixed_threshold_until_cycles_cover_the_days_left():
    earnings = [[60.0, 20.0, 45.0, 10.0, -5.0, 30.0]]
    traded = run(fixed_threshold(45.0, 6), earnings, cycles=4)
    # 20 and 10 are below the threshold of 45, and there are fewer cycles than days left.
    # On the last two days there are 2 cycles for 2 days, so every profitable day is traded:
    # 30, although it is below the threshold, but not -5.
    assert traded.tolist() == [[True, False, True, False, False, True]]


def test_calibrated_threshold_gives_the_right_number_of_cycles():
    days = pd.date_range("2023-01-01", "2024-12-31")
    earnings = pd.Series(np.random.default_rng(1).normal(80, 40, len(days)), index=days)
    earnings.iloc[600] = np.nan
    assert (earnings >= threshold_for_cycles(earnings, 250)).sum() == 500
