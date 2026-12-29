import numpy as np
import pytest

from battery.strategies import deterministic, naive, run, seasonal_forecast, total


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
