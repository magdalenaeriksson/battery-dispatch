"""Loading prices, days with 23 and 25 hours, and flags for suspicious stretches."""

import numpy as np
import pandas as pd
import pytest

from battery.data import flag_days, hours_in_day, load_prices, prices_by_day


@pytest.fixture(scope="module")
def prices():
    return load_prices()


def make_prices(start, end, seed=0):
    """Random hourly prices covering whole local days."""
    utc = pd.date_range(start, end, freq="h", tz="Europe/Zurich", inclusive="left").tz_convert("UTC")
    local = utc.tz_convert("Europe/Zurich").tz_localize(None)
    values = np.random.default_rng(seed).normal(80, 30, len(utc)).round(2)
    return pd.DataFrame({"utc": utc.tz_localize(None), "day": local.normalize(), "price": values})


def test_default_stops_before_the_test_year(prices):
    assert prices["day"].min() == pd.Timestamp("2023-01-01")
    assert prices["day"].max() == pd.Timestamp("2024-12-31")


def test_2026_cannot_be_loaded():
    with pytest.raises(ValueError):
        load_prices(last_day="2026-01-01")


def test_clock_change_days_have_23_and_25_hours(prices):
    days = prices_by_day(prices)
    for day, hours in {"2023-03-26": 23, "2023-10-29": 25, "2024-03-31": 23, "2024-10-27": 25}.items():
        assert hours_in_day(day) == hours == len(days[day])
    assert hours_in_day("2024-07-01") == 24


def test_known_gaps_are_flagged_and_clock_changes_are_not(prices):
    flags = flag_days(prices)
    gaps = flags[flags["kind"] != "straight line"]
    assert list(zip(gaps["day"].dt.strftime("%Y-%m-%d"), gaps["kind"], gaps["hours"])) == [
        ("2024-10-08", "missing day", 24),
        ("2024-11-01", "missing hours", 1),
    ]
    assert len(prices_by_day(prices)["2024-10-08"]) == 0


def test_planted_interpolation_is_flagged():
    # Replace 7 hours by a straight line, as if a gap had been filled by interpolation.
    prices = make_prices("2023-03-20", "2023-04-02")
    assert flag_days(prices).empty
    prices.loc[30:36, "price"] = np.linspace(50, 91, 7).round(2)
    flags = flag_days(prices)
    assert list(flags["kind"]) == ["straight line"]
    assert flags["hours"][0] == 7
    assert flags["day"][0] == pd.Timestamp("2023-03-21")


def test_line_over_midnight_flags_both_days_but_not_across_a_gap():
    prices = make_prices("2023-05-01", "2023-05-04")
    prices.loc[22:25, "price"] = [10.0, 20.0, 30.0, 40.0]
    assert list(flag_days(prices)["day"].dt.day) == [1, 2]
    with_gap = prices.drop(index=24)
    assert "straight line" not in set(flag_days(with_gap)["kind"])
