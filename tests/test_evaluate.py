"""Comparing a year's average earnings with what the price model expected."""

import pandas as pd
import pytest

from battery.evaluate import level_check


def test_average_matches_simulated_days(model, year):
    simulated = model.simulate(year, 20_000, seed=31).mean()
    assert model.average(year).mean() == pytest.approx(simulated, rel=0.01)


@pytest.mark.parametrize("factor, high", [(1.25, True), (0.75, False)])
def test_level_check_recognises_high_and_low_years(model, year, factor, high):
    earnings = pd.Series(factor * model.average(year), index=year)
    table, facts = level_check(model, earnings, 2023)
    assert table.loc["year", "actual / expected"] == pytest.approx(factor)
    assert (facts.iloc[0] > 0.95) if high else (facts.iloc[0] < 0.05)
