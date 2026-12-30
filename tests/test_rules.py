"""Rules that every strategy must obey.

1. No strategy earns more than perfect foresight.
2. Without a yearly limit there is nothing to save cycles for, so all strategies trade on
   exactly the profitable days.
3. No strategy uses information from the future: changing later prices must not change
   earlier decisions.
4. Without uncertainty, strategies 1 and 2 earn the same (see test_dynamic_program.py).

Strategy 4 takes longer to set up and has its own tests in test_ml.py.
"""

import numpy as np
import pytest

from battery.strategies import (
    DynamicProgram,
    deterministic,
    fixed_threshold,
    naive,
    perfect_foresight,
    run,
    seasonal_forecast,
    total,
)

LIMITS = [1, 60, 250]


def all_strategies(model, days, cycles):
    """All strategies except perfect foresight and strategy 4, as {name: decide}."""
    return {
        "naive": naive(),
        "fixed threshold": fixed_threshold(45.0, len(days)),
        "deterministic": deterministic(seasonal_forecast(model, days)),
        "dynamic program": DynamicProgram(model, days, cycles).decide,
    }


@pytest.fixture(scope="module")
def earnings(model, year):
    """Simulated years with a few missing days."""
    paths = model.simulate(year, 200, seed=11)
    paths[:, [40, 41, 300]] = np.nan
    return paths


@pytest.mark.parametrize("cycles", LIMITS)
def test_perfect_foresight_earns_the_most(model, year, earnings, cycles):
    best = total(earnings, perfect_foresight(earnings, cycles))
    for name, decide in all_strategies(model, year, cycles).items():
        assert (total(earnings, run(decide, earnings, cycles)) <= best + 1e-6).all(), name


def test_all_agree_without_a_yearly_limit(model, year, earnings):
    cycles = len(year)
    positive = earnings > 0
    assert (perfect_foresight(earnings, cycles) == positive).all()
    for name, decide in all_strategies(model, year, cycles).items():
        assert (run(decide, earnings, cycles) == positive).all(), name


@pytest.mark.parametrize("day", [0, 100, 250])
def test_no_strategy_uses_the_future(model, year, earnings, day):
    scrambled = earnings.copy()
    scrambled[:, day + 1 :] = model.simulate(year, len(earnings), seed=12)[:, day + 1 :] * 3
    upto = slice(0, day + 1)
    for name, decide in all_strategies(model, year, 250).items():
        before, after = run(decide, earnings, 250), run(decide, scrambled, 250)
        assert (before[:, upto] == after[:, upto]).all(), name
    # Perfect foresight does use the future, so its decisions must change. This shows that
    # the test would notice a strategy that looks ahead.
    before, after = perfect_foresight(earnings), perfect_foresight(scrambled)
    assert (before[:, upto] != after[:, upto]).any()


def test_perfect_foresight_by_hand():
    traded = perfect_foresight([[5.0, np.nan, 9.0, -1.0, 7.0]], cycles=2)
    assert traded.tolist() == [[False, False, True, False, True]]
    assert perfect_foresight([[5.0, np.nan, -1.0]], cycles=3).tolist() == [[True, False, False]]
