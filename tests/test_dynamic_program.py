"""Strategy 2, the stochastic dynamic program."""

from dataclasses import replace

import numpy as np
import pytest

from battery.ou import to_euros
from battery.strategies import DynamicProgram, deterministic, run, seasonal_forecast, total


@pytest.fixture(scope="module")
def program(model, year):
    return DynamicProgram(model, year)


def path_without_noise(model, days, start):
    """A year in which the first day's deviation fades and no new shocks arrive."""
    deviation = start * model.phi ** np.arange(len(days))
    return to_euros(model.season(days) + deviation, model.scale)[None, :]


@pytest.mark.parametrize("cycles", [50, 150, 250])
@pytest.mark.parametrize("start", [0.0, 0.7, -0.7])
def test_equals_strategy_1_without_uncertainty(model, year, cycles, start):
    # Strategy 2 differs from strategy 1 only in how it treats uncertainty. If there is
    # none (sigma = 0), both must earn the same.
    certain = replace(model, sigma=0.0)
    earnings = path_without_noise(certain, year, start)
    one = run(deterministic(seasonal_forecast(certain, year)), earnings, cycles)
    two = run(DynamicProgram(certain, year, cycles).decide, earnings, cycles)
    assert total(earnings, two) == pytest.approx(total(earnings, one), rel=1e-6)


def test_expected_value_is_what_the_strategy_earns(model, year, program):
    # On 1 January the program states what it expects to earn over the year. The average
    # over many simulated years must agree, within three standard errors.
    earnings = model.simulate(year, 4000, seed=5)
    earned = total(earnings, run(program.decide, earnings))
    first = earnings[:, 0]
    deviation = model.deviation(first, year[0])
    left = np.full(len(first), 250)
    keep = program.value_later(0, left, deviation)
    use = first + program.value_later(0, left - 1, deviation)
    expected = np.where(first > 0, np.maximum(keep, use), keep)
    error = earned.std() / np.sqrt(len(earned))
    assert abs(earned.mean() - expected.mean()) < 3 * error


def test_beats_strategy_1_on_average(model, year, program):
    earnings = model.simulate(year, 500, seed=6)
    one = total(earnings, run(deterministic(seasonal_forecast(model, year)), earnings))
    two = total(earnings, run(program.decide, earnings))
    gain = two - one
    assert gain.mean() > 2 * gain.std() / np.sqrt(len(gain))


def test_a_cycle_costs_less_when_more_are_left(program):
    cost = [program.opportunity_cost(100, n, 0.0) for n in range(1, 251)]
    assert (np.diff(cost) <= 1e-9).all()
    assert cost[-1] >= 0


def test_a_finer_grid_changes_nothing_that_matters(model, year, program):
    finer = DynamicProgram(model, year, grid_points=241, nodes=31)
    earnings = model.simulate(year, 200, seed=7)
    a = total(earnings, run(program.decide, earnings)).mean()
    b = total(earnings, run(finer.decide, earnings)).mean()
    assert a == pytest.approx(b, rel=2e-4)
