"""Calibrate on past years, run every strategy on the next year, and score the results.

Used twice with the same code: for the trial run (calibrated on 2023, run on 2024) and for
the test (calibrated on 2023-2024, run on 2025).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from battery.ml import boosted_forecast, train, tune
from battery.ou import OUModel, fit, to_euros
from battery.strategies import (
    YEARLY_CYCLES,
    DynamicProgram,
    deterministic,
    fixed_threshold,
    naive,
    perfect_foresight,
    run,
    seasonal_forecast,
    threshold_for_cycles,
    total,
)

# Names of the strategies in all result tables. Numbers 1-4 are the four strategies being
# compared; the two without a number are simple rules for comparison.
NAIVE = "Naive: first positive days"
FIXED = "Fixed threshold"
SEASONAL = "1 Deterministic, seasonal"
PROGRAM = "2 Stochastic dynamic program"
FORESIGHT = "3 Perfect foresight"
BOOSTED = "4 Deterministic, boosting"

# Forecast errors are reported separately for these ranges of days ahead (first, last).
DAYS_AHEAD = {"1": (1, 1), "2-7": (2, 7), "8-30": (8, 30), "31-90": (31, 90), "over 90": (91, 366)}


@dataclass
class Calibration:
    """Everything that was estimated from past prices."""

    model: OUModel  # price model, used by strategies 1 and 2
    settings: dict  # chosen boosting settings, strategy 4
    regressor: object  # trained boosting model, strategy 4
    threshold: float  # EUR, used by the fixed-threshold rule


def calibrate(earnings, last_day, window_starts=None, model=None, settings=None):
    """Estimate everything from the earnings up to last_day.

    Later days are removed first, so they cannot influence the result. To reuse a price
    model and boosting settings chosen earlier, pass them as model and settings. The boosting
    model is then trained with these settings instead of searching for the best ones.

    Returns the calibration and the scores from the search (None if there was no search).
    """
    past = earnings[:last_day]
    scores = None
    if settings is None:
        settings, *scores = tune(past, window_starts)
    model = model or fit(past)
    regressor = train(past, model.scale, settings)
    return Calibration(model, settings, regressor, threshold_for_cycles(past)), scores


def forecasts(calibration, days, history):
    """The forecast functions of strategies 1 and 4, by strategy name."""
    model = calibration.model
    return {
        SEASONAL: seasonal_forecast(model, days),
        BOOSTED: boosted_forecast(calibration.regressor, model.scale, days, history),
    }


def run_year(calibration, earnings, year, cycles=YEARLY_CYCLES):
    """Run every strategy on one year.

    Returns a table with one row per day and one column per strategy, True where it traded.
    """
    in_year = earnings[str(year)]
    history = earnings[: f"{year - 1}-12-31"]
    predict = forecasts(calibration, in_year.index, history)
    decide = {
        NAIVE: naive(),
        FIXED: fixed_threshold(calibration.threshold, len(in_year)),
        SEASONAL: deterministic(predict[SEASONAL]),
        PROGRAM: DynamicProgram(calibration.model, in_year.index, cycles).decide,
        BOOSTED: deterministic(predict[BOOSTED]),
    }
    traded = {name: run(rule, in_year, cycles)[0] for name, rule in decide.items()}
    traded[FORESIGHT] = perfect_foresight(in_year, cycles)[0]
    return pd.DataFrame(traded, index=in_year.index)


def summarise(earnings, traded):
    """Score the output of run_year, one row per strategy.

    Columns: earnings over the year (EUR), the same as a share of perfect foresight, number
    of cycles used, and the date of the last cycle.
    """
    in_year = earnings[traded.index]
    table = pd.DataFrame(
        {
            "earnings": {name: total(in_year, traded[name])[0] for name in traded},
            "cycles used": traded.sum(),
            "last cycle": traded.apply(lambda t: t.index[t][-1].strftime("%d %b")),
        }
    )
    table.insert(1, "share of foresight", table["earnings"] / table["earnings"][FORESIGHT])
    return table.loc[[NAIVE, FIXED, SEASONAL, PROGRAM, BOOSTED, FORESIGHT]]


def forecast_errors(calibration, earnings, year):
    """How far the forecasts of strategies 1 and 4 were from the actual earnings, in EUR.

    On every day of the year, both forecast all remaining days, with the same functions that
    the strategies use. The table gives the mean absolute error (MAE) and the root mean
    squared error (RMSE), split by how many days ahead the forecast was made.
    """
    in_year = earnings[str(year)]
    values = in_year.to_numpy()
    predict = forecasts(calibration, in_year.index, earnings[: f"{year - 1}-12-31"])
    ahead, errors = [], {name: [] for name in predict}
    for i in np.flatnonzero(~np.isnan(values))[:-1]:
        ahead.append(np.arange(1, len(values) - i))
        for name, forecast in predict.items():
            errors[name].append(forecast(i, values[None, : i + 1])[0] - values[i + 1 :])
    ahead = np.concatenate(ahead)
    rows = {}
    for label, (low, high) in {**DAYS_AHEAD, "all": (1, 366)}.items():
        chosen = (ahead >= low) & (ahead <= high)
        for name in predict:
            error = np.concatenate(errors[name])[chosen]
            rows[(name, "MAE", label)] = np.nanmean(np.abs(error))
            rows[(name, "RMSE", label)] = np.sqrt(np.nanmean(error**2))
    return pd.Series(rows).unstack().loc[:, [*DAYS_AHEAD, "all"]]


def level_check(model, earnings, year, simulations=1000):
    """Compare the average daily earnings of a year with what the price model expected.

    Returns two tables. The first gives actual and expected earnings (EUR per day) by quarter
    and for the whole year, and the share of days above the seasonal median. The second
    places the year's average among the averages of many simulated years.
    """
    in_year = earnings[str(year)]
    days = in_year.index[in_year.notna()]
    table = pd.DataFrame(
        {
            "actual": in_year[days],
            "expected": model.average(days),
            "above typical day": in_year[days] > to_euros(model.season(days), model.scale),
        }
    )
    summary = table.groupby("Q" + days.quarter.astype(str)).mean()
    summary.loc["year"] = table.mean()
    summary.insert(2, "actual / expected", summary["actual"] / summary["expected"])
    simulated = model.simulate(days, simulations, seed=year).mean(axis=1)
    facts = pd.Series(
        {
            "share of simulated years with lower earnings": (simulated < table["actual"].mean()).mean(),
            "simulated years, 5%": np.quantile(simulated, 0.05),
            "simulated years, 95%": np.quantile(simulated, 0.95),
            "250th-best day of the year": threshold_for_cycles(in_year),
        }
    )
    return summary, facts
