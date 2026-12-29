"""Calibrate on some years, run every strategy on the next one, and score them.

The trial run (2023 to 2024) and the real test (2023-2024 to 2025) both use this.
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
    fixed_bar,
    level_for,
    naive,
    perfect_foresight,
    run,
    seasonal_forecast,
    total,
)

NAIVE = "Naive: first positive days"
FIXED = "Fixed bar"
SEASONAL = "1 Deterministic, seasonal"
PROGRAM = "2 Stochastic dynamic program"
FORESIGHT = "3 Perfect foresight"
BOOSTED = "4 Deterministic, boosting"
DAYS_AHEAD = {"1": (1, 1), "2-7": (2, 7), "8-30": (8, 30), "31-90": (31, 90), "over 90": (91, 366)}


@dataclass
class Calibration:
    model: OUModel
    settings: dict
    regressor: object
    bar: float  # level of the fixed-bar reference line


def calibrate(earnings, last_day, window_starts=None, model=None, settings=None):
    """Fit everything on days up to last_day. Later days are cut off first.

    Give model and settings to reuse frozen choices; the boosting model is then only
    retrained with them. Returns the calibration and the tuning scores (or None).
    """
    past = earnings[:last_day]
    scores = None
    if settings is None:
        settings, *scores = tune(past, window_starts)
    model = model or fit(past)
    regressor = train(past, model.scale, settings)
    return Calibration(model, settings, regressor, level_for(past)), scores


def forecasts(calibration, days, history):
    """The two forecast functions, for strategies 1 and 4."""
    model = calibration.model
    return {
        SEASONAL: seasonal_forecast(model, days),
        BOOSTED: boosted_forecast(calibration.regressor, model.scale, days, history),
    }


def run_year(calibration, earnings, year, cycles=YEARLY_CYCLES):
    """Days traded by each strategy in one year, as {name: array of True/False}."""
    in_year = earnings[str(year)]
    history = earnings[: f"{year - 1}-12-31"]
    predict = forecasts(calibration, in_year.index, history)
    decide = {
        NAIVE: naive(),
        FIXED: fixed_bar(calibration.bar, len(in_year)),
        SEASONAL: deterministic(predict[SEASONAL]),
        PROGRAM: DynamicProgram(calibration.model, in_year.index, cycles).decide,
        BOOSTED: deterministic(predict[BOOSTED]),
    }
    traded = {name: run(rule, in_year, cycles)[0] for name, rule in decide.items()}
    traded[FORESIGHT] = perfect_foresight(in_year, cycles)[0]
    return pd.DataFrame(traded, index=in_year.index)


def summarise(earnings, traded):
    """Earnings, share of perfect foresight and cycles used, one row per strategy."""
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
    """MAE and RMSE in EUR by days ahead, over all (today, later day) pairs in the year.

    Uses the same forecast functions as the strategies.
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
    """Was it a high or a low year? Actual earnings against what the model expected.

    Returns a table by quarter and for the year, and a few numbers on the whole year.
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
            "250th-best day of the year": level_for(in_year),
        }
    )
    return summary, facts
