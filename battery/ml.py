"""Strategy 4's forecast: gradient boosting on the same transformed earnings.

One training example is a pair (today, a later day): what was known today, how far
ahead the later day is, and what a cycle earned on it.
"""

from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

from battery.ou import fit, to_euros, to_model

HISTORY_DAYS = 28
MAX_DAYS_AHEAD = 365
LEARNING_RATE = 0.05
GRID = {"max_leaf_nodes": [3, 4, 8, 16], "min_samples_leaf": [500, 2000, 5000, 10000]}
TREES = [25, 50, 100, 200, 400]


def recent(values):
    """Today's value and the 7- and 28-day averages. Last column is today."""
    values = np.atleast_2d(values)
    return np.column_stack(
        [values[:, -1], np.nanmean(values[:, -7:], axis=1), np.nanmean(values[:, -28:], axis=1)]
    )


def inputs(recent_values, target_days, days_ahead):
    """One row per target day: time of year, weekday, recent earnings, days ahead."""
    angle = 2 * np.pi * target_days.day_of_year.to_numpy() / 365.25
    return np.column_stack(
        [
            np.sin(angle),
            np.cos(angle),
            target_days.day_of_week.to_numpy(),
            np.broadcast_to(recent_values, (len(target_days), 3)),
            days_ahead,
        ]
    )


def make_pairs(earnings, scale):
    """All (today, later day) pairs in a series of earnings.

    Returns the inputs, the transformed earnings of the later day, and a table with
    both dates, days ahead and the later day's earnings in EUR.
    """
    value, days = to_model(earnings, scale), earnings.index
    known = ~np.isnan(value)
    rows, targets, info = [], [], []
    for i in range(HISTORY_DAYS - 1, len(days) - 1):
        if not known[i]:
            continue
        later = np.arange(i + 1, min(i + MAX_DAYS_AHEAD, len(days) - 1) + 1)
        later = later[known[later]]
        summary = recent(value[i - HISTORY_DAYS + 1 : i + 1])
        rows.append(inputs(summary, days[later], later - i))
        targets.append(value[later])
        info.append(np.column_stack([np.full(len(later), i), later]))
    origin, target = np.concatenate(info).T
    table = pd.DataFrame(
        {
            "today": days[origin],
            "target": days[target],
            "ahead": target - origin,
            "earnings": earnings.to_numpy()[target],
        }
    )
    return np.concatenate(rows), np.concatenate(targets), table


def make_regressor(settings):
    return HistGradientBoostingRegressor(
        learning_rate=LEARNING_RATE, early_stopping=False, random_state=0, **settings
    )


def train(earnings, scale, settings):
    x, y, _ = make_pairs(earnings, scale)
    return make_regressor(settings).fit(x, y)


def boosted_forecast(regressor, scale, days, history):
    """Forecast function for strategies.deterministic.

    history holds the earnings of the days just before days[0].
    """
    history = to_model(np.asarray(history, dtype=float)[-HISTORY_DAYS:], scale)

    def forecast(i, seen):
        future = days[i + 1 :]
        if len(future) == 0:
            return np.empty((len(seen), 0))
        seen = to_model(seen[:, -HISTORY_DAYS:], scale)
        window = np.hstack([np.broadcast_to(history, (len(seen), len(history))), seen])
        ahead = np.arange(1, len(future) + 1)
        x = np.vstack([inputs(r, future, ahead) for r in recent(window)])
        return to_euros(regressor.predict(x), scale).reshape(len(seen), len(future))

    return forecast


def tune(earnings, window_starts):
    """Choose settings by MAE in EUR on time-ordered windows.

    For each window start: train on pairs that lie entirely before it, then forecast
    from every later day to the end of the series. The windows are independent, so
    they run side by side. Returns the best settings, a table with every score, and
    the scores of strategy 1's seasonal forecast fitted on the same days.
    """
    starts = pd.to_datetime(window_starts)
    windows = Parallel(n_jobs=len(starts))(delayed(_score_window)(earnings, s) for s in starts)
    table = pd.concat([scores for scores, _ in windows], axis=1, keys=starts.strftime("%Y-%m-%d"))
    reference = pd.Series([mae for _, mae in windows], index=table.columns)
    reference["mean"] = reference.mean()
    table["mean"] = table.mean(axis=1)
    best = dict(zip(table.index.names, map(int, table["mean"].idxmin())))
    return best, table.sort_values("mean"), reference


def _score_window(earnings, start):
    """MAE in EUR of every setting, and of the seasonal forecast, for one window.

    The scale is also fitted on the days before the start only.
    """
    model = fit(earnings[earnings.index < start])
    x, y, pairs = make_pairs(earnings, model.scale)
    before = (pairs["target"] < start).to_numpy()
    after = (pairs["today"] >= start).to_numpy()
    truth = pairs["earnings"].to_numpy()[after]
    scores = {}
    for leaves, leaf_size in product(*GRID.values()):
        settings = {"max_leaf_nodes": leaves, "min_samples_leaf": leaf_size}
        regressor = make_regressor({**settings, "max_iter": max(TREES)}).fit(x[before], y[before])
        for trees, value in enumerate(regressor.staged_predict(x[after]), start=1):
            if trees in TREES:
                error = np.abs(to_euros(value, model.scale) - truth).mean()
                scores[(leaves, leaf_size, trees)] = error
    names = ["max_leaf_nodes", "min_samples_leaf", "max_iter"]
    seasonal = np.abs(seasonal_values(model, earnings, pairs[after]) - truth).mean()
    return pd.Series(scores).rename_axis(names), seasonal


def seasonal_values(model, earnings, pairs):
    """Strategy 1's forecast for a table of (today, later day) pairs."""
    deviation = pd.Series(
        to_model(earnings, model.scale) - model.season(earnings.index), index=earnings.index
    )
    today = deviation.loc[pairs["today"]].to_numpy()
    season = pd.Series(model.season(earnings.index), index=earnings.index)
    value = season.loc[pairs["target"]].to_numpy() + model.phi ** pairs["ahead"].to_numpy() * today
    return to_euros(value, model.scale)
