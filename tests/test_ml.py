"""Strategy 4 (gradient boosting), and that the test year cannot influence calibration."""

import numpy as np
import pandas as pd
import pytest

from battery import ml
from battery.evaluate import calibrate, run_year
from battery.ou import to_euros, to_model
from battery.strategies import deterministic, perfect_foresight, run, total

SETTINGS = {"max_leaf_nodes": 4, "min_samples_leaf": 500, "max_iter": 20}


@pytest.fixture(scope="module")
def earnings(model):
    """Three simulated years, with missing days."""
    days = pd.date_range("2023-01-01", "2025-12-31")
    values = model.simulate(days, 1, seed=21)[0]
    values[[200, 650, 800]] = np.nan
    return pd.Series(values, index=days)


@pytest.fixture(scope="module")
def regressor(model, earnings):
    return ml.train(earnings[:"2024-12-31"], model.scale, SETTINGS)


@pytest.fixture(scope="module")
def decide(regressor, model, year):
    history = np.full(ml.HISTORY_DAYS, 80.0)
    return deterministic(ml.boosted_forecast(regressor, model.scale, year, history))


def test_pairs_match_the_series(model, earnings):
    x, y, pairs = ml.make_pairs(earnings[:"2023-06-30"], model.scale)
    row = pairs.sample(1, random_state=1).index[0]
    today, target = pairs.loc[row, "today"], pairs.loc[row, "target"]
    value = pd.Series(to_model(earnings, model.scale), index=earnings.index)
    week = value[today - pd.Timedelta(days=6) : today].mean()
    month = value[today - pd.Timedelta(days=27) : today].mean()
    assert x[row, 2:] == pytest.approx(
        [target.day_of_week, value[today], week, month, (target - today).days]
    )
    assert y[row] == value[target]
    assert (pairs["target"] > pairs["today"]).all()
    assert pairs["target"].max() <= pd.Timestamp("2023-06-30")


def test_forecast_uses_the_training_inputs_and_the_same_conversion(model, earnings, regressor):
    x, _, pairs = ml.make_pairs(earnings, model.scale)
    days = pd.date_range("2025-01-01", "2025-12-31")
    forecast = ml.boosted_forecast(regressor, model.scale, days, earnings[:"2024-12-31"])
    i = 45
    made = forecast(i, earnings["2025"].to_numpy()[None, : i + 1])[0]
    same = (pairs["today"] == days[i]).to_numpy()
    expected = to_euros(regressor.predict(x[same]), model.scale)
    assert made[pairs["ahead"][same] - 1] == pytest.approx(expected)


def test_strategy_4_obeys_the_rules(model, year, decide):
    # The first two rules of test_rules.py. The next test covers use of the future.
    earnings = model.simulate(year, 5, seed=22)
    best = total(earnings, perfect_foresight(earnings))
    assert (total(earnings, run(decide, earnings)) <= best + 1e-6).all()
    assert (run(decide, earnings, cycles=len(year)) == (earnings > 0)).all()


def test_strategy_4_does_not_use_the_future(model, year, decide):
    earnings = model.simulate(year, 5, seed=23)
    for day in [0, 150]:
        scrambled = earnings.copy()
        scrambled[:, day + 1 :] *= 3
        before, after = run(decide, earnings), run(decide, scrambled)
        assert (before[:, : day + 1] == after[:, : day + 1]).all()


def test_test_year_cannot_change_the_calibration(earnings):
    # Change all 2025 earnings. Everything estimated up to 2024 must stay exactly the same.
    changed = earnings.copy()
    changed["2025"] = 5 * changed["2025"] + 100
    windows = ["2024-07-01", "2024-10-01"]
    small = {"max_leaf_nodes": [4], "min_samples_leaf": [500, 2000]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ml, "GRID", small)
        patch.setattr(ml, "TREES", [10, 20])
        patch.setattr(ml, "Parallel", lambda n_jobs: list)  # run in this process
        patch.setattr(ml, "delayed", lambda f: f)
        a, _ = calibrate(earnings, "2024-12-31", windows)
        b, _ = calibrate(changed, "2024-12-31", windows)
    assert a.model == b.model and a.settings == b.settings
    x, _, _ = ml.make_pairs(earnings["2023"], a.model.scale)
    assert (a.regressor.predict(x) == b.regressor.predict(x)).all()


def test_scrambling_the_test_year_keeps_earlier_decisions(model, earnings):
    calibration, _ = calibrate(earnings, "2024-12-31", model=model, settings=SETTINGS)
    changed = earnings.copy()
    changed["2025-06-01":] *= 0.2
    a, b = (run_year(calibration, e, 2025)[:"2025-05-31"] for e in (earnings, changed))
    without_hindsight = [name for name in a if "foresight" not in name]
    assert len(without_hindsight) == 5
    assert (a[without_hindsight] == b[without_hindsight]).all(axis=None)
    assert (a["3 Perfect foresight"] != b["3 Perfect foresight"]).any()
