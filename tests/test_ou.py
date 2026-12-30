"""The price model: transformation, estimation and forecast."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from battery.ou import OUModel, fit, fit_given_scale, log_density, to_euros, to_model

MODEL = OUModel(40.0, (1.3, 0.1, -0.3, 0.2, 0.0, -0.2, 0.6, 0.1, -0.5), 0.45, 0.5)


@pytest.mark.parametrize("scale", [5, 30, 100])
def test_density_in_euros_integrates_to_one(scale):
    # Every probability density has a total of 1. This fails if the Jacobian is missing.
    area = quad(lambda x: np.exp(log_density(x, 1.0, 0.6, scale)), -20 * scale, 60 * scale, limit=500)[0]
    assert area == pytest.approx(1, abs=1e-4)


def test_transform_handles_zero_and_losses():
    earnings = np.array([-13.9, 0.0, 5.0, 622.0])
    assert to_euros(to_model(earnings, 30), 30) == pytest.approx(earnings)


def test_fit_recovers_known_parameters():
    # Simulate 20 years from known parameters, then estimate them from the simulated data.
    days = pd.date_range("2000-01-01", "2019-12-31")
    earnings = pd.Series(MODEL.simulate(days, 1, seed=1)[0], index=days)
    earnings.iloc[[100, 101, 2500]] = np.nan
    fitted = fit(earnings)
    assert fitted.scale == pytest.approx(MODEL.scale, rel=0.1)
    assert fitted.phi == pytest.approx(MODEL.phi, abs=0.03)
    assert fitted.sigma == pytest.approx(MODEL.sigma, rel=0.1)


def test_scale_beats_its_neighbours():
    days = pd.date_range("2000-01-01", "2004-12-31")
    earnings = pd.Series(MODEL.simulate(days, 1, seed=2)[0], index=days)
    best = fit(earnings)
    top = fit_given_scale(earnings, best.scale)[1]
    assert top >= fit_given_scale(earnings, best.scale * 1.1)[1]
    assert top >= fit_given_scale(earnings, best.scale / 1.1)[1]


def test_forecast_is_the_median_of_simulated_days():
    days = pd.date_range("2024-03-01", periods=4)
    rng = np.random.default_rng(3)
    deviation = np.full(200_000, 0.8)
    for _ in range(3):
        deviation = MODEL.phi * deviation + MODEL.sigma * rng.standard_normal(len(deviation))
    simulated = to_euros(MODEL.season(days[3:]) + deviation, MODEL.scale)
    assert MODEL.forecast(0.8, days[1:])[-1] == pytest.approx(np.median(simulated), rel=0.01)


def test_forecast_starts_from_today_and_fades_to_season():
    days = pd.date_range("2024-03-01", periods=60)
    deviation = MODEL.deviation(300.0, days[0])
    forecast = MODEL.forecast(deviation, days[1:])
    season_only = MODEL.forecast(0.0, days[1:])
    assert forecast[0] > season_only[0]
    assert forecast[-1] == pytest.approx(season_only[-1])
    assert MODEL.forecast(np.array([deviation, 0.0]), days[1:])[1] == pytest.approx(season_only)
