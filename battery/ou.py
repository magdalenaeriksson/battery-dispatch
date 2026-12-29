"""Seasonal OU model of what one cycle earns each day.

    asinh(earnings / scale) = season(day) + deviation
    deviation tomorrow      = phi * deviation today + sigma * noise

phi = exp(-speed) is the daily version of the OU mean-reversion speed, and sigma
is the size of one day's shock.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def to_model(earnings, scale):
    return np.arcsinh(np.asarray(earnings, dtype=float) / scale)


def to_euros(value, scale):
    """Inverse of to_model. Applied to a forecast mean it gives the typical (median) day."""
    return scale * np.sinh(value)


def season_matrix(days):
    """One yearly wave, plus Saturday and Sunday effects that vary over the year."""
    days = pd.DatetimeIndex(days)
    angle = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    wave = np.column_stack([np.ones(len(days)), np.sin(angle), np.cos(angle)])
    saturday = (days.day_of_week.to_numpy() == 5)[:, None]
    sunday = (days.day_of_week.to_numpy() == 6)[:, None]
    return np.hstack([wave, wave * saturday, wave * sunday])


@dataclass(frozen=True)
class OUModel:
    scale: float
    season_weights: tuple
    phi: float
    sigma: float

    def season(self, days):
        return season_matrix(days) @ np.array(self.season_weights)

    @property
    def stationary_sd(self):
        return self.sigma / np.sqrt(1 - self.phi**2)

    @property
    def half_life_days(self):
        return np.log(0.5) / np.log(self.phi)

    def deviation(self, earnings, day):
        """How far one day's earnings are from season, on the model scale."""
        return to_model(earnings, self.scale) - self.season([day])[0]

    def forecast(self, deviation, future_days):
        """Typical earnings (EUR) on the days that follow today.

        deviation is today's, for one path or for an array of paths (one row each).
        """
        fade = self.phi ** np.arange(1, len(future_days) + 1)
        return to_euros(self.season(future_days) + np.multiply.outer(deviation, fade), self.scale)

    def average(self, days):
        """Average earnings (EUR) expected on each day, knowing only its date.

        Higher than the typical day, because the scale is skewed: the average of
        sinh(m + sd * noise) is exp(sd^2 / 2) * sinh(m).
        """
        return np.exp(self.stationary_sd**2 / 2) * to_euros(self.season(days), self.scale)

    def simulate(self, days, n_paths, seed):
        """Simulated earnings (EUR), one row per path."""
        noise = np.random.default_rng(seed).standard_normal((n_paths, len(days)))
        deviation = np.empty_like(noise)
        deviation[:, 0] = self.stationary_sd * noise[:, 0]
        for i in range(1, len(days)):
            deviation[:, i] = self.phi * deviation[:, i - 1] + self.sigma * noise[:, i]
        return to_euros(self.season(days) + deviation, self.scale)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**{**values, "season_weights": tuple(values["season_weights"])})


def log_density(earnings, mean, sd, scale):
    """Log density of earnings in EUR when asinh(earnings / scale) is normal.

    The last term is the Jacobian of the transform. Without it the density would be
    per unit of transformed earnings, and different scales could not be compared.
    """
    normal = -0.5 * np.log(2 * np.pi * sd**2) - 0.5 * ((to_model(earnings, scale) - mean) / sd) ** 2
    jacobian = -0.5 * np.log(np.asarray(earnings) ** 2 + scale**2)
    return normal + jacobian


def fit_given_scale(earnings, scale):
    """Season by least squares, then phi and sigma by maximum likelihood.

    Returns the model and its log-likelihood in EUR. Missing days are skipped: the
    next observed day then sits two or more steps after the last one.
    """
    observed = earnings.dropna()
    season = season_matrix(observed.index)
    value = to_model(observed, scale)
    weights = np.linalg.lstsq(season, value, rcond=None)[0]
    deviation = value - season @ weights
    gap = np.diff(observed.index.to_numpy()).astype("timedelta64[D]").astype(int)

    def predict(phi):
        """Mean of each day given the one before, and its variance relative to sigma^2."""
        mean = np.concatenate([[0.0], phi**gap * deviation[:-1]])
        variance = np.concatenate([[1.0], 1 - phi ** (2.0 * gap)]) / (1 - phi**2)
        return mean, variance

    def solve(phi):
        mean, variance = predict(phi)
        sigma = np.sqrt(np.mean((deviation - mean) ** 2 / variance))
        densities = log_density(
            observed.to_numpy(), season @ weights + mean, sigma * np.sqrt(variance), scale
        )
        return sigma, densities.sum()

    phi = minimize_scalar(lambda p: -solve(p)[1], bounds=(1e-4, 0.999), method="bounded").x
    sigma, log_likelihood = solve(phi)
    model = OUModel(float(scale), tuple(map(float, weights)), float(phi), float(sigma))
    return model, float(log_likelihood)


def fit(earnings):
    """Fit all parameters. The scale is the one with the highest likelihood in EUR."""
    best = minimize_scalar(
        lambda log_scale: -fit_given_scale(earnings, np.exp(log_scale))[1],
        bounds=(np.log(3), np.log(300)),
        method="bounded",
    )
    return fit_given_scale(earnings, np.exp(best.x))[0]
