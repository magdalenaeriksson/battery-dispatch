"""Price model: how the earnings of one cycle vary over the year and from day to day.

    asinh(earnings / scale) = seasonal value of the day + deviation
    deviation tomorrow      = phi * deviation today + sigma * noise

First line. asinh(x) = log(x + sqrt(x^2 + 1)) behaves like a logarithm when x is large, so
a few extreme days do not dominate the fit. Unlike a logarithm, it also accepts zero and
negative earnings. The scale (EUR) sets roughly where the logarithmic behaviour begins.
Values on this scale are called "transformed" below. The seasonal value is the expected value
of the transformed earnings if only the date is known. The deviation is the rest.

Second line. The deviation follows an Ornstein-Uhlenbeck (OU) process: it is pulled back
towards zero while new random shocks arrive. In daily steps, phi is the share of today's
deviation that remains tomorrow, sigma is the standard deviation of one day's shock, and
noise is an independent standard normal draw. In the usual continuous-time notation,
phi = exp(-mean-reversion speed).
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def to_model(earnings, scale):
    """Transform earnings in EUR: asinh(earnings / scale)."""
    return np.arcsinh(np.asarray(earnings, dtype=float) / scale)


def to_euros(value, scale):
    """Inverse of to_model: from a transformed value back to EUR.

    Converting the forecast mean of the transformed value gives the median of the earnings,
    not their mean. The median is called the "typical" day in this code.
    """
    return scale * np.sinh(value)


def season_matrix(days):
    """Explanatory variables of the regression for the seasonal value: a row per day, 9 columns.

    Three columns describe a yearly wave: a constant, a sine and a cosine. They are repeated
    for Saturdays and for Sundays (zero on other days), so that the difference between
    weekends and weekdays can itself change over the year.
    """
    days = pd.DatetimeIndex(days)
    angle = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    wave = np.column_stack([np.ones(len(days)), np.sin(angle), np.cos(angle)])
    saturday = (days.day_of_week.to_numpy() == 5)[:, None]
    sunday = (days.day_of_week.to_numpy() == 6)[:, None]
    return np.hstack([wave, wave * saturday, wave * sunday])


@dataclass(frozen=True)
class OUModel:
    """The price model with its parameters. See the top of this file for the equations."""

    scale: float
    season_weights: tuple
    phi: float
    sigma: float

    def season(self, days):
        """Expected transformed earnings of each day if only its date is known."""
        return season_matrix(days) @ np.array(self.season_weights)

    @property
    def stationary_sd(self):
        """Standard deviation of the deviation on a day about which nothing else is known."""
        return self.sigma / np.sqrt(1 - self.phi**2)

    @property
    def half_life_days(self):
        """Number of days after which half of a deviation is expected to remain."""
        return np.log(0.5) / np.log(self.phi)

    def deviation(self, earnings, day):
        """How far one day's earnings are from the seasonal value (transformed)."""
        return to_model(earnings, self.scale) - self.season([day])[0]

    def forecast(self, deviation, future_days):
        """Median earnings (EUR) forecast for the days that follow today.

        The forecast is the seasonal value plus what is expected to remain of today's
        deviation: phi of it after one day, phi^2 after two days, and so on.
        deviation is a single number, or an array with one value per path.
        """
        fade = self.phi ** np.arange(1, len(future_days) + 1)
        return to_euros(self.season(future_days) + np.multiply.outer(deviation, fade), self.scale)

    def average(self, days):
        """Mean earnings (EUR) expected on each day when only its date is known.

        The mean is higher than the median, because very good days lie further above the
        median than bad days lie below it. For normal noise, the mean of
        sinh(m + sd * noise) is exp(sd^2 / 2) * sinh(m).
        """
        return np.exp(self.stationary_sd**2 / 2) * to_euros(self.season(days), self.scale)

    def simulate(self, days, n_paths, seed):
        """Draw random years of daily earnings (EUR) from the model, one row per path."""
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
        """Rebuild a model from the output of to_dict."""
        return cls(**{**values, "season_weights": tuple(values["season_weights"])})


def log_density(earnings, mean, sd, scale):
    """Log probability density of earnings in EUR, if asinh(earnings / scale) is normal.

    mean and sd describe the transformed value. The second term, the Jacobian, is the log
    derivative of asinh(earnings / scale). It turns a density per transformed unit into a
    density per EUR. This is needed to compare scales: a larger scale squeezes the
    transformed values together, which alone would make them look more likely.
    """
    normal = -0.5 * np.log(2 * np.pi * sd**2) - 0.5 * ((to_model(earnings, scale) - mean) / sd) ** 2
    jacobian = -0.5 * np.log(np.asarray(earnings) ** 2 + scale**2)
    return normal + jacobian


def fit_given_scale(earnings, scale):
    """Estimate all other parameters for a given scale.

    First the seasonal weights by least squares, then phi and sigma by maximum likelihood on
    the deviations that remain. Returns the model and the log-likelihood of the earnings in
    EUR. Missing days are skipped, so two observations can be more than one day apart.
    """
    observed = earnings.dropna()
    season = season_matrix(observed.index)
    value = to_model(observed, scale)
    weights = np.linalg.lstsq(season, value, rcond=None)[0]
    deviation = value - season @ weights
    # Days between an observation and the one before it: 1, or more after a missing day.
    gap = np.diff(observed.index.to_numpy()).astype("timedelta64[D]").astype(int)

    def predict(phi):
        """Mean and variance of each deviation, given the observation before it.

        The variance is in units of sigma^2. The first day has no day before it, so it gets
        the long-run mean (zero) and the long-run variance.
        """
        mean = np.concatenate([[0.0], phi**gap * deviation[:-1]])
        variance = np.concatenate([[1.0], 1 - phi ** (2.0 * gap)]) / (1 - phi**2)
        return mean, variance

    def solve(phi):
        """The best sigma for this phi (it has a closed form), and the log-likelihood."""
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
    """Estimate all parameters. Among scales from EUR 3 to 300, the most likely one is used."""
    best = minimize_scalar(
        lambda log_scale: -fit_given_scale(earnings, np.exp(log_scale))[1],
        bounds=(np.log(3), np.log(300)),
        method="bounded",
    )
    return fit_given_scale(earnings, np.exp(best.x))[0]
