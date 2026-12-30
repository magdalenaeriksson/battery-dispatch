"""Shared by all tests: a price model and a year of dates."""

import pandas as pd
import pytest

from battery.ou import OUModel


@pytest.fixture(scope="session")
def model():
    """A price model with parameters close to those estimated from 2023-2024."""
    return OUModel(40.0, (1.1, -0.2, 0.0, 0.15, 0.1, -0.65, 0.6, 0.05, -0.75), 0.45, 0.47)


@pytest.fixture(scope="session")
def year():
    return pd.date_range("2023-01-01", "2023-12-31")
