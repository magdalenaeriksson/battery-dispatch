"""The test: run every strategy on 2025 with the parameters saved by calibrate.py.

This is the only script that loads 2025 prices. All parameters and choices were fixed and
committed before it was first run, so the results show how the strategies perform on a year
that had no influence on them.
"""

import json
from pathlib import Path

import numpy as np

from battery.cycle import daily_earnings
from battery.data import CALIBRATION_END, TEST_END, flag_days, load_prices
from battery.evaluate import (
    FORESIGHT,
    calibrate,
    forecast_errors,
    level_check,
    run_year,
    summarise,
)
from battery.ou import OUModel
from calibrate import show

RESULTS = Path(__file__).parent / "results"
YEAR = 2025


def main():
    # The price model and boosting settings are read from file. Training the boosting model
    # and computing the fixed threshold is repeated here, using 2023-2024 only.
    frozen = json.loads((RESULTS / "params.json").read_text())
    prices = load_prices(last_day=TEST_END)
    earnings = daily_earnings(prices)
    calibration, _ = calibrate(
        earnings, CALIBRATION_END, model=OUModel.from_dict(frozen["model"]), settings=frozen["boosting"]
    )

    assert calibration.threshold == frozen["fixed_threshold"]

    traded = run_year(calibration, earnings, YEAR)
    result = summarise(earnings, traded)
    assert (result["earnings"] <= result["earnings"][FORESIGHT] + 1e-6).all()
    errors = forecast_errors(calibration, earnings, YEAR)
    level, facts = level_check(calibration.model, earnings, YEAR)

    # Check: do days with suspicious prices matter? Run again as if they were missing.
    flags = flag_days(prices)
    flags = flags[flags["day"].dt.year == YEAR]
    blocked = earnings.copy()
    blocked[flags["day"].unique()] = np.nan
    without_flagged = summarise(blocked, run_year(calibration, blocked, YEAR))

    daily = traded.astype(int)
    daily.insert(0, "earnings", earnings[traded.index])
    daily.to_csv(RESULTS / "test_2025_daily.csv", index_label="day")
    result.to_csv(RESULTS / "test_2025.csv")
    errors.to_csv(RESULTS / "test_2025_forecast_errors.csv")
    without_flagged.to_csv(RESULTS / "test_2025_flagged_days_blocked.csv")
    level.to_csv(RESULTS / "test_2025_level.csv")
    facts.to_csv(RESULTS / "test_2025_level_facts.csv", header=["value"])
    show("TEST: calibrated on 2023-2024, run on 2025", result)
    show("Forecast errors by days ahead (EUR)", errors)
    show("Daily earnings against the model (EUR)", level)
    show("The year as a whole", facts)
    show("Flagged stretches in 2025", flags)
    show("Same test with flagged days blocked", without_flagged)


if __name__ == "__main__":
    main()
