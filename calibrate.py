"""Everything that is done before the 2025 test. Never loads 2025 prices.

    python calibrate.py            all three parts below
    python calibrate.py trial      trial run: calibrate on 2023, run every strategy on 2024
    python calibrate.py final      calibrate on 2023-2024 and save the parameters for the test
    python calibrate.py simulate   run strategies 1 and 2, the naive rule and the fixed
                                   threshold on 1,000 simulated years

The parts do not depend on each other, so they can run at the same time. The results are
written to results/.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from battery.cycle import daily_earnings
from battery.data import flag_days, load_prices
from battery.evaluate import calibrate, forecast_errors, level_check, run_year, summarise
from battery.ou import fit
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

RESULTS = Path(__file__).parent / "results"
# Dates used to choose the boosting settings: train before each date, score after it.
TRIAL_WINDOWS = ["2023-07-01", "2023-10-01"]
FINAL_WINDOWS = ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]
SIMULATED_YEARS = 1000
# All simulated earnings are multiplied by this factor, to see what happens when a year is
# better or worse than the price model expects.
SHIFTS = {"as the model expects": 1.0, "25% higher": 1.25, "25% lower": 0.75}


def show(title, table):
    """Print a table with a title."""
    print(f"\n{title}\n{table.to_string(float_format=lambda v: f'{v:,.3f}')}")


def trial(earnings):
    """Rehearse the whole method on known data: calibrate on 2023, run on 2024."""
    calibration, (scores, reference) = calibrate(earnings, "2023-12-31", TRIAL_WINDOWS)
    result = summarise(earnings, run_year(calibration, earnings, 2024))
    errors = forecast_errors(calibration, earnings, 2024)
    result.to_csv(RESULTS / "trial_2024.csv")
    errors.to_csv(RESULTS / "trial_2024_forecast_errors.csv")
    print("\nTRIAL model:", calibration.model, "\nboosting settings:", calibration.settings)
    print("fixed threshold (EUR):", calibration.threshold)
    show("TRIAL tuning, MAE (EUR), best five", scores.head())
    show("TRIAL tuning, seasonal forecast on the same windows", reference)
    show("TRIAL: calibrated on 2023, run on 2024", result)
    show("TRIAL: forecast errors by days ahead (EUR)", errors)
    level, facts = level_check(calibration.model, earnings, 2024)
    level.to_csv(RESULTS / "trial_2024_level.csv")
    show("TRIAL: daily earnings in 2024 against the model (EUR)", level)
    show("TRIAL: the year as a whole", facts)


def final(earnings):
    """Calibrate on 2023-2024 and save the parameters that backtest.py will use unchanged."""
    calibration, (scores, reference) = calibrate(earnings, "2024-12-31", FINAL_WINDOWS)
    frozen = {
        "model": calibration.model.to_dict(),
        "boosting": calibration.settings,
        "fixed_threshold": calibration.threshold,
    }
    (RESULTS / "params.json").write_text(json.dumps(frozen, indent=2) + "\n")
    scores.to_csv(RESULTS / "tuning.csv")
    print("\nFINAL model:", calibration.model, "\nboosting settings:", calibration.settings)
    print("fixed threshold (EUR):", calibration.threshold)
    show("FINAL tuning, MAE (EUR), best five", scores.head())
    show("FINAL tuning, seasonal forecast on the same windows", reference)


def simulate(earnings):
    """How much do the strategies differ, and how much does that vary from year to year?

    One real year cannot answer this, so the strategies are run on many years drawn at
    random from the price model. This is repeated with all earnings 25% higher and 25% lower,
    while the strategies still assume the original model. All three cases use the same
    random draws, so they differ only in the size of the earnings.
    """
    model = fit(earnings[:"2024-12-31"])
    days = pd.date_range("2025-01-01", "2025-12-31")
    base = model.simulate(days, SIMULATED_YEARS, seed=2025)
    program = DynamicProgram(model, days)
    rules = {
        "naive": naive(),
        "fixed threshold": fixed_threshold(
            threshold_for_cycles(earnings[:"2024-12-31"]), len(days)
        ),
        "1 deterministic": deterministic(seasonal_forecast(model, days)),
        "2 dynamic program": program.decide,
    }
    rows, gaps = [], []
    for case, factor in SHIFTS.items():
        years = factor * base
        best = total(years, perfect_foresight(years))
        earned = {}
        for name, decide in rules.items():
            traded = run(decide, years)
            earned[name] = total(years, traded)
            rows.append(
                {
                    "case": case,
                    "strategy": name,
                    "earnings": earned[name].mean(),
                    "share of foresight": (earned[name] / best).mean(),
                    "cycles unused": YEARLY_CYCLES - traded.sum(axis=1).mean(),
                }
            )
        for other in ("1 deterministic", "fixed threshold"):
            gap = pd.Series(earned["2 dynamic program"] - earned[other])
            gaps.append(
                {
                    "case": case,
                    "2 minus": other,
                    "mean gap": gap.mean(),
                    "sd": gap.std(),
                    "5%": gap.quantile(0.05),
                    "95%": gap.quantile(0.95),
                    "years where 2 wins": (gap > 0).mean(),
                }
            )
    table = pd.DataFrame(rows).set_index(["case", "strategy"])
    gap_table = pd.DataFrame(gaps).set_index(["case", "2 minus"])
    table.to_csv(RESULTS / "simulated_years.csv")
    gap_table.to_csv(RESULTS / "simulated_gap.csv")
    show(f"SIMULATED: average of {SIMULATED_YEARS} years", table)
    show("SIMULATED: strategy 2 minus another strategy (EUR a year)", gap_table)


if __name__ == "__main__":
    prices = load_prices()
    daily = daily_earnings(prices)
    RESULTS.mkdir(exist_ok=True)
    parts = {"trial": trial, "final": final, "simulate": simulate}
    for name in sys.argv[1:] or parts:
        parts[name](daily)
    if not sys.argv[1:] or "final" in sys.argv:
        show("Flagged stretches, 2023-2024", flag_days(prices))
