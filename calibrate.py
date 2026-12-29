"""Everything that happens before the test year is opened. Never loads 2025 prices.

    python calibrate.py            all three parts
    python calibrate.py trial      calibrate on 2023, run every strategy on 2024
    python calibrate.py final      calibrate on 2023-2024 and freeze the choices
    python calibrate.py simulate   strategies 1, 2 and the reference lines on simulated years

The parts do not depend on each other, so they can run at the same time.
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
    fixed_bar,
    level_for,
    naive,
    perfect_foresight,
    run,
    seasonal_forecast,
    total,
)

RESULTS = Path(__file__).parent / "results"
TRIAL_WINDOWS = ["2023-07-01", "2023-10-01"]
FINAL_WINDOWS = ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]
SIMULATED_YEARS = 1000
SHIFTS = {"as the model expects": 1.0, "25% higher": 1.25, "25% lower": 0.75}


def show(title, table):
    print(f"\n{title}\n{table.to_string(float_format=lambda v: f'{v:,.3f}')}")


def trial(earnings):
    calibration, (scores, reference) = calibrate(earnings, "2023-12-31", TRIAL_WINDOWS)
    result = summarise(earnings, run_year(calibration, earnings, 2024))
    errors = forecast_errors(calibration, earnings, 2024)
    result.to_csv(RESULTS / "trial_2024.csv")
    errors.to_csv(RESULTS / "trial_2024_forecast_errors.csv")
    print("\nTRIAL model:", calibration.model, "\nboosting settings:", calibration.settings)
    print("fixed bar:", calibration.bar)
    show("TRIAL tuning, MAE (EUR), best five", scores.head())
    show("TRIAL tuning, seasonal forecast on the same windows", reference)
    show("TRIAL: calibrated on 2023, run on 2024", result)
    show("TRIAL: forecast errors by days ahead (EUR)", errors)
    level, facts = level_check(calibration.model, earnings, 2024)
    level.to_csv(RESULTS / "trial_2024_level.csv")
    show("TRIAL: daily earnings in 2024 against the model (EUR)", level)
    show("TRIAL: the year as a whole", facts)


def final(earnings):
    calibration, (scores, reference) = calibrate(earnings, "2024-12-31", FINAL_WINDOWS)
    frozen = {
        "model": calibration.model.to_dict(),
        "boosting": calibration.settings,
        "fixed_bar": calibration.bar,
    }
    (RESULTS / "params.json").write_text(json.dumps(frozen, indent=2) + "\n")
    scores.to_csv(RESULTS / "tuning.csv")
    print("\nFINAL model:", calibration.model, "\nboosting settings:", calibration.settings)
    print("fixed bar:", calibration.bar)
    show("FINAL tuning, MAE (EUR), best five", scores.head())
    show("FINAL tuning, seasonal forecast on the same windows", reference)


def simulate(earnings):
    """Years drawn from the fitted model, also with all earnings shifted by 25%.

    The strategies keep the original parameters and are not told about the shift.
    Every case uses the same random draws.
    """
    model = fit(earnings[:"2024-12-31"])
    days = pd.date_range("2025-01-01", "2025-12-31")
    base = model.simulate(days, SIMULATED_YEARS, seed=2025)
    program = DynamicProgram(model, days)
    rules = {
        "naive": naive(),
        "fixed bar": fixed_bar(level_for(earnings[:"2024-12-31"]), len(days)),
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
        for other in ("1 deterministic", "fixed bar"):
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
