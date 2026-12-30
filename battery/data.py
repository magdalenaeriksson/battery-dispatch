"""Load Swiss day-ahead prices, group them by local day, flag suspicious stretches."""

from pathlib import Path

import numpy as np
import pandas as pd

PRICE_FILE = Path(__file__).resolve().parent.parent / "data" / "Switzerland.csv"
TIMEZONE = "Europe/Zurich"
FIRST_DAY = "2023-01-01"
CALIBRATION_END = "2024-12-31"
TEST_END = "2025-12-31"  # later prices are never returned: they are kept for a possible new test

# Gaps in price data are sometimes filled by drawing a straight line between two known
# prices. Real prices rarely lie on a line for long, so such stretches are flagged.
LINE_HOURS = 4  # shortest stretch that is flagged; 3 hours on a line often occur by chance
LINE_TOLERANCE = 0.0151  # EUR/MWh; prices are rounded to cents, so a line is never exact


def load_prices(last_day=CALIBRATION_END, first_day=FIRST_DAY, path=PRICE_FILE):
    """Hourly prices in time order, with columns utc, day (local date) and price (EUR/MWh).

    By default only the calibration years 2023-2024 are returned, so that the test year
    cannot be used by accident. Pass last_day=TEST_END to include 2025.
    """
    if pd.Timestamp(last_day) > pd.Timestamp(TEST_END):
        raise ValueError(f"prices after {TEST_END} are reserved and cannot be loaded")
    raw = pd.read_csv(path, usecols=["Datetime (UTC)", "Datetime (Local)", "Price (EUR/MWhe)"])
    local_day = raw["Datetime (Local)"].str[:10]
    raw = raw[(local_day >= str(first_day)[:10]) & (local_day <= str(last_day)[:10])]
    prices = pd.DataFrame(
        {
            "utc": pd.to_datetime(raw["Datetime (UTC)"]),
            "day": pd.to_datetime(raw["Datetime (Local)"].str[:10]),
            "price": raw["Price (EUR/MWhe)"].astype(float),
        }
    )
    return prices.dropna().sort_values("utc").reset_index(drop=True)


def hours_in_day(day):
    """Hours in a local calendar day: 24, but 23 or 25 on the days the clocks change."""
    start = pd.Timestamp(day).tz_localize(TIMEZONE)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TIMEZONE)
    return int((end - start) / pd.Timedelta(hours=1))


def prices_by_day(prices):
    """Series of price arrays, one per calendar day. A missing day gets an empty array."""
    groups = {day: g.to_numpy() for day, g in prices.groupby("day")["price"]}
    calendar = pd.date_range(prices["day"].min(), prices["day"].max(), freq="D")
    return pd.Series([groups.get(day, np.array([])) for day in calendar], index=calendar)


def flag_days(prices):
    """Table of suspicious stretches, with columns day, kind and hours (how many).

    Flags are for information only. They do not change or remove any price.
    """
    flags = []
    for day, values in prices_by_day(prices).items():
        missing = hours_in_day(day) - len(values)
        if len(values) == 0:
            flags.append((day, "missing day", missing))
        elif missing != 0:
            flags.append((day, "missing hours", missing))
    flags += _straight_lines(prices)
    table = pd.DataFrame(flags, columns=["day", "kind", "hours"])
    return table.sort_values(["day", "kind"]).reset_index(drop=True)


def _straight_lines(prices):
    """Flag every day that contains part of a straight line of LINE_HOURS or more."""
    price = prices["price"].to_numpy()
    hour = prices["utc"].to_numpy().astype("datetime64[h]").astype(int)
    # Three consecutive hours lie on a line if the change in price is the same in both
    # steps. bend is the difference between the two changes. on_line[i] is about the
    # hours i, i+1 and i+2, and is False if an hour is missing between them.
    bend = np.abs(price[2:] - 2 * price[1:-1] + price[:-2])
    on_line = (bend < LINE_TOLERANCE) & (hour[2:] - hour[:-2] == 2)
    flags, i = [], 0
    while i < len(on_line):
        if not on_line[i]:
            i += 1
            continue
        j = i
        while j < len(on_line) and on_line[j]:
            j += 1
        length = j - i + 2  # k overlapping triples of hours in a row cover k + 2 hours
        if length >= LINE_HOURS:
            for day in prices["day"].iloc[i : i + length].unique():
                flags.append((day, "straight line", length))
        i = j
    return flags
