"""Load Swiss day-ahead prices, group them by local day, flag suspicious stretches."""

from pathlib import Path

import numpy as np
import pandas as pd

PRICE_FILE = Path(__file__).resolve().parent.parent / "data" / "Switzerland.csv"
TIMEZONE = "Europe/Zurich"
FIRST_DAY = "2023-01-01"
CALIBRATION_END = "2024-12-31"
TEST_END = "2025-12-31"  # rows after this day are never returned

LINE_HOURS = 4  # flag this many hours or more on a straight line
LINE_TOLERANCE = 0.0151  # prices are rounded to cents, so allow for rounding


def load_prices(last_day=CALIBRATION_END, first_day=FIRST_DAY, path=PRICE_FILE):
    """Hourly prices with columns utc, day (local date) and price, in time order.

    The default stops at the end of 2024. The test year must be asked for.
    """
    if pd.Timestamp(last_day) > pd.Timestamp(TEST_END):
        raise ValueError(f"data after {TEST_END} stays closed")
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
    """Number of hours in a local calendar day: 24, or 23 / 25 when clocks change."""
    start = pd.Timestamp(day).tz_localize(TIMEZONE)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TIMEZONE)
    return int((end - start) / pd.Timedelta(hours=1))


def prices_by_day(prices):
    """Series of price arrays, one per calendar day. A missing day gets an empty array."""
    groups = {day: g.to_numpy() for day, g in prices.groupby("day")["price"]}
    calendar = pd.date_range(prices["day"].min(), prices["day"].max(), freq="D")
    return pd.Series([groups.get(day, np.array([])) for day in calendar], index=calendar)


def flag_days(prices):
    """Table of suspicious stretches: day, kind and number of hours concerned."""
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
    """One flag per local day touched by a run of LINE_HOURS or more on a line."""
    price = prices["price"].to_numpy()
    hour = prices["utc"].to_numpy().astype("datetime64[h]").astype(int)
    # Point i continues a line if points i-2, i-1, i are consecutive hours on a line.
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
        length = j - i + 2
        if length >= LINE_HOURS:
            for day in prices["day"].iloc[i : i + length].unique():
                flags.append((day, "straight line", length))
        i = j
    return flags
