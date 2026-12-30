"""Draw the two figures in the README from the files in results/. Loads no prices."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from battery.evaluate import BOOSTED, FIXED, FORESIGHT, NAIVE, PROGRAM, SEASONAL
from battery.ou import OUModel, to_euros
from battery.strategies import YEARLY_CYCLES, DynamicProgram

ROOT = Path(__file__).parent
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LIGHT_BLUE, DARK_BLUE = "#84b9f3", "#0e3d7e"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)


def new_figure(title, subtitle, days):
    """An empty chart with months on the horizontal axis and room for names on the right."""
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.72, top=0.83, bottom=0.08)
    fig.text(0.02, 0.945, title, fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.89, subtitle, color=MUTED)
    ax.set_xlim(days[0], days[-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for label in ax.get_xticklabels():
        label.set_ha("left")
    return fig, ax


def name_line(ax, y, text, **line):
    """Write a line's name to the right of the plot, next to a short sample of the line."""
    ax.plot([1.02, 1.06], [y, y], transform=ax.get_yaxis_transform(), clip_on=False, **line)
    ax.text(1.075, y, text, transform=ax.get_yaxis_transform(), va="center")


def trading_threshold(program, i, cycles_left):
    """The lowest earnings (EUR) at which strategy 2 trades on day i.

    High earnings today also raise the forecast for the next days, and with it the
    opportunity cost of a cycle. So the threshold is the point where today's earnings first
    reach the opportunity cost that belongs to those same earnings.
    """
    today = to_euros(program.model.season([program.days[i]])[0] + program.grid, program.model.scale)
    cost = program.later[i, cycles_left] - program.later[i, cycles_left - 1]
    trade = np.flatnonzero((today >= cost) & (today > 0))[0]
    if trade == 0 or today[trade - 1] <= 0:
        return max(cost[trade], 0.0)
    # The switch lies between two grid points: interpolate linearly to find where
    # earnings minus opportunity cost is zero.
    before, after = (today - cost)[trade - 1], (today - cost)[trade]
    share = -before / (after - before)
    return today[trade - 1] + share * (today[trade] - today[trade - 1])


def draw_threshold():
    """Figure 1: the threshold of strategy 2 over the year, for three numbers of cycles left."""
    frozen = json.loads((ROOT / "results" / "params.json").read_text())
    days = pd.date_range("2025-01-01", "2025-12-31")
    program = DynamicProgram(OUModel.from_dict(frozen["model"]), days)
    days_left = len(days) - np.arange(len(days))
    # "On schedule": the 250 cycles are used up evenly, so 125 are left at mid-year.
    on_schedule = np.round(YEARLY_CYCLES * days_left / len(days)).astype(int)
    # The last two weeks are left out. With so few days left, one cycle more or less
    # changes the threshold a lot, and the lines jump up and down.
    shown = days[days <= "2025-12-15"]
    fig, ax = new_figure(
        "The fewer cycles left, the higher the threshold for trading",
        "Lowest daily earnings at which strategy 2 trades (EUR, 7-day average)",
        shown,
    )
    ax.set_ylim(0, 120)
    cases = {
        -20: ("20 fewer cycles left\nthan on schedule", DARK_BLUE, 112),
        0: ("On schedule: 250\ncycles used evenly\nover the year", BLUE, 40),
        20: ("20 more cycles left\nthan on schedule", LIGHT_BLUE, 6),
    }
    for extra, (name, color, name_y) in cases.items():
        left = on_schedule + extra
        use = np.flatnonzero((left >= 1) & (left <= YEARLY_CYCLES))
        line = pd.Series([trading_threshold(program, i, left[i]) for i in use], index=days[use])
        line = line.rolling(7, center=True, min_periods=1).mean()[: shown[-1]]
        line = line[line <= ax.get_ylim()[1]]
        ax.plot(line.index, line, color=color, clip_on=False, zorder=3)
        name_line(ax, name_y, name, color=color)
    save(fig, "threshold.png")


def draw_gap():
    """Figure 2: cumulative earnings in 2025, minus those of perfect foresight."""
    daily = pd.read_csv(ROOT / "results" / "test_2025_daily.csv", index_col="day", parse_dates=True)
    earned = daily.drop(columns="earnings").mul(daily["earnings"], axis=0).fillna(0).cumsum()
    gap = earned.sub(earned[FORESIGHT], axis=0)
    fig, ax = new_figure(
        "Strategies that run out of cycles early fall behind",
        "2025: cumulative earnings minus those of perfect foresight (EUR)",
        gap.index,
    )
    ax.set_ylim(-4000, 2000)
    ax.yaxis.set_major_locator(plt.MultipleLocator(1000))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace("-", "\u2212"))
    foresight = {"color": MUTED, "lw": 1.5, "ls": (0, (4, 2.7))}
    ax.axhline(0, zorder=1, **foresight)
    name_line(ax, 0, "3 Perfect foresight", **foresight)
    lines = {
        NAIVE: ("Naive", "#b5b5b5", -3680),
        FIXED: ("Fixed threshold", "#7a7a7a", -1480),
        SEASONAL: ("1 Deterministic, seasonal", ORANGE, -1110),
        PROGRAM: ("2 Dynamic program", BLUE, -740),
        BOOSTED: ("4 Deterministic, boosting", AQUA, -370),
    }
    for column, (name, color, name_y) in lines.items():
        ax.plot(gap.index, gap[column], color=color)
        name_line(ax, name_y, name, color=color)
    save(fig, "gap_2025.png")


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / name)
    plt.close(fig)


if __name__ == "__main__":
    draw_threshold()
    draw_gap()
