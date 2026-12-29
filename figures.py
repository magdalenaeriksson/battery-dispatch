"""The two README figures, drawn from results/ only. Does not load any prices."""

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
    """Name a line to the right of the plot, next to a short piece of that line."""
    ax.plot([1.02, 1.06], [y, y], transform=ax.get_yaxis_transform(), clip_on=False, **line)
    ax.text(1.075, y, text, transform=ax.get_yaxis_transform(), va="center")


def least_to_trade(program, i, cycles_left):
    """The earnings at which strategy 2 switches from waiting to trading on day i."""
    today = to_euros(program.model.season([program.days[i]])[0] + program.grid, program.model.scale)
    cost = program.later[i, cycles_left] - program.later[i, cycles_left - 1]
    trade = np.flatnonzero((today >= cost) & (today > 0))[0]
    if trade == 0 or today[trade - 1] <= 0:
        return max(cost[trade], 0.0)
    # Cross point of the two lines between the last grid point that waits and the next.
    before, after = (today - cost)[trade - 1], (today - cost)[trade]
    share = -before / (after - before)
    return today[trade - 1] + share * (today[trade] - today[trade - 1])


def draw_bar():
    """Figure 1: what a day must earn, for different numbers of cycles left."""
    frozen = json.loads((ROOT / "results" / "params.json").read_text())
    days = pd.date_range("2025-01-01", "2025-12-31")
    program = DynamicProgram(OUModel.from_dict(frozen["model"]), days)
    days_left = len(days) - np.arange(len(days))
    on_pace = np.round(YEARLY_CYCLES * days_left / len(days)).astype(int)
    # The last two weeks are left out: there a single cycle swings the line.
    shown = days[days <= "2025-12-15"]
    fig, ax = new_figure(
        "The fewer cycles left, the more a day must earn",
        "Least a day must earn before the dynamic program trades (EUR, 7-day average)",
        shown,
    )
    ax.set_ylim(0, 120)
    cases = {
        -20: ("20 fewer cycles left\nthan on pace", DARK_BLUE, 112),
        0: ("On pace: cycles left\nspread evenly over\nthe rest of the year", BLUE, 40),
        20: ("20 more cycles left\nthan on pace", LIGHT_BLUE, 6),
    }
    for extra, (name, color, name_y) in cases.items():
        left = on_pace + extra
        use = np.flatnonzero((left >= 1) & (left <= YEARLY_CYCLES))
        bar = pd.Series([least_to_trade(program, i, left[i]) for i in use], index=days[use])
        bar = bar.rolling(7, center=True, min_periods=1).mean()[: shown[-1]]
        bar = bar[bar <= ax.get_ylim()[1]]
        ax.plot(bar.index, bar, color=color, clip_on=False)
        name_line(ax, name_y, name, color=color)
    save(fig, "bar.png")


def draw_gap():
    """Figure 2: earnings so far in 2025, minus those of perfect foresight."""
    daily = pd.read_csv(ROOT / "results" / "test_2025_daily.csv", index_col="day", parse_dates=True)
    earned = daily.drop(columns="earnings").mul(daily["earnings"], axis=0).fillna(0).cumsum()
    gap = earned.sub(earned[FORESIGHT], axis=0)
    fig, ax = new_figure(
        "Running out of cycles early is what costs money",
        "2025: earnings so far, minus those of perfect foresight (EUR)",
        gap.index,
    )
    ax.set_ylim(-4000, 2000)
    ax.yaxis.set_major_locator(plt.MultipleLocator(1000))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace("-", "\u2212"))
    foresight = {"color": MUTED, "lw": 1.5, "ls": (0, (4, 2.7))}
    ax.axhline(0, zorder=1, **foresight)
    name_line(ax, 0, "Perfect foresight", **foresight)
    lines = {
        NAIVE: ("Naive", "#b5b5b5", -3680),
        FIXED: ("Fixed bar", "#7a7a7a", -1480),
        SEASONAL: ("Deterministic, seasonal", ORANGE, -1110),
        PROGRAM: ("Dynamic program", BLUE, -740),
        BOOSTED: ("Deterministic, boosting", AQUA, -370),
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
    draw_bar()
    draw_gap()
