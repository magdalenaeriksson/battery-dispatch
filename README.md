# When should a battery with a limited number of cycles trade?

**Trade when today earns more than a cycle is worth later in the year, and adjust that bar as cycles are used up.** For a 1 MW / 2 MWh battery on the Swiss day-ahead market, limited to 250 cycles a year, this earned about 98% of the best possible result in 2025. Trading every profitable day until the cycles ran out earned 90%.

How the bar was calculated mattered much less. Three methods, from a simple seasonal forecast to machine learning, ended 2025 within 0.6% of each other, and one test year cannot rank them.

![Least a day must earn before the battery trades, over the year, for three numbers of cycles left](figures/bar.png)

*The bar over the year. With few cycles left it climbs; with cycles to spare it falls to zero. The last two weeks of December are left out, because a single cycle swings the line there.*

## Method

- **Battery.** One full cycle buys 2 MWh in two hours and later the same day sells 1.7 MWh (85% round-trip efficiency). At most one cycle a day and 250 a year, so it stays idle on about 115 days. The next day's prices are known before each decision; later days are not.
- **Price model.** What one cycle earns each day follows a season (a yearly wave plus weekend effects that change over the year) and a surprise that fades within days (an Ornstein-Uhlenbeck process).
- **Test.** Everything was calibrated on 2023-2024 and fixed before the 2025 prices were opened. The 2025 test was run once.

Four strategies and two simple reference lines decide day by day:

| Strategy | How it decides |
|---|---|
| Naive (reference) | Trades every profitable day until the cycles run out |
| Fixed bar (reference) | Trades above one level all year: the level that gave 250 cycles a year in the calibration years |
| 1. Deterministic, seasonal | Trades if today ranks among the best remaining days in a seasonal forecast, updated daily |
| 2. Dynamic program | Same model as 1, but weighs all possible futures instead of one forecast |
| 3. Perfect foresight | Picks the best 250 days with hindsight. The upper limit |
| 4. Deterministic, boosting | Same rule as 1, with a gradient boosting forecast |

## Results

**2024 was a trial run, calibrated on 2023 only. 2025 is the real test, calibrated on 2023-2024.** Shares are of perfect foresight.

| Strategy | 2024 trial (EUR) | Share | 2025 test (EUR) | Share |
|---|---:|---:|---:|---:|
| Naive | 21,248 | 75.3% | 33,566 | 90.1% |
| Fixed bar | 27,916 | 99.0% | 36,077 | 96.9% |
| 1. Deterministic, seasonal | 27,639 | 98.0% | 36,540 | 98.1% |
| 2. Dynamic program | 28,151 | 99.8% | 36,587 | 98.2% |
| 4. Deterministic, boosting | 27,972 | 99.2% | 36,743 | 98.7% |
| 3. Perfect foresight | 28,202 | 100% | 37,246 | 100% |

![Earnings during 2025 minus those of perfect foresight, for each strategy](figures/gap_2025.png)

*A line above zero has used more cycles so far, not better ones. The naive line runs out on 11 September and the fixed bar on 25 October.*

- **Strategies 1 and 2 are tied.** The EUR 47 gap in 2025 is far smaller than the gaps of several hundred euros, in either direction, seen across 1,000 simulated years and versions of them with earnings 25% higher or lower.
- **A better forecast did not mean more money.** In 2025 the boosting forecast had a slightly larger average error than the seasonal one (EUR 57.4 against 56.6), yet earned EUR 203 more.
- **One good number goes a long way, but it cannot adjust.** In 2025 more days cleared the fixed bar than expected, so its cycles ran out early.

## Limits

- **Little evidence.** One real test year and one trial year. The season's shape was chosen with both 2023 and 2024 in view, so the trial is not fully independent.
- **The model understates how much years differ.** A cycle earned EUR 110 a day on average in 2025, against EUR 81 expected. That is more than in any of 1,000 simulated years.
- **No fees or battery wear.** The yearly limit stands in for wear.
- **Day-ahead market only.** No intraday or balancing income.
- **No effect on prices.** The battery is assumed too small to move them.

## Next step

Let the expected level adjust during the year, so that a high spring like that of 2025 raises the bar.

## Run it

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # tests, including that no strategy sees the future
.venv/bin/python calibrate.py     # trial run, simulated years, frozen choices
.venv/bin/python backtest.py      # the 2025 test
.venv/bin/python figures.py
```

## Data

Hourly Swiss day-ahead prices from [Ember](https://ember-energy.org/data/european-wholesale-electricity-price-data/), licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/` is unchanged. One missing day, 8 October 2024, is not traded by any strategy.
