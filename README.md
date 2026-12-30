# When should a battery with a limited number of cycles trade?

A battery can earn money by buying electricity when it is cheap and selling it when it is expensive. One full charge followed by one full discharge is called a **cycle**. Cycles age the battery, so their number is often limited. The battery in this project may use one cycle a day and 250 a year, so it must stay idle on about 115 days. Which ones?

**Main finding: trade only if today's earnings are higher than what the same cycle is expected to earn on a later day.** This minimum is called the **threshold** below. It has to be updated during the year: up when few cycles are left, down when many are left.

Tested on Swiss electricity prices for 2025, strategies that follow this rule earned about 98% of the theoretical maximum. Trading on every profitable day earned 90%, because the cycles ran out in September. How the threshold was calculated mattered much less: three methods, from a simple seasonal forecast to machine learning, ended within 0.6% of each other. One test year is not enough to say which of them is best.

## The battery and the market

The battery has a power of 1 MW and a capacity of 2 MWh, so it charges for two hours and discharges for two hours. 15% of the energy is lost on the way: for every 2 MWh bought, 1.7 MWh can be sold.

It trades on the day-ahead market, where the prices for all hours of a day are published the day before. It buys in two cheap hours and sells in two expensive hours later the same day. For example, buying 1 MWh at EUR 10 and 1 MWh at EUR 20, then selling 1 MWh at EUR 100 and 0.7 MWh at EUR 90, earns 100 + 63 − 30 = EUR 133.

So when the battery decides about a day, that day's earnings are already known. The earnings of later days are not, and that is what makes the decision difficult.

## The price model

Strategies 1 and 2 below estimate what later days will earn with a statistical model. It splits the earnings of a day into two parts:

- **Seasonal value:** what is typical for the date, given the time of year and whether it is a weekday, a Saturday or a Sunday.
- **Deviation:** how far the day is above or below its seasonal value. On average, 44% of today's deviation remains tomorrow and 19% the day after, while each day adds a new random shock. This is known as an Ornstein-Uhlenbeck process.

For day *t* with earnings *E(t)*, seasonal value *m(t)* and deviation *x(t)*:

```
asinh( E(t) / s ) = m(t) + x(t)             s = EUR 44
x(t+1)            = φ · x(t) + σ · ε(t)     φ = 0.44, σ = 0.47, ε = standard normal noise
```

The function asinh behaves like a logarithm for large values, so a few extreme days do not dominate the model. Unlike a logarithm, it also works for days with zero or negative earnings.

## The strategies

Four strategies are compared with each other and with two simple rules. All except perfect foresight decide one day at a time, using only prices already published. They never trade at a loss, and once there is a cycle for every remaining day, they trade on every profitable day.

**Planning horizon.** When a strategy decides about a day, actual prices are known up to and including that day. Strategies 1, 2 and 4 also estimate the earnings of every later day up to 31 December, when unused cycles expire. The battery starts and ends each day empty, so no energy is carried over to the next day.

| Strategy | When does it trade? |
|---|---|
| Naive (simple rule) | On every profitable day, until the cycles are used up. |
| Fixed threshold (simple rule) | When the day earns at least a certain amount, the same all year. The amount is the one that would have given 250 cycles a year in the past: EUR 41 for the 2025 test. |
| 1. Deterministic, seasonal | Forecasts all later days with the price model. With *n* cycles left, it trades if fewer than *n* later days are forecast to earn more than today. "Deterministic" means that it treats the forecast as certain. |
| 2. Stochastic dynamic program | Same price model, but it allows for later days turning out better or worse than forecast. It calculates the expected earnings from all later days with *n* cycles and with *n* − 1. The difference is the threshold. |
| 3. Perfect foresight | On the 250 best days, chosen afterwards. Impossible in practice, but it shows the theoretical maximum. |
| 4. Deterministic, boosting | Same rule as strategy 1, but the forecast comes from gradient boosting, a machine learning method that combines many small decision trees. |

![Threshold of strategy 2 over the year, for three different numbers of cycles left](figures/threshold.png)

*The threshold of strategy 2 in three situations. "On schedule" means that the 250 cycles are used evenly over the year, so that 125 are left at mid-year. With 20 more than that, there is a cycle for every remaining day from the end of October, so saving cycles has no value and the threshold is zero. The last two weeks of December are not shown, because with so few days left one cycle more or less changes the threshold a lot.*

## Results

**2025 is the real test.** All parameters were estimated from 2023-2024 prices and fixed before the 2025 prices were opened, and the test was run once. **2024 was a trial run** of the same procedure, with parameters estimated from 2023 only.

| Strategy | 2024 trial (EUR) | Share of maximum | 2025 test (EUR) | Share of maximum |
|---|---:|---:|---:|---:|
| Naive | 21,248 | 75.3% | 33,566 | 90.1% |
| Fixed threshold | 27,916 | 99.0% | 36,077 | 96.9% |
| 1. Deterministic, seasonal | 27,639 | 98.0% | 36,540 | 98.1% |
| 2. Stochastic dynamic program | 28,151 | 99.8% | 36,587 | 98.2% |
| 3. Perfect foresight (maximum) | 28,202 | 100% | 37,246 | 100% |
| 4. Deterministic, boosting | 27,972 | 99.2% | 36,743 | 98.7% |

![Cumulative earnings in 2025 of each strategy, minus those of perfect foresight](figures/gap_2025.png)

*Earnings so far in 2025, compared with perfect foresight. A line above zero does not mean that a strategy is better: it has used more cycles so far and has fewer left. The naive rule uses its last cycle on 11 September and the fixed threshold on 25 October. After that they earn nothing more.*

- **Saving cycles for better days pays off.** Strategies 1, 2 and 4 earned about EUR 3,000 more than the naive rule in 2025, and 6,400 to 6,900 more in 2024.
- **Accounting for uncertainty made little difference in 2025.** Strategy 2 earned only EUR 47 more than strategy 1. To see how much this gap varies by chance, both were also run on 1,000 years simulated with the price model. When earnings are as the model expects, strategy 2 earns EUR 477 more on average. When they are 25% higher, strategy 1 earns EUR 134 more on average, but the gap varies by several hundred euros between years. One real year cannot show which is better.
- **A more accurate forecast did not earn more.** The mean absolute error of the forecasts in 2025 was EUR 57.4 for strategy 4 and 56.6 for strategy 1. Still, strategy 4 earned EUR 203 more. Decisions depend only on how many later days are forecast to beat today, not on the exact amounts.
- **A fixed threshold is simple and works well, but it cannot adapt.** In 2025, 272 days reached the threshold of EUR 41, but there were only 250 cycles.

## Limitations

- **Few years.** There is one test year and one trial year. The trial is not fully independent, because the form of the seasonal pattern was chosen after looking at both 2023 and 2024.
- **The price model underestimates how much years differ.** In 2025 a cycle earned EUR 110 per day on average, while the model expected 81. None of the 1,000 simulated years was that high. The model assumes that every deviation fades within days, so it cannot represent a whole season that is better than normal.
- **Costs are not included.** Trading fees, grid charges and taxes are not deducted. Neither is battery wear: every cycle shortens the battery's life, but the model gives this no cost in euros. It only limits wear indirectly, through the maximum of 250 cycles a year.
- **Only the day-ahead market.** Batteries can also earn money by trading closer to delivery (intraday market) or by helping to keep the grid in balance (balancing market).
- **The battery does not affect prices.** This is reasonable for 1 MW. Many large batteries together would raise the low prices and lower the high ones, so each would earn less.

## Next step

Let the expected level of earnings adjust during the year. From April to June 2025, a cycle earned about twice what the model expected, but the model kept expecting a return to normal within days. If it could learn that the level had changed, the threshold would rise sooner and leave more cycles for the best days.

## Run it

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # check the code, e.g. that no strategy uses future prices
.venv/bin/python calibrate.py     # estimate parameters, trial run on 2024, simulated years
.venv/bin/python backtest.py      # the test on 2025
.venv/bin/python figures.py       # draw the two figures
```

The terms used in the code and the purpose of each module are explained in [battery/\_\_init\_\_.py](battery/__init__.py). All result tables are in [results/](results/).

## Data

Hourly Swiss day-ahead prices from [Ember](https://ember-energy.org/data/european-wholesale-electricity-price-data/), licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/` is unchanged. Prices for 8 October 2024 are missing, so no strategy trades on that day.
