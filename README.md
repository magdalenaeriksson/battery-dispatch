# When should a battery with a limited number of cycles trade?

A battery can earn money by buying electricity when it is cheap and selling it when it is expensive. One full charge followed by one full discharge is called a **cycle**. Cycles age the battery, so their number is often limited. The battery in this project may use one cycle a day and 250 a year, so it must stay idle on about 115 days. Which ones?

**Main finding: trade only if today's earnings are higher than what the same cycle is expected to earn on a later day.** This minimum is called the **threshold** below. It has to be updated during the year: up when few cycles are left, down when many are left.

Tested on Swiss electricity prices for 2025, strategies that follow this rule earned about 98% of the theoretical maximum. Trading on every profitable day earned 90%, because the cycles ran out in September. How the threshold was calculated mattered much less: three methods, from a simple seasonal forecast to machine learning, ended within 0.6% of each other. One test year is not enough to say which of them is best.

## The battery and the market

The battery has a power of 1 MW and a capacity of 2 MWh, so it charges for two hours and discharges for two hours. 15% of the energy is lost on the way: for every 2 MWh bought, 1.7 MWh can be sold.

It trades on the day-ahead market, where the prices for all hours of a day are published the day before. It buys in two cheap hours and sells in two expensive hours later the same day. For example, buying 1 MWh at EUR 10 and 1 MWh at EUR 20, then selling 1 MWh at EUR 100 and 0.7 MWh at EUR 90, earns 100 + 63 − 30 = EUR 133.

**Assumption: the battery is empty at the start and end of each day.** Every cycle is completed within one calendar day, and no energy is stored overnight. What a day can earn therefore does not depend on what the battery did the day before.

When the battery decides about a day, that day's earnings are already known. The earnings of later days are not, and that is what makes the decision difficult.

## The price model

Strategies 1 and 2 below estimate what later days will earn with a statistical model. It splits the earnings of a day into two parts:

- **Seasonal value:** what the day is expected to earn if only its date is known, that is, the day of the year and whether it is a weekday, a Saturday or a Sunday.
- **Deviation:** how far the day's actual earnings are above or below that expected value. On average, 44% of today's deviation remains tomorrow and 19% the day after, while each day adds a new random shock. This is known as an Ornstein-Uhlenbeck process.

The formulas in this README use these symbols:

| Symbol | Meaning |
|---|---|
| $t$ | Today: the day being decided on. Tomorrow is $t+1$. |
| $u$ | Any later day. |
| $T$ | The last day of the year, 31 December. |
| $n$ | Number of cycles left before today's decision. |
| $E_t$ | Earnings: what one cycle earns on day $t$, in EUR. |
| $\hat{E}_u$ | Forecast, made today, of the earnings on the later day $u$. The hat marks a forecast. |
| $\theta_t$ | Theta, the threshold: the lowest earnings at which a strategy trades on day $t$. |
| $m_t$ | Seasonal value: the expected value of $\text{asinh}(E_t / s)$ if only the date of day $t$ is known. |
| $x_t$ | Deviation of day $t$ from its seasonal value. |
| $\varepsilon_t$ | Epsilon, the random shock on day $t$: a draw from the standard normal distribution (mean 0, standard deviation 1). |
| $\varphi$ | Phi, the share of a deviation that remains one day later. Estimated at 0.44. |
| $\sigma$ | Sigma, the size of a typical daily shock (its standard deviation). Estimated at 0.47. |
| $s$ | Scale of the earnings, in EUR. Estimated at EUR 44. |

The model consists of two equations. The first splits today's earnings into the two parts, and the second describes how the deviation changes from today to tomorrow:

```math
\begin{aligned}
\text{asinh}(E_t / s) &= m_t + x_t \\
x_{t+1} &= \varphi \, x_t + \sigma \, \varepsilon_{t+1}
\end{aligned}
```

The function asinh (inverse hyperbolic sine) behaves like a logarithm when earnings are much larger than $s$, so a few extreme days do not dominate the model. Unlike a logarithm, it also works for days with zero or negative earnings. Its inverse, sinh, converts back to euros: $E_t = s \cdot \sinh(m_t + x_t)$. The values $m_t$, $x_t$ and $\varepsilon_t$ are on the transformed (asinh) scale, not in euros.

### The seasonal value

The seasonal value $m_t$ is an expected value: the average of $\text{asinh}(E_t / s)$ that the model expects for a given date, before anything is known about recent earnings. It is estimated by linear regression on the transformed daily earnings of 2023-2024.

A separate average for each date would not work, because two years contain each date only twice. Instead, the regression uses all days together and assumes that the expected value changes gradually over the year. It may be different on Saturdays and Sundays:

```math
m_t = a_0 + a_1 \sin \omega_t + a_2 \cos \omega_t
+ \underbrace{b_0 + b_1 \sin \omega_t + b_2 \cos \omega_t}_{\text{added on Saturdays}}
+ \underbrace{c_0 + c_1 \sin \omega_t + c_2 \cos \omega_t}_{\text{added on Sundays}}
```

- $\omega_t = 2 \pi \cdot \text{day of year} / 365.25$ (omega) is the day of the year written as an angle. Its sine and cosine let the expected value rise and fall gradually over the year and return to where it started.
- $a_0, a_1, a_2$ are the regression coefficients for all days.
- $b_0, b_1, b_2$ and $c_0, c_1, c_2$ are the coefficients for what is added on Saturdays and on Sundays.

Converting $m_t$ to euros with $s \cdot \sinh(m_t)$ gives the median: according to the model, half of all such days earn more and half earn less. For example:

| Median earnings (EUR) | 15 January | 15 April | 15 July | 15 October |
|---|---:|---:|---:|---:|
| If it is a weekday | 54 | 46 | 61 | 71 |
| If it is a Saturday | 27 | 78 | 150 | 64 |
| If it is a Sunday | 43 | 115 | 243 | 103 |

## The strategies

Four strategies are compared with each other and with two simple rules. They all trade on day $t$ if a cycle is left and the earnings $E_t$ are positive and at least as high as the threshold $\theta_t$. They differ only in how they calculate the threshold.

| Strategy | Threshold |
|---|---|
| Naive (simple rule) | Zero. It trades on every profitable day until the cycles are used up. |
| Fixed threshold (simple rule) | The same all year: the value that would have given 250 cycles a year in the past. EUR 41 for the 2025 test. |
| 1. Deterministic, seasonal | The *n*-th highest forecast among all later days. "Deterministic" means that the forecast is treated as certain. |
| 2. Stochastic dynamic program | What one more cycle is expected to earn later, given that later days may turn out better or worse than forecast. |
| 3. Perfect foresight | The 250th-highest earnings of the year. This is known only afterwards, so it is impossible in practice, but it shows the theoretical maximum. |
| 4. Deterministic, boosting | As strategy 1, but the forecast comes from gradient boosting, a machine learning method that combines many small decision trees. |

**Planning horizon.** When a strategy decides about a day, actual prices are known up to and including that day. Strategies 1, 2 and 4 also estimate the earnings of every later day up to 31 December, when unused cycles expire. Once there is a cycle for every remaining day, saving cycles has no value and the threshold is zero.

### Strategy 1: one forecast

The price model with all future shocks set to zero gives one forecast for each later day $u$:

```math
\hat{E}_u = s \cdot \sinh \left( m_u + \varphi^{\,u-t} \, x_t \right), \qquad u = t+1, \dots, T
```

Here $m_u$ is the seasonal value of day $u$, which is $u-t$ days ahead. The factor $\varphi^{u-t}$ is the share of today's deviation $x_t$ that is expected to remain by then.

If these forecasts were exactly right, the best plan would be to use the $n$ cycles on the $n$ best remaining days. Today is one of them if it earns at least as much as the *n*-th best later day:

```math
\theta_t = n\text{-th highest of } \ \hat{E}_{t+1}, \dots, \hat{E}_T
```

### Strategy 2: all possible outcomes

Instead of using one forecast, this strategy takes into account that later days can turn out in many ways. Let $W_t(n, x)$ be the expected total earnings, in EUR, from all days after day $t$, if $n$ cycles are left for those days and today's deviation is $x$. After 31 December there is nothing left to earn, so $W_T = 0$. From there, the calculation goes backwards one day at a time:

```math
W_t(n, x) = \text{expected value of } \ \max \Big( \underbrace{W_{t+1}(n, x')}_{\text{wait}}, \ \underbrace{E_{t+1} + W_{t+1}(n-1, x')}_{\text{trade}} \Big)
```

Tomorrow's earnings are not known yet, because they depend on tomorrow's random shock $\varepsilon$. The shock gives tomorrow's deviation $x' = \varphi x + \sigma \varepsilon$, and with it tomorrow's earnings $E_{t+1}$. The expected value is calculated in three steps:

1. Take 21 possible shocks, from very bad to very good, each with its probability.
2. For each shock, calculate what tomorrow would earn and pick the better option (max): wait and keep all $n$ cycles, or trade and have $n-1$ left.
3. Average the 21 results, weighted by their probabilities.

The threshold is what the later days are expected to lose if one cycle is used today:

```math
\theta_t = W_t(n, x_t) - W_t(n-1, x_t)
```

**Example:** today is 29 December and one cycle is left. Today earns EUR 58, exactly its seasonal value, so $x = 0$. To keep it short, the example uses 3 possible shocks instead of 21. Amounts are in EUR:

| Tomorrow, 30 December | Probability | Trade tomorrow | Wait for 31 December | Better option |
|---|---:|---:|---:|---|
| Bad day ($\varepsilon$ = −1.73) | 1/6 | 11 | 39 | wait: 39 |
| Normal day ($\varepsilon$ = 0) | 4/6 | 57 | 64 | wait: 64 |
| Good day ($\varepsilon$ = 1.73) | 1/6 | 144 | 97 | trade: 144 |

The expected value is 1/6 × 39 + 4/6 × 64 + 1/6 × 144 = EUR 73. Without the last cycle, the later days would earn nothing, so the threshold is 73 − 0 = EUR 73. Today earns only EUR 58, so the battery waits.

![Threshold of strategy 2 over the year, for three different numbers of cycles left](figures/threshold.png)

*The threshold of strategy 2 in three situations. "On schedule" means that the 250 cycles are used evenly over the year, so that 125 are left at mid-year. With 20 more than that, there is a cycle for every remaining day from the end of October, so saving cycles has no value and the threshold is zero. The last two weeks of December are not shown, because with so few days left one cycle more or less changes the threshold a lot.*

### Strategy 4: a forecast from machine learning

The threshold is calculated as in strategy 1, but with a different forecast:

```math
\hat{E}_u = s \cdot \sinh \big( g(z) \big), \qquad g(z) = g_0 + 0.05 \sum_{j=1}^{200} \text{tree}_j(z)
```

- $z$ stands for all the inputs: the time of year and weekday of day $u$, the number of days ahead, today's earnings, and the average earnings of the last 7 and 28 days.
- $g(z)$ is the forecast before it is converted to euros. It replaces the sum of seasonal value and remaining deviation in strategy 1.
- $g_0$ is the starting value: the average of the training data.
- $\text{tree}_j(z)$ is the correction from decision tree number $j$, out of 200. Each tree has four possible outcomes and is trained on the errors that remain after the trees before it. Only 5% of each correction is used (the factor 0.05), so that no single tree has a large influence.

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
- **A more accurate forecast did not earn more.** The mean absolute error (MAE) is how far forecasts are from the actual earnings on average, whether too high or too low. In 2025 it was EUR 57.4 for strategy 4 and 56.6 for strategy 1. Still, strategy 4 earned EUR 203 more. Decisions depend only on how many later days are forecast to beat today, not on the exact amounts.
- **A fixed threshold is simple and works well, but it cannot adapt.** In 2025, 272 days reached the threshold of EUR 41, but there were only 250 cycles.

## Limitations

- **Few years.** There is one test year and one trial year. The trial is not fully independent, because the form of the seasonal pattern was chosen after looking at both 2023 and 2024.
- **The price model underestimates how much years differ.** In 2025 a cycle earned EUR 110 per day on average, while the model expected 81. None of the 1,000 simulated years was that high. The model assumes that every deviation fades within days, so it cannot represent a whole season that is better than normal.
- **Costs are not included.** Trading fees, grid charges and taxes are not deducted. Neither is battery wear: every cycle shortens the battery's life, but the model gives this no cost in euros. It only limits wear indirectly, through the maximum of 250 cycles a year.
- **Only the day-ahead market.** Batteries can also earn money by trading closer to delivery (intraday market) or by helping to keep the grid in balance (balancing market).
- **The battery does not affect prices.** This is reasonable for 1 MW. Many large batteries together would raise the low prices and lower the high ones, so each would earn less.

## Next step

Let the expected level of earnings adjust during the year. From April to June 2025, a cycle earned about twice what the model expected, but the model kept expecting a return to normal within days. If it could learn that the level had changed, the threshold would rise sooner and leave more cycles for the best days.

## Run it yourself

You do not need to run anything to see the results: all tables are already in [results/](results/) and the figures in [figures/](figures/). The steps below let you reproduce them on your own computer.

You need [Python 3.12](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads) and a terminal, which is a window where you type commands (the app "Terminal" on a Mac). The commands are written for Mac and Linux. Step 2 shows what is different on Windows.

**Step 1: download the project.** Open a terminal and type:

```
git clone https://github.com/magdalenaeriksson/battery-dispatch.git
cd battery-dispatch
```

The first command downloads the project into a new folder called `battery-dispatch`, inside the folder where the terminal is open. The second command (`cd` = change directory) moves into that folder. **All commands below must be run from there.** You do not need to fork the project. A fork is only useful if you want your own copy on GitHub.

**Step 2: install the Python packages.** This is only needed once:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first command creates a separate Python environment in the folder `.venv`, so that nothing else on your computer is affected. The second activates it, and the third installs the packages this project uses. On Windows, replace the first two commands with `py -3.12 -m venv .venv` and `.venv\Scripts\activate`.

If you close the terminal and come back later, move into the project folder with `cd` and activate the environment again. Then continue with step 3.

**Step 3: run the project.** Run the commands one at a time, in this order:

| Command | What it does |
|---|---|
| `python -m pytest` | Checks that the code works as intended, for example that no strategy uses future prices. It should end with "57 passed". |
| `python calibrate.py` | Estimates all parameters from 2023-2024, does the trial run on 2024, and runs the simulated years. |
| `python backtest.py` | Runs the test on 2025 with the estimated parameters. |
| `python figures.py` | Draws the two figures in this README. |

Each command takes from a few seconds to a few minutes. The last three save their results in `results/` or `figures/`, replacing the files that are already there. The numbers should be the same as in this README.

To read the code, start with [battery/\_\_init\_\_.py](battery/__init__.py). It explains the terms used and what each file does.

## Data

Hourly Swiss day-ahead prices from [Ember](https://ember-energy.org/data/european-wholesale-electricity-price-data/), licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/` is unchanged. Prices for 8 October 2024 are missing, so no strategy trades on that day.
