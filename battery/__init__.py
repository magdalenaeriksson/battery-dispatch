"""When should a battery with a limited number of cycles trade?

Terms used throughout the code
------------------------------
cycle           One full charge (buy 2 MWh) followed by one full discharge (sell 1.7 MWh)
                on the same local calendar day. The battery is assumed to be empty at the start
                and end of every day, so no energy is stored overnight.
earnings        What one cycle earns on a given day, in EUR: sales minus purchases. Can be
                negative. Missing (NaN) if the day has no prices.
today           The day being decided on. Its prices were published the day before, so its
                earnings are known. The earnings of later days are not.
cycles left     Cycles that may still be used this year. Starts at 250.
threshold       The lowest earnings at which a strategy trades today. Ideally this is the
                opportunity cost of a cycle: what the cycle would be expected to earn if it
                were kept for a later day.
seasonal value  The expected value of a day's transformed earnings, asinh(earnings / scale), if
                only its date is known: the day of the year, and whether it is a weekday, a
                Saturday or a Sunday.
deviation       How far a day lies above or below its seasonal value.
path            One year of daily earnings, real or simulated. The strategies handle many
                paths at once: tables have one row per path and one column per day.
calibration     Estimating parameters from past prices (2023-2024 for the final model).
test            Running the strategies on a year not used for calibration (2025).

Modules, in the order they are used
-----------------------------------
data        load hourly prices, group them by day, flag suspicious stretches
cycle       hourly prices of a day -> earnings of one cycle
ou          price model: seasonal value plus a deviation that fades (Ornstein-Uhlenbeck)
strategies  the decision rules, and the loop that applies them day by day
ml          the gradient boosting forecast used by strategy 4
evaluate    calibrate, run all strategies on a year, and score them
"""
