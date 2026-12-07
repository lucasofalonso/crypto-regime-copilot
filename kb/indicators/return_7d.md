---
indicator: return_7d
status: implemented
indicator_version: v1
window: 7
unit: fraction (0.10 = +10%)
---
# return_7d

## What it measures

The relative change of the close over the last 7 closed UTC days: the weekly move. A value of 0.10 means the close is 10% above the close of 7 days earlier. It smooths out part of the day-to-day noise of return_1d and is a simple measure of short-term momentum. Because crypto trades every day, the 7 days include weekends, unlike a 5-session week in equities.

## How it is computed in this project

`return_7d = close / close.shift(7) - 1`, implemented as `close.pct_change(periods=7)` in `compute_return` (`features/market.py`), indicator version v1. Only closed UTC days are used. It compares two closes only, today's and the one 7 rows earlier, which is 7 calendar days because validation guarantees one row per day. The first 7 rows of each asset are NULL. It equals the compounded product of the 7 daily returns minus one, not their sum.

## How to read it in crypto

A persistently positive return_7d points to a short-term uptrend, a persistently negative one to a short-term sell-off. Comparing horizons helps: a strong return_7d inside a flat return_30d suggests a recent acceleration, while a negative return_7d inside a positive return_30d suggests a pullback within a larger uptrend. Weekly moves of 10% or more are not unusual in crypto, so thresholds borrowed from equities are too tight. Read it together with volatility_30d: the same weekly return is more significant in a calm market than in a turbulent one.

## Pitfalls

- Overlapping windows: consecutive values share 6 of their 7 daily returns, so the series is strongly autocorrelated and looks smoother and more persistent than the underlying daily returns. Consecutive days are not independent observations, which matters for statistics and for train/test splits.
- It depends on two endpoints only: a spike on the starting day changes the value for a whole week.
- It is backward-looking. A future 7-day return used as a prediction target is a different quantity and must never be used as a feature.
