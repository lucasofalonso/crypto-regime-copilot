---
indicator: volatility_30d
status: implemented
indicator_version: v1
window: 30
unit: fraction per day (daily standard deviation, not annualized)
---
# volatility_30d

## What it measures

How widely the daily returns of the last 30 days are spread: the size of the moves, not their direction. A value of 0.03 means the close typically moved about 3% up or down per day over the window. It is a realized (historical) volatility, computed from past prices, not an implied volatility derived from option prices like the VIX.

## How it is computed in this project

`volatility_30d = return_1d.rolling(30).std()`, implemented in `compute_rolling_volatility` (`features/market.py`), indicator version v1. It is the sample standard deviation (divided by n - 1) of the 30 daily returns in the window that ends on, and includes, the current day. The value is daily and is not annualized. The first 30 rows of each asset are NULL: return_1d already starts with one NULL, and the window only produces a value when its 30 returns are all present.

## How to read it in crypto

To compare with annual figures, multiply by the square root of 365, since crypto trades every day: 0.03 per day is about 0.57, or 57% a year (see the annualization note). Volatility clusters: calm and turbulent periods tend to persist, because the size of daily moves is autocorrelated even though their direction is nearly not. That persistence is what makes volatility a useful regime signal. High volatility together with negative returns and a deep drawdown_30d is the typical profile of a stressed market; a long stretch of unusually low volatility is often read as a quiet regime that can end abruptly.

## Pitfalls

- It is daily, not annual: comparing it directly with the VIX or with an annual volatility understates it by a factor of about 19.
- It lags: a sudden crash adds only a few large returns to a 30-value window, and the value then stays high for 30 days until those returns leave the window, when it drops abruptly.
- It ignores direction: a strong rally and a crash of the same size give the same volatility.
- Daily returns have heavy tails, so a standard deviation from 30 points is a noisy estimate.
