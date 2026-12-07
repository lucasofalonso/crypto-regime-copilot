---
indicator: return_1d
status: implemented
indicator_version: v1
window: 1
unit: fraction (0.03 = +3%)
---
# return_1d

## What it measures

The relative change of the daily close from one closed UTC day to the next. A value of 0.03 means the close rose 3% against the previous day, and -0.03 means it fell 3%. It describes the direction and the size of the last day's move only, nothing about the days before it. It is also the building block of other indicators: volatility_30d is the standard deviation of return_1d, and returns over longer horizons compound daily returns.

## How it is computed in this project

`return_1d = close / close.shift(1) - 1`, implemented as `close.pct_change(periods=1)` in `compute_return` (`features/market.py`), indicator version v1. The close is the last price of a closed UTC day, as reported by Yahoo Finance; the candle of the collection day is still open, so it is dropped before computing. Periods count rows, and rows equal calendar days because validation guarantees one row per day with no gaps. The first row of each asset is NULL, since it has no previous close.

## How to read it in crypto

Crypto trades 24/7, so the daily close is a convention: the price at the end of the UTC day, not the end of a trading session. Daily moves of several percent are common for BTC and ETH, and daily returns have heavy tails: moves far larger than a normal distribution would predict happen regularly. A single daily return is mostly noise and says little about the regime on its own. It becomes informative in context: a large negative day during high volatility_30d and a deep drawdown_30d points to stress, while the same move in a calm market may be an isolated shock.

## Pitfalls

- It is backward-looking: the value of day t uses the closes of t-1 and t, both known at the end of day t. It is not the next-day return that a model tries to predict, which uses a future close.
- Returns compound, they do not add: +10% followed by -10% ends at -1%, not 0.
- Losses and gains are asymmetric: after a -50% day, a +100% day is needed to recover.
- The value depends on the daily cut-off; a source with another daily boundary gives different numbers.
