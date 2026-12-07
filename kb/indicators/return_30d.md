---
indicator: return_30d
status: implemented
indicator_version: v1
window: 30
unit: fraction (-0.20 = -20%)
---
# return_30d

## What it measures

The relative change of the close over the last 30 closed UTC days: the monthly move. A value of -0.20 means that 100 invested 30 days ago is worth 80 today. It is the slowest of the return indicators and describes the medium-term trend that frames shorter moves: whether the market has been rising or falling over roughly a month.

## How it is computed in this project

`return_30d = close / close.shift(30) - 1`, implemented as `close.pct_change(periods=30)` in `compute_return` (`features/market.py`), indicator version v1. Only closed UTC days are used. The reference close is 30 rows earlier, which is 30 calendar days because validation guarantees one row per day. The first 30 rows of each asset are NULL.

## How to read it in crypto

A positive return_30d with a shallow drawdown_30d describes a steady uptrend; a negative return_30d with a deep drawdown_30d describes a sustained decline. The two can disagree: return_30d compares today with the close 30 days ago, while drawdown_30d compares today with the highest close of the last 30 days. If the price rallied and then gave back part of the gain, return_30d is positive while drawdown_30d is clearly negative. Monthly moves of tens of percent occur in crypto, so the scale differs from equity indices.

## Pitfalls

- Overlapping windows: consecutive values share 29 of their 30 daily returns, so the series is highly autocorrelated. A long run of positive values is one trend observed many times, not many independent signals.
- It depends on two closes only and ignores the path between them: a crash followed by a full recovery gives a return_30d close to 0.
- It reacts late: a new trend needs weeks before it dominates the 30-day window.
- It is backward-looking, not the future 30-day return used as a prediction target.
