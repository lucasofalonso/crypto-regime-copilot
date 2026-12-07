---
indicator: max_drawdown
status: planned
indicator_version:
window: whole period
unit: fraction, from just above -1 to 0 (-0.80 = worst fall of 80% from a peak)
---
# max_drawdown

## What it measures

The worst fall from a peak to a later trough over a whole period: the largest loss suffered by someone who bought at the top and sold at the bottom. A value of -0.80 means that at some point the price fell 80% below its highest earlier close. It is one number for the entire period, not a daily value, and it is a summary of risk rather than a description of the current state of the market.

## How it is computed in this project

It is not computed yet and is not stored in the database. The planned formula is `max_drawdown = min(close / close.cummax() - 1)` over the period: `cummax` is the running maximum, the highest close since the start of the period, so a peak is never forgotten. It is mainly a backtest evaluation metric, reported together with CAGR and the Sharpe ratio to judge a strategy. A rolling version over a long window, such as 90 days, could become a daily feature in a future indicator version.

## How to read it in crypto

Crypto bear markets have produced maximum drawdowns far deeper than those of equity indices, often well beyond -50%, and recovering from them took a long time. When comparing strategies, a smaller maximum drawdown for a similar return means a less painful path. It differs from drawdown_30d: drawdown_30d compares each day with the highest close of the last 30 days and forgets older peaks, while max_drawdown keeps the highest peak since the start and reports only the single worst point.

## Pitfalls

- It depends on the period: a longer period can only keep or deepen it, so compare strategies over the same dates.
- It is path-dependent and describes one episode: it says nothing about how often deep falls happen or how long recovery took.
- Computed on daily closes, it misses deeper intraday lows.
- Until it is implemented, the assistant can explain max_drawdown but cannot report its value; the daily stress measure available today is drawdown_30d.
