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

It has two uses, and neither is stored in the database. The backtest reports `max_drawdown = min(equity / equity.cummax() - 1)` for each strategy's equity curve over the evaluated period, next to CAGR and the Sharpe ratio (`backtest/metrics.py`). `cummax` is the running maximum, so a peak is never forgotten. The regime model also uses a rolling version as a daily feature, max_drawdown_90d: the worst fall from a running peak inside the last 90 closes (`features/model.py`, feature version v2).

## How to read it in crypto

Crypto bear markets have produced maximum drawdowns far deeper than those of equity indices, often well beyond -50%, and recovering from them took a long time. When comparing strategies, a smaller maximum drawdown for a similar return means a less painful path. It differs from drawdown_30d: drawdown_30d compares each day with the highest close of the last 30 days and forgets older peaks, while max_drawdown keeps the highest peak since the start and reports only the single worst point. Unlike growth_Xd, it follows the path: a fall that already recovered still counts.

## Pitfalls

- It depends on the period: a longer period can only keep or deepen it, so compare strategies over the same dates.
- It is path-dependent and describes one episode: it says nothing about how often deep falls happen or how long recovery took.
- Computed on daily closes, it misses deeper intraday lows.
- The assistant can explain max_drawdown but cannot report its value, because it is not stored; the daily stress measure in the database is drawdown_30d.
