---
indicator: drawdown_30d
status: implemented
indicator_version: v1
window: 30
unit: fraction, from just above -1 to 0 (-0.25 = 25% below the 30-day high)
---
# drawdown_30d

## What it measures

How far today's close is below the highest close of the last 30 days. A value of -0.25 means the close is 25% below the 30-day high. It is never positive, because the window includes the current day, and it is exactly 0 when today's close is the highest of the window. It cannot reach -1 because prices stay above zero. It has one value per day and measures how stressed the market is right now, relative to its recent peak.

## How it is computed in this project

`drawdown_30d = close / close.rolling(30).max() - 1`, implemented in `compute_rolling_drawdown` (`features/market.py`), indicator version v1. The window has 30 rows, the current one and the 29 before it, which are 30 calendar days because validation guarantees one row per day. The first 29 rows of each asset are NULL, until the first window is full. It uses daily closes of closed UTC days, not intraday highs and lows.

## How to read it in crypto

Values near 0 mean the price is at or close to its recent high, typical of an uptrend. Deep values mean the market has fallen sharply from a recent peak; in crypto, drops of 20% to 50% within a month do happen. It is most informative together with volatility_30d and return_30d: a deep drawdown with high volatility describes a sell-off in progress, while a deep drawdown that is shrinking towards 0 describes a recovery. Because the window forgets old peaks, it tracks recent stress rather than the total loss since an all-time high.

## Pitfalls

- It is not the maximum drawdown. The maximum drawdown is one number for a whole period: the worst fall from any peak, measured with the running maximum (`cummax`), which never forgets a peak. drawdown_30d uses a 30-day rolling maximum, so after 30 days a peak leaves the window and the measure resets against lower, more recent peaks.
- In a long bear market no 30-day window may contain both the peak and the bottom, so the worst drawdown_30d can be much milder than the maximum drawdown of the same period.
- Intraday falls deeper than the close are invisible to it.
- Losses are asymmetric: from -0.50, a +100% gain is needed to get back to the peak.
