---
indicator: growth_Xd
status: planned
indicator_version:
window: X days (for example 7, 30, 90 or 365)
unit: ratio (1.05 = +5%, 1 = no change)
---
# growth_Xd

## What it measures

The ratio between today's close and the close X days earlier, following the convention of the Stock Markets Analytics Zoomcamp: `growth_7d = 1.05` means the close is 5% above the close of 7 days ago. It carries the same information as the return over the same horizon, shifted by one: growth_Xd = 1 + return_Xd.

## How it is computed in this project

The regime model computes growth_1d, growth_7d, growth_30d, growth_90d and growth_180d as `close / close.shift(X)`, on each asset's own series (`features/model.py`, feature version v2). They are model features only and are not stored in the database, so the assistant has no value for them. The model's target uses the future price: `return_future_7d = close.shift(-7) / close - 1`, cut into regime_future_7d (down, neutral, up) at each asset's train tertiles, which are then frozen. The word "future" in a column name marks it as a target, never a feature. The current indicator version, v1, provides return_1d, return_7d and return_30d.

## How to read it in crypto

Above 1 the price rose over the horizon, below 1 it fell. A growth of 1.11 means 100 bought X days ago is worth 111 today, before fees. It is point-to-point: it compares two days and ignores the path between them, so a 20% fall that fully recovered gives 1.0. Path measures, such as max_drawdown over a window, see what it misses. For the 1, 7 and 30-day horizons, read the existing return indicators.

## Pitfalls

- It is redundant with return_Xd at the same horizon: adding 1 changes nothing for tree models or for standardized linear models.
- The future variants use prices that are unknown on day t. Using them as features leaks the answer into the model.
- The last X rows of a future target have no value, because their future close does not exist yet.
- Shifts must be grouped by asset. An ungrouped shift on a table with both assets gives the last rows of one asset the prices of the other.
- Until it is implemented, the assistant can explain growth_Xd but cannot report its value for any date.
