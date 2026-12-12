---
indicator: growth_Xd
status: model_feature
indicator_version:
feature_version: v2
model_features: [growth_1d, growth_7d, growth_30d, growth_90d, growth_180d]
window: X days (for example 7, 30, 90 or 365)
unit: ratio (1.05 = +5%, 1 = no change)
---
# growth_Xd

## What it measures

The ratio between today's close and the close X days earlier, following the convention of the Stock Markets Analytics Zoomcamp: `growth_7d = 1.05` means the close is 5% above the close of 7 days ago. It carries the same information as the return over the same horizon, shifted by one: growth_Xd = 1 + return_Xd.

## How it is computed in this project

The regime model computes growth_1d, growth_7d, growth_30d, growth_90d and growth_180d as `close / close.shift(X)`, on each asset's own series, in `add_asset_features` (`features/model.py`, feature version v2). They are model features only and are not stored in the database, so the assistant has no value for them. The word "future" in a column name, as in return_future_7d, marks a price that is ahead: it is a target, never a feature. The stored indicators of version v1 are the returns: return_1d, return_7d and return_30d.

## How to read it in crypto

Above 1 the asset gained value over the horizon, below 1 it lost value: 0.9 over 7 days means a loss of 10%. A growth of 1.11 means that 100 invested X days ago is worth 111 today, before fees. It is not a continuous measure: it takes only the two ends of the window and ignores the path between them, so a 20% fall that fully recovered gives 1.0. Path measures, such as max_drawdown, see what it misses. For the 1, 7 and 30-day horizons, read the return indicators, which are on the percentage scale.

## Pitfalls

- It is redundant with return_Xd at the same horizon: adding 1 changes nothing for tree models or for standardized linear models.
- The future variants use prices that are unknown on day t. Using them as features leaks the answer into the model.
- The last X rows of a future target have no value, because their future close does not exist yet.
- Shifts must be grouped by asset. An ungrouped shift on a table with both assets gives the last rows of one asset the prices of the other.
- The assistant can explain growth_Xd but cannot report its value for any date, because it is not stored.
