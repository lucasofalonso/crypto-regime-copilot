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

It is not computed yet and is not stored in the database: it is planned for a future indicator version. The course formula is `growth_Xd = close / close.shift(X)`. Two related columns use future prices and are prediction targets, not indicators: `growth_future_Xd = close.shift(-X) / close`, the growth over the next X days, and `is_positive_growth_Xd_future`, which is 1 when growth_future_Xd is above 1 and 0 otherwise. The current version, v1, already provides return_1d, return_7d and return_30d.

## How to read it in crypto

Above 1 the price rose over the horizon, below 1 it fell. It only adds information to this project for horizons that v1 does not cover, such as 90 or 365 days, which describe the long-term trend, or to name the prediction target in the course convention. For the 1, 7 and 30-day horizons, read the existing return indicators instead.

## Pitfalls

- It is redundant with return_Xd at the same horizon: adding 1 changes nothing for tree models or for standardized linear models.
- The future variants use prices that are unknown on day t. Using them as features leaks the answer into the model.
- The last X rows of a future target have no value, because their future close does not exist yet.
- Until it is implemented, the assistant can explain growth_Xd but cannot report its value for any date.
