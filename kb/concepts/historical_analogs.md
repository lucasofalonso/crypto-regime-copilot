---
topic: historical_analogs
---
# Historical analogs

## What a historical analog is

An analog is a past day whose recent market looked like the day being analyzed. The project describes each day by three stored indicators, return_30d, volatility_30d and drawdown_30d, puts them on the same scale and takes the 30 past days closest to the analyzed day. Only days whose next 7 days had already ended can be analogs, because the outcome of a later day was not known yet. What followed the analogs, down, neutral or up weeks, is a precedent, not a forecast: the analogs share recent indicator values, not causes.

## Comparing with the base rate

The share of up weeks after the analogs means little alone. It is compared with the base rate: the share of up weeks after every past day of the same asset. Neighbouring days of the same episode look alike, so the 30 analogs can come from a few episodes only, and a difference of a few points is easily noise.

## Leans up, leans down or mixed

The reading is decided by a fixed and symmetric rule. The precedent leans up when the up weeks are at least 10 points above the base rate and the down weeks are not above it; it leans down in the mirror case; otherwise it is mixed. Fewer up weeks than usual do not mean a fall: if the analogs had more neutral weeks, the reading is mixed. The 10-point threshold is a choice made to keep small differences from reading as a direction. It was not validated on data.
