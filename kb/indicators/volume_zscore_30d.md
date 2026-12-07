---
indicator: volume_zscore_30d
status: implemented
indicator_version: v1
window: 30
unit: standard deviations (+2 = two standard deviations above the 30-day mean)
---
# volume_zscore_30d

## What it measures

How unusual today's traded volume is compared with the last 30 days, in standard deviations above (+) or below (-) the 30-day mean. A value of +2 means today's volume is two standard deviations above the mean of the window. It measures activity and attention, not price direction.

## How it is computed in this project

`volume_zscore_30d = (volume - volume.rolling(30).mean()) / volume.rolling(30).std()`, implemented in `compute_rolling_zscore` (`features/market.py`), indicator version v1. Each row uses the mean and the sample standard deviation of its own 30-row window, and that window includes the current day. The first 29 rows of each asset are NULL. Yahoo Finance reports one daily volume per crypto pair, in US dollars for the -USD pairs used here.

## How to read it in crypto

Large positive values flag days of unusual activity: capitulation during a sell-off, a breakout, or a reaction to news. The sign of the day's return tells which: a volume spike on a deep negative return_1d is a classic sign of panic selling, a spike on a strong positive return points to buying pressure. The distribution is asymmetric: volume cannot fall below zero but can spike far above its mean, so values above +2 are common while values below -2 are rare. Persistently negative values describe a quiet, low-participation market.

## Pitfalls

- It is capped. Because today's volume is part of the window, a spike also inflates the mean and the standard deviation it is compared with, and with 30 values the z-score can never exceed 29 / sqrt(30), about 5.3. Extreme spikes are compressed near that ceiling.
- It is not Gaussian: do not read +2 as a 2.5% event.
- A constant volume over the window gives 0 / 0, which is NULL.
- Reported crypto volume is an aggregate from Yahoo's data provider, not the volume of one exchange. Coverage changes and inflated volume on some venues can shift its level, so compare it within an asset and over recent windows rather than across assets.
