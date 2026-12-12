---
topic: conventions
---
# Data conventions

## Closed UTC days

Crypto trades 24 hours a day, every day, so a daily candle needs an agreed boundary. This project uses the UTC day, as Yahoo Finance does for its daily crypto candles: the close of a day is the last price before 00:00 UTC. The candle of the collection day is still open when the data is fetched, so it is dropped, and the data always ends on the last closed UTC day: data collected on 7 December ends on 6 December. Every row is one calendar day, and validation rejects gaps and duplicated dates, so a window of N rows always covers N days.

## Backward-looking indicators and warm-up NULLs

Every indicator uses only the current day and earlier days, so its value is known at the end of the day it describes. None of them looks ahead, which keeps them safe to use as model features. Each indicator needs a full window before it produces a value, so the first rows of each asset are NULL: 1 for return_1d, 7 for return_7d, 30 for return_30d and volatility_30d, and 29 for drawdown_30d and volume_zscore_30d. A NULL means "not enough history yet", not zero.

## Indicator versions

Indicators are stored under an indicator_version, such as v1, and each version is registered with its list of columns and a description. A registered version is immutable: any change to the columns or to how an indicator is computed must become a new version, so that rows already stored keep their meaning. Indicators documented with status planned are not computed yet, and those with status model_feature are computed only for the regime model. Neither belongs to an indicator version or has stored values.

## Where values come from

This knowledge base explains what indicators mean and how they are computed; it never stores observed values. Prices live in the prices table and indicator values in the indicators table of the PostgreSQL database, keyed by asset, date and indicator_version. Each price row records the snapshot_id of the collection it came from: the UTC time of the collection. Questions about the value of an indicator on a date must be answered from the database, not from these notes.
