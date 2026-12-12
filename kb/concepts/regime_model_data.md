---
topic: regime_model_data
---
# Regime model data

## What the model predicts

The target, regime_future_7d, says whether the next 7 days of an asset are a down, neutral or up week. It cuts the future 7-day return at two values, the tertiles of the train period, computed separately for BTC and ETH because ETH moves more. By construction each regime holds one third of the train days of each asset. The cut-offs are then frozen: recomputing them later would use future information and would change what "up" means. The lower cut-off works as a floor and the upper one as a ceiling: below the floor the week is down, above the ceiling it is up, and in between it is neutral. A small gain is therefore a neutral week, not an up week.

## Train, validation and test periods

The data is split by fixed dates, never shuffled, because shuffling would let the model learn from days close to the ones it is tested on. The train goes until the end of 2022, the validation is 2023 and the test starts in 2024. The target looks 7 days ahead, so the last 7 days before each boundary are purged: their outcome happens inside the next period. The most recent 7 days have no known outcome yet, so the model can give a prediction for them but it cannot be checked.

## Why the first 199 days are dropped

The model uses the distance from the price to its 200-day moving average, which does not exist in the first 199 days of each asset. Those days are the warm-up and are dropped. Filling them with zero would be wrong, because zero means "the price is exactly at its average", not "unknown". Shorter windows fill earlier, so the longest one sets the warm-up of the whole dataset.

## Each period is a different market

Train, validation and test are different kinds of market. The train contains full bull and bear markets, the validation is mostly a recovery, and the test has an uptrend followed by a downtrend. Weekly returns were also less spread out after the train, so with the same cut-offs more weeks are neutral. A model learns the relations of its train period, and they may not hold in a later market: good results in one period are weak evidence about the next one, and a few years contain only a few distinct markets.

## Daily closes only

The model sees one closing price and one volume per UTC day. It does not see what happened inside the day, such as a fall that recovered before the close, or differences between hours. It also has no news, macroeconomic data or on-chain data, so it can describe a move but cannot explain its cause.
