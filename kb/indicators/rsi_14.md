---
indicator: rsi_14
status: model_feature
indicator_version:
feature_version: v2
model_features: [rsi_14]
window: 14 days
unit: index from 0 to 100
---
# rsi_14

## What it measures

The RSI (relative strength index) is an index from 0 to 100 that measures the relative strength of the price: how much of the recent movement was gain and how much was loss. With only gains it approaches 100, with only losses it approaches 0, and with gains and losses of the same size it is 50. It compares sizes, not the number of days.

## How it is computed in this project

`RSI = 100 - 100 / (1 + RS)`, where RS is the average gain divided by the average loss of the daily price changes. The averages are Wilder's exponential means over 14 days, so recent days weigh more. It is computed by `compute_rsi` (`features/model.py`, feature version v2). It is a feature of the regime model and is not stored in the database, so the assistant has no value for it. The manual rule pred4 also uses it: it holds the asset while the RSI is above 60, a threshold chosen on the train.

## How to read it in crypto

There are two readings. In mean reversion, a high RSI suggests a possible excess of the uptrend and favors a correction, while a low RSI suggests a possible excess of the fall and favors a recovery. In momentum, a high RSI shows that gains predominate, and the bet is that they will persist; a low RSI shows that losses predominate. In this project the momentum reading did better on the train, and a higher RSI pushes the score of the model towards an up week.

## Pitfalls

- "It must fall soon" or "it must recover soon" is more categorical than the indicator allows. A strong trend can keep the RSI high or low for weeks.
- The same value supports opposite conclusions, depending on the reading. State which one is being used.
- A threshold chosen on one period may fail in the next: the rule did better than always buying on the train, but this advantage shrank afterwards.
- The common levels 70 and 30 are conventions, not laws of the market.
