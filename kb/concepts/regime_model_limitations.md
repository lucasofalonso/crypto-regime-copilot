---
topic: regime_model_limitations
---
# Limitations of the regime model

## How to read P(up)

P(up) is the score the model gives to "the next 7 days will be an up week". Use it to compare days: a higher value means conditions closer to those that came before up weeks in the past. It is not a calibrated probability. The training gives more weight to the rarer class, so 0.5 already means "above the average chance", and 0.60 must not be read as "a 60% chance of going up". In this project P(up) is only compared with the 0.5 threshold of the strategy.

## What the AUC says

Take one day that was followed by an up week and one that was not. The AUC is how often the model gives the higher score to the first. At 1 it is always right and at 0.5 it is a coin flip. Close to 0.5, the model knows little more than chance, and its signal on a single day is weak evidence. The AUC judges only how the days are ranked, not the threshold and not the money earned.

## Precision, recall and the base rate

Precision looks at the days on which the rule said "buy": how many were followed by an up week? Recall looks at the days that were followed by an up week: how many did the rule catch? Precision means nothing alone. It must be compared with the base rate, the share of up weeks in the same period, which is the precision of always buying. Plain accuracy is misleading when the classes have different sizes.

## Why a baseline is always needed

A baseline is the ruler: a machine learning model is only worth its complexity if it beats a trivial rule. The strategy is compared with buy-and-hold, which needs no model, and with the simplest rule that uses the same idea, pred1: hold the asset while its price is above its level of 30 days before. If that rule does better on an asset, the model adds nothing there, even when it made money.

## Luck is not ruled out

To check for luck, the signal of the model was moved to other dates and the strategy was simulated again. A small share of the moved signals did as well as the real one, so the timing looks better than chance, but luck is not ruled out. The test was also looked at more than once while the project was being built. It is a single period with a single path of prices: only new data can confirm the results.

## Predictions for past dates

A model learns from the outcome of each training day, which is the return of the 7 days after it. A prediction for a past day D may only come from a model whose outcomes were all known on D: otherwise it would carry prices from after D. The project keeps two models. The evaluated model learned until the end of 2023, so its outcomes are known from 2023-12-31 on; the final model learned from every day with a known outcome and is used only for the latest days. Before 2023-12-31 no model qualifies, and the project gives no prediction. The test results follow the same rule: they are given only from the day the outcome of the last test day was known.

## What the model does not see

The model sees one price and one volume per day. It does not know about news, interest rates, regulation, hacks or on-chain activity. It can say that today looks like days that came before an up week, but it cannot explain why the price moved, and it cannot anticipate an event that is not in the prices yet.
