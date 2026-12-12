---
topic: momentum_rules
---
# Momentum and the manual rules

## Momentum and mean reversion

They are two opposite readings of the same recent movement. Momentum bets that what predominates will persist: an asset with recent gains keeps gaining. Mean reversion bets on the correction of an excess: after a strong gain the price tends to fall back, and after a strong fall it tends to recover. Neither is certain, and both are hypotheses that must be tested on the data. In this project, the data of the train favored momentum.

## The four manual rules

Each rule says 1 (hold the asset) or 0 (stay in cash), and none of them learns from data in the way a model does:
- pred1: the price is above its level of 30 days before (momentum).
- pred2: pred1, and BTC is also above its level of 30 days before. BTC plays the role of the market, so for BTC itself pred2 is equal to pred1.
- pred3: the price is above its 200-day moving average (long trend).
- pred4: the RSI is above 60, a threshold chosen on the train.

They are baselines for the model and also some of its features.

## Bull and non-bull states

Two unsupervised methods described the days of the train without seeing the target. PCA showed that days differ mainly in trend, and then in volatility. KMeans on these two directions found two macro-states. In the bull state the market is in an uptrend: the price is usually above its level of a month before and above its 50-day average. The non-bull state is a downtrend or a sideways market. A state tends to last from one day to the next. The states support the idea of momentum, but they are not an input of the model.
