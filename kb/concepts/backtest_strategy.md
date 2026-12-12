---
topic: backtest_strategy
---
# The backtested strategy

## Rules of the strategy

The strategy is long/cash: at each daily close, all the money is either in the asset or in cash. It holds the asset when P(up) is at least 0.5 and sells everything when it is below. Following the signal is not buying every day: while the signal stays at "hold", the position just continues, and there is a trade only when the signal changes. Each purchase or sale pays a fee of 0.1%. Taxes and slippage are not included, so real results would be worse.

## Weekly deposits and single amount

The strategy is simulated in two ways. With weekly deposits, 100 dollars enter every 7 days and wait in cash until the signal says "hold"; the profit is the final value compared with everything that was deposited. With a single amount, all the money enters on the first day. CAGR, Sharpe ratio and max drawdown use the single amount, because a new deposit would look like a gain.

## Buy-and-hold and DCA

Both are ways of investing without a model. Buy-and-hold puts a single amount in the asset on the first day and waits for the whole period. DCA, dollar-cost averaging, buys with every weekly deposit and never sells. They are the baselines of the strategy. The comparison depends on the last day of the period: a sharp fall in the final days hurts those who never sell much more than a strategy that was in cash.

## How to read CAGR, Sharpe and max drawdown

- Who grows more per year? Look at the CAGR: 0.10 means the capital grows 10% a year, compounded.
- Who grows more per unit of risk? Look at the Sharpe ratio: the annual return divided by the annual oscillation, here with 365 days and no risk-free rate. Above 1 is considered good; below 0.5, the oscillation dominates the return. Compare it only within the same asset.
- What was the worst moment? Look at the max drawdown: -0.53 means that at some point the capital was 53% below its previous peak. Closer to 0 is a less painful path.

## Being right and making money are different things

A high precision does not guarantee a profit. What matters is how much is gained when the signal is right and how much is lost when it is wrong. The expensive mistake is to buy before a fall. This is why the model and the strategy are measured apart: a strategy can make money with a weak model, for example by being in cash during a downtrend.

## A historical scenario, not a forecast

A backtest says what would have happened to money that followed fixed rules on past prices. It is not a forecast and not a recommendation. A few years contain only a few distinct markets, and a strategy that protected the money in one downtrend may fail in the next one.
