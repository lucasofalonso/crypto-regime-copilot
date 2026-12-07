---
topic: annualization
---
# Annualizing volatility

## Why annualize

Volatility depends on the horizon it is measured over: the spread of daily returns is much smaller than the spread of yearly returns. To compare volatilities measured on different horizons, or to compare a daily figure such as volatility_30d with published annual figures, they are converted to the same horizon, conventionally one year. If daily returns are independent and identically distributed, their variance grows linearly with the number of days, so the standard deviation grows with the square root of the number of days: annual volatility = daily volatility × sqrt(number of periods per year).

## Crypto: square root of 365

Crypto markets trade every day of the year, including weekends and holidays, so a year has 365 daily returns. A daily volatility is annualized by multiplying it by sqrt(365), about 19.1. For example, a volatility_30d of 0.03 corresponds to about 0.03 × 19.1 = 0.57, or 57% a year. Using 252 instead of 365 for crypto would understate the annual volatility by about 17%.

## Equities: square root of 252 and the VIX

Equity markets trade about 252 days a year, so equity volatilities are annualized with sqrt(252), about 15.9. The VIX is the implied volatility of S&P 500 options over the next 30 days, expressed as an annual percentage: a VIX of 20 means about 20% a year. To compare crypto volatility with the VIX, annualize volatility_30d with sqrt(365) and express it in percent. The comparison is still loose: the VIX is implied from option prices and looks forward, while volatility_30d is realized from past prices.

## Pitfalls

- The square-root rule assumes independent returns. Crypto returns show volatility clustering and heavy tails, so the annualized figure is a convention for comparison, not a forecast of the next year.
- Returns are not annualized the same way: they compound, so an average daily return r becomes (1 + r)^365 - 1 a year, not 365 × r.
- Mixing conventions breaks comparisons: check whether a published volatility is daily or annual, and whether it used 252 or 365 days.
