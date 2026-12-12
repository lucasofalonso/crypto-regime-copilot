import numpy as np
import pandas as pd


# Crypto trades every day of the year.
DAYS_PER_YEAR = 365


def to_equity(daily_returns: pd.Series) -> pd.Series:
    """
    Compound daily returns into an equity curve.

    Args:
        daily_returns: Daily returns after fees.

    Returns:
        Capital starting at 1 on the day before the first return, one value
        per day after it (len(daily_returns) + 1 values, positional index).
    """
    return pd.concat([pd.Series([1.0]), (1 + daily_returns).cumprod()], ignore_index=True)


def cagr(equity: pd.Series) -> float:
    """
    Compute the compound annual growth rate of an equity curve.

    Args:
        equity: Capital per day, from to_equity.

    Returns:
        Constant yearly return that turns the first value into the last.
    """
    n_days = len(equity) - 1

    return (equity.iloc[-1] / equity.iloc[0]) ** (DAYS_PER_YEAR / n_days) - 1


def sharpe(daily_returns: pd.Series) -> float:
    """
    Compute the annualized Sharpe ratio, without a risk-free rate.

    Args:
        daily_returns: Daily returns after fees.

    Returns:
        Mean over standard deviation of the daily returns, times sqrt(365).
        A strategy in cash the whole period has no return and no risk: 0.
    """
    volatility = daily_returns.std()
    if volatility == 0:
        return 0.0

    return daily_returns.mean() / volatility * np.sqrt(DAYS_PER_YEAR)


def max_drawdown(equity: pd.Series) -> float:
    """
    Compute the worst fall of an equity curve from its running peak.

    Args:
        equity: Capital per day, from to_equity.

    Returns:
        Most negative value of equity / running maximum - 1.
    """
    return (equity / equity.cummax() - 1).min()


def summarize_backtest(result: pd.DataFrame) -> dict[str, float]:
    """
    Compute the metrics of one backtest.

    Args:
        result: Frame from backtest or backtest_period.

    Returns:
        total_return, cagr, sharpe, max_drawdown, trades (position changes)
        and exposure (share of days in the asset).
    """
    equity = to_equity(result["daily_return"])

    return {
        "total_return": equity.iloc[-1] - 1,
        "cagr": cagr(equity),
        "sharpe": sharpe(result["daily_return"]),
        "max_drawdown": max_drawdown(equity),
        "trades": int(result["trade"].sum()),
        "exposure": result["position"].mean(),
    }
