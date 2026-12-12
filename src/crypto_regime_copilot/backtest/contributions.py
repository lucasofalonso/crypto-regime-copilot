import pandas as pd

from crypto_regime_copilot.backtest.strategy import FEE


DEPOSIT = 100.0
DEPOSIT_EVERY_DAYS = 7


def simulate_contributions(
    close: pd.Series,
    signal: pd.Series,
    fee: float = FEE,
    deposit: float = DEPOSIT,
    every_days: int = DEPOSIT_EVERY_DAYS,
) -> pd.DataFrame:
    """
    Simulate a long/cash portfolio that receives a fixed periodic deposit.

    On each day, at the close: a deposit may enter the cash; with signal 1
    all the cash buys the asset, with signal 0 all the asset is sold. Cash
    earns nothing. A signal that is always 1 is plain dollar-cost averaging.

    Args:
        close: Closing prices of one asset indexed by date, ascending.
        signal: 1 to hold the asset, 0 for cash, with the index of close.
        fee: Cost of each purchase or sale, as a fraction of its value.
        deposit: Amount of each deposit.
        every_days: Days between deposits; the first one is on the first day.

    Returns:
        Frame with the index of close and the columns deposited (total so
        far), cash and value (cash plus the asset at the day's close).
    """
    cash = units = deposited = 0.0
    rows = []
    for day, (price, hold) in enumerate(zip(close, signal.reindex(close.index))):
        if day % every_days == 0:
            cash += deposit
            deposited += deposit
        if hold == 1 and cash > 0:
            units += cash * (1 - fee) / price
            cash = 0.0
        elif hold != 1 and units > 0:
            cash += units * price * (1 - fee)
            units = 0.0
        rows.append((deposited, cash, cash + units * price))

    return pd.DataFrame(rows, index=close.index, columns=["deposited", "cash", "value"])


def summarize_contributions(path: pd.DataFrame) -> dict[str, float]:
    """
    Compute the result of one portfolio with deposits.

    CAGR and Sharpe are left out: deposits change the value without being a
    return, so those belong to the single-capital backtest.

    Args:
        path: Frame from simulate_contributions.

    Returns:
        deposited, final_value, profit (final_value / deposited - 1) and
        worst_vs_deposited (lowest value / deposited - 1 along the way,
        which is not a drawdown: it ignores gains that were given back).
    """
    ratio = path["value"] / path["deposited"] - 1

    return {
        "deposited": path["deposited"].iloc[-1],
        "final_value": path["value"].iloc[-1],
        "profit": ratio.iloc[-1],
        "worst_vs_deposited": ratio.min(),
    }


def evaluate_contributions(
    data: pd.DataFrame,
    signals: dict[str, pd.Series],
    start: pd.Timestamp,
    end: pd.Timestamp,
    fee: float = FEE,
) -> pd.DataFrame:
    """
    Simulate several signals with deposits on each asset, next to DCA.

    Args:
        data: Rows of both assets with the columns asset, date and close.
        signals: Name and 0/1 signal of each strategy, with the index of data.
        start: First day of the period.
        end: Last day of the period.
        fee: Cost of each purchase or sale.

    Returns:
        One row per asset and strategy with the metrics of
        summarize_contributions, "dca" (always buy, never sell) included.
    """
    signals = {"dca": pd.Series(1, index=data.index), **signals}
    period = data[data["date"].between(start, end)].sort_values("date")

    rows = []
    for asset, asset_data in period.groupby("asset"):
        close = asset_data.set_index("date")["close"]
        for name, signal in signals.items():
            asset_signal = pd.Series(signal.loc[asset_data.index].to_numpy(), index=close.index)
            path = simulate_contributions(close, asset_signal, fee)
            rows.append({"asset": asset, "strategy": name, **summarize_contributions(path)})

    return pd.DataFrame(rows)
