import pandas as pd

from crypto_regime_copilot.backtest.metrics import summarize_backtest


# Binance spot fee per side; 0.2% is the sensitivity case.
FEE = 0.001

# The balanced class weights of the binary model put "up" and "not up" on equal footing at 0.5.
THRESHOLD = 0.5


def to_signal(up_probability: pd.Series, threshold: float = THRESHOLD) -> pd.Series:
    """
    Turn the model's P(up) into the strategy's decision.

    Args:
        up_probability: P(up) of each row, from predict_up_probability.
        threshold: Minimum P(up) to hold the asset.

    Returns:
        1 to hold the asset, 0 to stay in cash, with the same index.
    """
    return (up_probability >= threshold).astype(int)


# What the strategy does at the next close, from (yesterday's signal, today's signal)
ACTIONS = {(0, 1): "buy", (1, 1): "hold", (1, 0): "sell", (0, 0): "stay in cash"}


def describe_action(previous_signal: int, signal: int) -> str:
    """
    Name the strategy's decision of a day.

    The position follows the signal of the day before (see backtest), so a
    change of signal is a trade and an equal signal keeps the position.

    Args:
        previous_signal: Signal of the day before, 1 to hold and 0 for cash.
        signal: Signal of the day.

    Returns:
        "buy", "hold", "sell" or "stay in cash".
    """
    return ACTIONS[(previous_signal, signal)]


def backtest(close: pd.Series, signal: pd.Series, fee: float = FEE) -> pd.DataFrame:
    """
    Simulate a long/cash strategy on one asset.

    The signal of day t is decided with the close of t, so the position is
    held during t + 1: position = signal.shift(1). Each change of position
    (enter or exit) pays the fee once. There are no overlapping trades: on
    any day the capital is either fully in the asset or fully in cash.

    Args:
        close: Closing prices of one asset indexed by date, ascending.
        signal: 1 to hold the asset, 0 for cash, with the index of close.
            NaN counts as cash.
        fee: Cost of each position change, as a fraction of the capital.

    Returns:
        Frame with the index of close and the columns daily_return (after
        fees), position (0 or 1) and trade (1 on days the position changed).
    """
    position = signal.shift(1).fillna(0)
    trade = position.diff().abs().fillna(position)
    # The first day has no previous close; the position is 0 there anyway
    daily_return = position * close.pct_change().fillna(0) - trade * fee

    return pd.DataFrame({"daily_return": daily_return, "position": position, "trade": trade})


def backtest_period(
    close: pd.Series,
    signal: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fee: float = FEE,
) -> pd.DataFrame:
    """
    Simulate the strategy only between start and end.

    Signals outside the period are ignored, so the strategy starts in cash
    on the first day and pays the fee if it enters.

    Args:
        close: Closing prices of one asset indexed by date, ascending.
        signal: 1 to hold the asset, 0 for cash, with the index of close.
        start: First day of the period.
        end: Last day of the period.
        fee: Cost of each position change.

    Returns:
        The frame of backtest, restricted to the period.
    """
    in_period = (close.index >= start) & (close.index <= end)

    return backtest(close, signal.where(in_period), fee)[in_period]


def evaluate_signals(
    data: pd.DataFrame,
    signals: dict[str, pd.Series],
    start: pd.Timestamp,
    end: pd.Timestamp,
    fee: float = FEE,
) -> pd.DataFrame:
    """
    Backtest several signals on each asset over one period, next to buy-and-hold.

    Args:
        data: Rows of both assets with the columns asset, date and close.
        signals: Name and 0/1 signal of each strategy, with the index of data.
        start: First day of the period.
        end: Last day of the period.
        fee: Cost of each position change.

    Returns:
        One row per asset and strategy with the metrics of
        summarize_backtest, buy-and-hold included.
    """
    signals = {"buy_and_hold": pd.Series(1, index=data.index), **signals}
    rows = []
    for asset, asset_data in data.groupby("asset"):
        asset_data = asset_data.sort_values("date")
        close = asset_data.set_index("date")["close"]
        for name, signal in signals.items():
            asset_signal = pd.Series(signal.loc[asset_data.index].to_numpy(), index=close.index)
            result = backtest_period(close, asset_signal, start, end, fee)
            rows.append({"asset": asset, "strategy": name, **summarize_backtest(result)})

    return pd.DataFrame(rows)
