import pandas as pd


# Version of the indicators computed by add_market_indicators. Any change to the
# columns or to how they are computed must become a new version, so that rows
# already stored in the database keep their meaning.
INDICATOR_VERSION = "v1"

INDICATOR_COLUMNS = [
    "return_1d",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "drawdown_30d",
    "volume_zscore_30d",
]

INDICATOR_DESCRIPTION = (
    "Backward-looking indicators over closed UTC days: 1, 7 and 30-day returns, "
    "30-day volatility of daily returns, drawdown from the 30-day high "
    "and 30-day volume z-score."
)



def compute_return(close: pd.Series, periods: int) -> pd.Series:
    """
    Compute the retrospective return of a price series.

    Args:
        close: Closing prices sorted by date in ascending order.
        periods: Number of rows to look back.

    Returns:
        Return of each row relative to the price `periods` rows before. The
        first `periods` rows are NaN.
    """
    return close.pct_change(periods=periods)


def compute_rolling_volatility(returns: pd.Series, window: int) -> pd.Series:
    """
    Compute the rolling volatility of a return series.

    Args:
        returns: Returns sorted by date in ascending order.
        window: Number of rows in the rolling window, including the current.

    Returns:
        Sample standard deviation of the returns in each window. Rows without
        a full window of returns are NaN.
    """
    return returns.rolling(window=window).std()


def compute_rolling_drawdown(close: pd.Series, window: int) -> pd.Series:
    """
    Compute the drawdown of a price series relative to its rolling maximum.

    Args:
        close: Closing prices sorted by date in ascending order.
        window: Number of rows in the rolling window, including the current.

    Returns:
        Relative distance of each price to the highest price in its window,
        always zero or negative. The first `window - 1` rows are NaN.
    """
    return close / close.rolling(window=window).max() - 1


def compute_rolling_zscore(volume: pd.Series, window: int) -> pd.Series:
    """
    Compute the rolling z-score of a volume series.

    Args:
        volume: Volumes sorted by date in ascending order.
        window: Number of rows in the rolling window, including the current.

    Returns:
        Distance of each volume to the mean of its window, in sample standard
        deviations. The first `window - 1` rows are NaN.
    """
    rolling = volume.rolling(window=window)

    return (volume - rolling.mean()) / rolling.std()


def add_market_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add return, volatility, drawdown and volume indicators to daily OHLCV data.

    The data is sorted by its index in ascending order before the indicators
    are computed, so the input does not need to be sorted. All indicators are
    backward-looking, so the first rows of each column are NaN until its
    window is filled.

    Args:
        data: Daily OHLCV data indexed by date. Must contain the columns
            close and volume.

    Returns:
        Copy of the input, sorted by date in ascending order, with the added
        columns return_1d, return_7d, return_30d, volatility_30d,
        drawdown_30d and volume_zscore_30d.
    """
    result = data.sort_index()

    result["return_1d"] = compute_return(result["close"], periods=1)
    result["return_7d"] = compute_return(result["close"], periods=7)
    result["return_30d"] = compute_return(result["close"], periods=30)
    result["volatility_30d"] = compute_rolling_volatility(result["return_1d"], window=30)
    result["drawdown_30d"] = compute_rolling_drawdown(result["close"], window=30)
    result["volume_zscore_30d"] = compute_rolling_zscore(result["volume"], window=30)

    return result
