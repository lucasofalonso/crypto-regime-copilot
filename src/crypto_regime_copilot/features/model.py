import numpy as np
import pandas as pd

from crypto_regime_copilot.features.market import (
    compute_return,
    compute_rolling_drawdown,
    compute_rolling_volatility,
    compute_rolling_zscore,
)


# Version of the model features. v1 is the six indicators of features.market
# stored in the database; v2 adds the trend, momentum and rolling-window
# features used by the regime model.
FEATURE_VERSION = "v2"

# Point-to-point, volatility, path, trend and volume features of each asset,
# plus the other asset's growth on the same day and the asset flag.
BASE_FEATURES = [
    "growth_1d",
    "growth_7d",
    "growth_30d",
    "growth_90d",
    "growth_180d",
    "volatility_7d",
    "volatility_30d",
    "volatility_90d",
    "volatility_ratio_7d_30d",
    "drawdown_30d",
    "max_drawdown_90d",
    "close_to_sma50",
    "close_to_sma200",
    "rsi_14",
    "volume_zscore_30d",
    "ln_volume_change_7d",
    "other_growth_7d",
    "is_eth",
]

WINDOWS = (14, 30)
WINDOW_STATISTICS = ["skew", "kurt", "autocorr1", "up_fraction", "trend_slope", "trend_r2"]

# Shape of the recent path that the point-to-point features do not see: the
# asymmetry and tails of the daily returns, whether a day tends to repeat the
# previous one, how often days close up, and how straight the trend is.
WINDOW_FEATURES = [f"win{window}_{statistic}" for window in WINDOWS for statistic in WINDOW_STATISTICS]

CATEGORICAL_FEATURES = ["weekday", "month"]

OTHER_ASSET = {"BTC-USD": "ETH-USD", "ETH-USD": "BTC-USD"}


def compute_rolling_max_drawdown(close: pd.Series, window: int) -> pd.Series:
    """
    Compute the worst fall from a peak inside a rolling window.

    Unlike compute_rolling_drawdown, which compares only the current price
    with the window's high, this follows the whole path: a fall that has
    already recovered still counts.

    Args:
        close: Closing prices sorted by date in ascending order.
        window: Number of rows in the rolling window, including the current.

    Returns:
        Largest relative fall from a running peak inside each window, always
        zero or negative. The first `window - 1` rows are NaN.
    """
    return close.rolling(window).apply(lambda prices: (prices / np.maximum.accumulate(prices) - 1).min(), raw=True)


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    Compute Wilder's relative strength index.

    The average gain and the average loss of the daily price changes are
    exponential means with alpha = 1 / window, kept separately.

    Args:
        close: Closing prices sorted by date in ascending order.
        window: Smoothing window in rows.

    Returns:
        RSI between 0 and 100: above 50 the recent gains outweigh the losses.
        Rows before a full window of changes are NaN.
    """
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    return 100 - 100 / (1 + gain / loss)


def compute_window_features(close: pd.Series, window: int) -> pd.DataFrame:
    """
    Compute rolling statistics of the daily returns and of the log price.

    Args:
        close: Closing prices of one asset sorted by date in ascending order.
        window: Number of rows in the rolling window, including the current.

    Returns:
        Frame with the index of close and the columns win{window}_skew,
        _kurt, _autocorr1 (correlation of each daily return with the
        previous one), _up_fraction (share of days that closed up),
        _trend_slope (slope per day of the least-squares line through
        log(close)) and _trend_r2 (how well that line fits).
    """
    daily_return = close.pct_change()
    log_close = np.log(close)
    day = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    prefix = f"win{window}"

    return pd.DataFrame({
        f"{prefix}_skew": daily_return.rolling(window).skew(),
        f"{prefix}_kurt": daily_return.rolling(window).kurt(),
        f"{prefix}_autocorr1": daily_return.rolling(window).corr(daily_return.shift(1)),
        f"{prefix}_up_fraction": (daily_return > 0).astype(float).rolling(window).mean(),
        f"{prefix}_trend_slope": log_close.rolling(window).cov(day) / day.rolling(window).var(),
        f"{prefix}_trend_r2": log_close.rolling(window).corr(day) ** 2,
    })


def add_asset_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add the backward-looking features of one asset to its daily prices.

    Every feature on day t uses only closes and volumes up to t, so the
    first rows of each column are NaN until its window is filled.

    Args:
        data: Daily prices of one asset indexed by date. Must contain the
            columns close and volume.

    Returns:
        Copy of the input, sorted by date, with the columns of BASE_FEATURES
        (except other_growth_7d and is_eth), WINDOW_FEATURES and
        CATEGORICAL_FEATURES.
    """
    result = data.sort_index()
    close, volume = result["close"], result["volume"]
    return_1d = compute_return(close, periods=1)

    # Growth is close / close X days before: the course convention, a ratio around 1
    for days in [1, 7, 30, 90, 180]:
        result[f"growth_{days}d"] = close / close.shift(days)

    for days in [7, 30, 90]:
        result[f"volatility_{days}d"] = compute_rolling_volatility(return_1d, window=days)
    result["volatility_ratio_7d_30d"] = result["volatility_7d"] / result["volatility_30d"]

    result["drawdown_30d"] = compute_rolling_drawdown(close, window=30)
    result["max_drawdown_90d"] = compute_rolling_max_drawdown(close, window=90)

    result["close_to_sma50"] = close / close.rolling(50).mean() - 1
    result["close_to_sma200"] = close / close.rolling(200).mean() - 1
    result["rsi_14"] = compute_rsi(close, window=14)

    result["volume_zscore_30d"] = compute_rolling_zscore(volume, window=30)
    result["ln_volume_change_7d"] = np.log(volume).diff(7)

    for window in WINDOWS:
        result = result.join(compute_window_features(close, window))

    result["weekday"] = result.index.dayofweek.astype(str)
    result["month"] = result.index.month.astype(str)

    return result


def add_model_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Add the model features to the daily prices of both assets.

    Each asset is computed on its own series, so no window crosses from one
    asset into the other. Then each row gets the other asset's growth_7d on
    the same date, which is already known at that day's close.

    Args:
        prices: Daily prices with the columns asset, date, close and volume.

    Returns:
        One row per asset and date, with the input columns and the columns
        of BASE_FEATURES, WINDOW_FEATURES and CATEGORICAL_FEATURES.
    """
    frames = []
    for asset, data in prices.groupby("asset"):
        features = add_asset_features(data.drop(columns="asset").set_index("date"))
        frames.append(features.assign(asset=asset).reset_index())
    features = pd.concat(frames, ignore_index=True)

    other = features[["date", "asset", "growth_7d"]].assign(asset=lambda frame: frame["asset"].map(OTHER_ASSET))
    features = features.merge(other.rename(columns={"growth_7d": "other_growth_7d"}), on=["date", "asset"], how="left")

    features["is_eth"] = (features["asset"] == "ETH-USD").astype(int)

    return features
