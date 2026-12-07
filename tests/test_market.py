import math

import pandas as pd

from crypto_regime_copilot.features.market import (
    INDICATOR_COLUMNS,
    add_market_indicators,
    compute_return,
    compute_rolling_drawdown,
    compute_rolling_volatility,
    compute_rolling_zscore,
)

NAN = float("nan")


def assert_values(result: pd.Series, expected: list[float]) -> None:
    pd.testing.assert_series_equal(result, pd.Series(expected), check_names=False)


def test_return_of_one_period():
    close = pd.Series([100.0, 110.0, 99.0])

    # 110 / 100 - 1 = 0.10 and 99 / 110 - 1 = -0.10
    assert_values(compute_return(close, periods=1), [NAN, 0.10, -0.10])


def test_return_of_two_periods():
    close = pd.Series([100.0, 110.0, 99.0, 121.0])

    # 99 / 100 - 1 = -0.01 and 121 / 110 - 1 = 0.10
    assert_values(compute_return(close, periods=2), [NAN, NAN, -0.01, 0.10])


def test_rolling_volatility():
    returns = pd.Series([0.01, 0.03, 0.05, 0.01])

    # Both windows have mean 0.03 and deviations 0, +0.02 and -0.02:
    # sqrt((0.02**2 + 0.02**2) / (3 - 1)) = 0.02
    assert_values(compute_rolling_volatility(returns, window=3), [NAN, NAN, 0.02, 0.02])


def test_rolling_drawdown():
    close = pd.Series([100.0, 120.0, 90.0, 108.0, 130.0])

    # 90 / 120 - 1 = -0.25, 108 / 120 - 1 = -0.10 and 130 is the new maximum
    assert_values(compute_rolling_drawdown(close, window=3), [NAN, NAN, -0.25, -0.10, 0.0])


def test_rolling_drawdown_forgets_peak_outside_window():
    close = pd.Series([200.0, 100.0, 100.0, 100.0])

    # The 200 peak is in the first window (100 / 200 - 1) but not in the second
    assert_values(compute_rolling_drawdown(close, window=3), [NAN, NAN, -0.5, 0.0])


def test_rolling_zscore():
    volume = pd.Series([10.0, 20.0, 30.0, 20.0])

    # [10, 20, 30]: mean 20, std 10, so (30 - 20) / 10 = 1
    # [20, 30, 20]: mean 70/3, std 10/sqrt(3), so (20 - 70/3) / (10/sqrt(3)) = -1/sqrt(3)
    assert_values(compute_rolling_zscore(volume, window=3), [NAN, NAN, 1.0, -1 / math.sqrt(3)])


def test_rolling_zscore_of_constant_volume_is_nan():
    volume = pd.Series([5.0, 5.0, 5.0, 5.0])

    # The standard deviation of the window is zero, so the z-score is 0 / 0
    assert_values(compute_rolling_zscore(volume, window=3), [NAN, NAN, NAN, NAN])


def make_ohlcv(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close": [100.0 + day + day % 3 for day in range(rows)],
            "volume": [1000.0 + 10 * (day % 7) for day in range(rows)],
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="D", tz="UTC"),
    )


def test_add_market_indicators_adds_the_six_columns():
    data = make_ohlcv(rows=40)

    result = add_market_indicators(data)

    assert list(result.columns) == [
        "close",
        "volume",
        "return_1d",
        "return_7d",
        "return_30d",
        "volatility_30d",
        "drawdown_30d",
        "volume_zscore_30d",
    ]
    assert list(data.columns) == ["close", "volume"]


def test_add_market_indicators_adds_exactly_the_documented_indicators():
    data = make_ohlcv(rows=40)

    result = add_market_indicators(data)

    # The columns stored for INDICATOR_VERSION must be the ones the function adds
    assert list(result.columns.drop(data.columns)) == INDICATOR_COLUMNS


def test_add_market_indicators_leading_nans_match_the_windows():
    result = add_market_indicators(make_ohlcv(rows=40))

    leading_nans = {
        column: int(result[column].isna().sum())
        for column in result.columns.drop(["close", "volume"])
    }

    # Volatility needs 30 daily returns, and the first return is on the second row
    assert leading_nans == {
        "return_1d": 1,
        "return_7d": 7,
        "return_30d": 30,
        "volatility_30d": 30,
        "drawdown_30d": 29,
        "volume_zscore_30d": 29,
    }


def test_add_market_indicators_sorts_unsorted_input():
    data = make_ohlcv(rows=40)

    result = add_market_indicators(data.iloc[::-1])

    pd.testing.assert_frame_equal(result, add_market_indicators(data))
