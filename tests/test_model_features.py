import math

import numpy as np
import pandas as pd

from crypto_regime_copilot.features.model import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    WINDOW_FEATURES,
    add_model_features,
    compute_rolling_max_drawdown,
    compute_rsi,
    compute_window_features,
)

NAN = float("nan")


def make_prices(n_days: int = 260, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    frames = []
    for asset, start in [("BTC-USD", 100.0), ("ETH-USD", 10.0)]:
        close = start * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)))
        frames.append(pd.DataFrame({"asset": asset, "date": dates, "close": close, "volume": rng.uniform(1, 2, n_days)}))
    return pd.concat(frames, ignore_index=True)


def test_rolling_max_drawdown_sees_a_recovered_fall():
    close = pd.Series([100.0, 80.0, 100.0, 120.0])

    # The window [100, 80, 100] fell 20% and recovered (the plain drawdown would be 0);
    # the next window [80, 100, 120] only rises
    result = compute_rolling_max_drawdown(close, window=3)

    pd.testing.assert_series_equal(result, pd.Series([NAN, NAN, -0.20, 0.0]))


def test_rsi_is_100_when_prices_only_rise_and_0_when_they_only_fall():
    rising = pd.Series(np.arange(1.0, 21.0))
    falling = pd.Series(np.arange(20.0, 0.0, -1.0))

    assert compute_rsi(rising, window=14).iloc[-1] == 100
    assert compute_rsi(falling, window=14).iloc[-1] == 0
    # min_periods: no value before 14 changes
    assert compute_rsi(rising, window=14).iloc[:14].isna().all()


def test_window_trend_of_a_constant_growth_is_exact():
    # log(close) grows 0.01 per day: a perfect straight line
    close = pd.Series(np.exp(0.01 * np.arange(40)))

    result = compute_window_features(close, window=14).iloc[-1]

    assert math.isclose(result["win14_trend_slope"], 0.01)
    assert math.isclose(result["win14_trend_r2"], 1.0)
    assert result["win14_up_fraction"] == 1.0


def test_window_features_only_use_the_past():
    close = pd.Series(np.exp(np.random.default_rng(1).normal(0, 0.02, 60).cumsum()))
    changed = close.copy()
    changed.iloc[45:] *= 3  # change the future after day 44

    original = compute_window_features(close, window=14).iloc[:45]
    after_change = compute_window_features(changed, window=14).iloc[:45]

    pd.testing.assert_frame_equal(original, after_change)


def test_model_features_have_every_column_and_no_infinite_values():
    features = add_model_features(make_prices())

    assert set(BASE_FEATURES + WINDOW_FEATURES + CATEGORICAL_FEATURES) <= set(features.columns)
    assert not np.isinf(features[BASE_FEATURES + WINDOW_FEATURES]).any().any()


def test_model_features_keep_assets_apart():
    prices = make_prices()
    features = add_model_features(prices)
    btc_alone = add_model_features(prices[prices["asset"] == "BTC-USD"])

    # BTC's own features do not change when ETH is in the same frame
    own = [column for column in BASE_FEATURES + WINDOW_FEATURES if column not in ("other_growth_7d", "is_eth")]
    pd.testing.assert_frame_equal(
        features.loc[features["asset"] == "BTC-USD", own].reset_index(drop=True),
        btc_alone[own].reset_index(drop=True),
    )


def test_other_growth_is_the_other_asset_on_the_same_day():
    features = add_model_features(make_prices())
    btc = features[features["asset"] == "BTC-USD"].set_index("date")
    eth = features[features["asset"] == "ETH-USD"].set_index("date")

    pd.testing.assert_series_equal(btc["other_growth_7d"], eth["growth_7d"], check_names=False)
    assert (eth["is_eth"] == 1).all() and (btc["is_eth"] == 0).all()
