import numpy as np
import pandas as pd

from crypto_regime_copilot.models.dataset import (
    TARGET,
    add_future_return,
    build_dataset,
    fit_tertiles,
    label_regime,
    temporal_split,
)


def test_future_return_does_not_cross_assets():
    data = pd.DataFrame({
        "asset": ["BTC-USD"] * 3 + ["ETH-USD"] * 3,
        "close": [100.0, 110.0, 121.0, 10.0, 20.0, 30.0],
    })

    result = add_future_return(data, horizon_days=1)

    # The last BTC row has no future: it must not take ETH's first price
    expected = pd.Series([0.10, 0.10, np.nan, 1.0, 0.5, np.nan])
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_temporal_split_purges_the_targets_that_cross_each_boundary():
    dates = pd.Series(pd.date_range("2022-12-20", "2024-01-05", freq="D"))
    has_target = pd.Series(True, index=dates.index)
    has_target.iloc[-2:] = False

    split = temporal_split(dates, has_target, horizon_days=7)
    by_date = pd.Series(split.to_numpy(), index=dates)

    assert by_date["2022-12-24"] == "train"  # target on 2022-12-31, still train
    assert (by_date["2022-12-25":"2022-12-31"] == "purge").all()
    assert by_date["2023-01-01"] == "validation"
    assert (by_date["2023-12-25":"2023-12-31"] == "purge").all()
    assert by_date["2024-01-01"] == "test"
    assert (by_date.iloc[-2:] == "inference").all()


def test_tertiles_come_from_train_and_split_it_in_thirds():
    train = pd.DataFrame({"asset": "BTC-USD", "return_future_7d": np.linspace(-0.1, 0.1, 300)})

    tertiles = fit_tertiles(train)
    regimes = label_regime(train, tertiles)

    assert regimes.value_counts().to_dict() == {"down": 100, "neutral": 100, "up": 100}


def test_label_regime_uses_each_asset_cut_offs():
    data = pd.DataFrame({"asset": ["BTC-USD", "ETH-USD"], "return_future_7d": [0.04, 0.04]})
    tertiles = {"BTC-USD": (-0.02, 0.03), "ETH-USD": (-0.04, 0.05)}

    # +4% is an "up" week for BTC but a "neutral" one for ETH, which moves more
    assert label_regime(data, tertiles).tolist() == ["up", "neutral"]


def test_build_dataset_freezes_train_tertiles_and_drops_the_warm_up():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", "2024-03-01", freq="D")
    prices = pd.concat([
        pd.DataFrame({
            "asset": asset,
            "date": dates,
            "close": 100 * np.exp(rng.normal(0, 0.02, len(dates)).cumsum()),
            "volume": rng.uniform(1, 2, len(dates)),
        })
        for asset in ["BTC-USD", "ETH-USD"]
    ], ignore_index=True)

    data, tertiles = build_dataset(prices)

    # The 200-day moving average needs 199 earlier days
    assert (data.groupby("asset")["date"].min() == dates[199]).all()
    # Tertiles learned on the train only
    train = data[data["split"] == "train"]
    assert tertiles == fit_tertiles(train)
    # Every row with a future return has a regime; inference rows do not
    assert data.loc[data["split"] != "inference", TARGET].notna().all()
    assert data.loc[data["split"] == "inference", TARGET].isna().all()
