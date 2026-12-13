import mlflow
import numpy as np
import pandas as pd
import pytest

from crypto_regime_copilot.models.classifiers import fit_binary, predict_up_probability
from crypto_regime_copilot.models.dataset import TARGET, build_dataset
from crypto_regime_copilot.models.predict import load_registered_models, predict_latest
from crypto_regime_copilot.models.rules import RULE_FEATURES, add_rule_signals, choose_rsi_rule
from crypto_regime_copilot.models.training import (
    CLASSIFIERS,
    MODEL_NAME,
    load_candidate_metrics,
    load_champion,
    set_up_tracking,
    train_and_register,
)


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", "2024-03-01", freq="D")
    return pd.concat([
        pd.DataFrame({
            "asset": asset,
            "date": dates,
            "close": 100 * np.exp(rng.normal(0, 0.02, len(dates)).cumsum()),
            "volume": rng.uniform(1, 2, len(dates)),
        })
        for asset in ["BTC-USD", "ETH-USD"]
    ], ignore_index=True)


@pytest.fixture(scope="module")
def versions(prices, tmp_path_factory):
    """Train twice in a temporary folder, so the project's own runs are never touched."""
    set_up_tracking(tmp_path_factory.mktemp("mlruns"))
    yield [train_and_register(prices), train_and_register(prices)]
    mlflow.set_tracking_uri(None)


def test_champion_is_the_last_training(versions):
    _, metadata = load_champion()

    # Each training registers the evaluated model first, then the champion
    assert versions == ["2", "4"]
    assert metadata["model_version"] == "4"


def test_champion_is_fitted_on_every_labeled_day(versions, prices):
    model, metadata = load_champion()
    data, tertiles = build_dataset(prices)
    data = add_rule_signals(data, choose_rsi_rule(data[data["split"] == "train"]))

    expected = predict_up_probability(fit_binary(data[data[TARGET].notna()]), data)

    assert np.allclose(predict_up_probability(model, data), expected)
    # The last 7 days have no outcome yet, so they are not in the fit, and the
    # label of the last example needs the close 7 days later
    assert metadata["last_example_date"] == "2024-02-23"
    assert metadata["labels_known_until"] == "2024-03-01"
    assert metadata["rsi_rule"] == list(choose_rsi_rule(data[data["split"] == "train"]))
    assert metadata["tertiles"]["BTC-USD"] == pytest.approx(list(tertiles["BTC-USD"]))


def test_every_candidate_is_logged_with_metrics_of_both_periods(versions):
    runs = mlflow.search_runs(experiment_names=[MODEL_NAME])
    candidates = runs[runs["params.candidate"].notna()]

    assert candidates.groupby("params.candidate").size().to_dict() == {name: 2 for name in ["always_buy", *RULE_FEATURES, *CLASSIFIERS]}
    for metric in ["validation_auc_mean", "test_auc_btc", "test_profit_eth", "test_cagr_btc", "test_sharpe_btc", "test_max_drawdown_eth"]:
        assert candidates[f"metrics.{metric}"].notna().all(), metric


def test_candidate_metrics_come_from_the_last_training(versions):
    metrics = load_candidate_metrics()

    assert set(metrics) == {"always_buy", *RULE_FEATURES, *CLASSIFIERS}
    assert metrics["always_buy"]["test_auc_btc"] == 0.5


def test_each_date_is_predicted_by_a_model_that_existed_then(versions, prices):
    models = load_registered_models()

    results = {
        day: predict_latest(prices, "BTC-USD", models, as_of=pd.Timestamp(day))
        for day in ["2023-06-01", "2024-02-01", "2024-02-26", "2024-03-01"]
    }

    assert [result["period"] for result in results.values()] == ["validation", "test", "live", "live"]
    assert [result["available"] for result in results.values()] == [False, True, True, True]
    # Three days after the champion's last example, its labels were not known yet
    assert [result.get("model_alias") for result in results.values()] == [None, "evaluated", "evaluated", "champion"]
    assert results["2023-06-01"]["needs_labels_until"] == "2023-12-31"
    assert models.evaluated_metadata["last_example_date"] == "2023-12-24"


def test_prediction_ignores_later_prices_and_matches_the_dataset(versions, prices):
    models = load_registered_models()
    day = pd.Timestamp("2024-02-01")
    changed = prices.copy()
    changed.loc[changed["date"] > day, "close"] *= 10

    result = predict_latest(prices, "ETH-USD", models, as_of=day)

    assert result == predict_latest(changed, "ETH-USD", models, as_of=day)
    data, _ = build_dataset(prices)
    data = add_rule_signals(data, tuple(models.champion_metadata["rsi_rule"]))
    row = data[(data["asset"] == "ETH-USD") & (data["date"] == day)]
    assert result["p_up"] == pytest.approx(predict_up_probability(models.evaluated, row).iloc[0])


def test_no_prediction_during_the_warm_up_or_without_data(versions, prices):
    models = load_registered_models()

    assert predict_latest(prices, "BTC-USD", models, as_of=pd.Timestamp("2021-03-01")) is None
    assert predict_latest(prices, "BTC-USD", models, as_of=pd.Timestamp("2020-01-01")) is None
