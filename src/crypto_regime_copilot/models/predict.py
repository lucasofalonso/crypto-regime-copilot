from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from crypto_regime_copilot.backtest.strategy import to_signal
from crypto_regime_copilot.features.model import BASE_FEATURES, WINDOW_FEATURES, add_model_features
from crypto_regime_copilot.models.classifiers import predict_up_probability
from crypto_regime_copilot.models.dataset import TRAIN_END, VALIDATION_END
from crypto_regime_copilot.models.rules import add_rule_signals
from crypto_regime_copilot.models.training import CHAMPION, EVALUATED, load_model


@dataclass
class RegisteredModels:
    """The two registered models with their metadata, loaded once and reused."""

    champion: Pipeline
    champion_metadata: dict[str, Any]
    evaluated: Pipeline
    evaluated_metadata: dict[str, Any]


def load_registered_models() -> RegisteredModels:
    """Load the champion and the evaluated model from the MLflow registry."""
    return RegisteredModels(*load_model(CHAMPION), *load_model(EVALUATED))


def get_period(day: pd.Timestamp, test_end: pd.Timestamp) -> str:
    """
    Name the period of a day. Only for information: it does not choose the model.

    Args:
        day: Day of the prediction.
        test_end: Last day with a known outcome when the champion was trained.

    Returns:
        "train", "validation" or "test", or "live" for the later days.
    """
    if day <= TRAIN_END:
        return "train"
    if day <= VALIDATION_END:
        return "validation"
    if day <= test_end:
        return "test"

    return "live"


def choose_model(models: RegisteredModels, day: pd.Timestamp) -> tuple[str, Pipeline, dict[str, Any]] | None:
    """
    Choose the most recent model that could exist on a day.

    A model can predict day D only if every label it learned from was known
    on D. Otherwise it was trained with prices after D, and its prediction
    would carry information from the future.

    Args:
        models: Models from load_registered_models.
        day: Day of the prediction.

    Returns:
        Alias, model and metadata of the champion if possible, else of the
        evaluated model. None if neither was available on that day.
    """
    candidates = [
        (CHAMPION, models.champion, models.champion_metadata),
        (EVALUATED, models.evaluated, models.evaluated_metadata),
    ]
    for alias, model, metadata in candidates:
        if pd.Timestamp(metadata["labels_known_until"]) <= day:
            return alias, model, metadata

    return None


def predict_latest(
    prices: pd.DataFrame,
    asset: str,
    models: RegisteredModels,
    as_of: pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """
    Predict whether the week after the latest closed day is an "up" week.

    The features are computed only with prices up to as_of, and the model is
    one whose training data was all known on that day (choose_model).

    Args:
        prices: Daily prices of both assets, from load_prices.
        asset: Ticker, such as "BTC-USD".
        models: Models from load_registered_models.
        as_of: Latest day to consider. None means the last day in prices.

    Returns:
        asset, date, period and available. If available: p_up, signal (1 to
        hold, 0 for cash), threshold, up_cutoff (weekly return above which a
        week is "up"), model_alias, model_version and labels_known_until. If not:
        needs_labels_until, the date from which the earliest model can be used.
        None if there is no row up to as_of or its features are still in the
        warm-up.
    """
    if as_of is not None:
        prices = prices[prices["date"] <= as_of]
    if not (prices["asset"] == asset).any():
        return None

    features = add_model_features(prices)
    # The rules need the rows of BTC on the same day, so both assets stay until the end
    today = features[features["date"] == features.loc[features["asset"] == asset, "date"].max()]
    today = add_rule_signals(today, tuple(models.champion_metadata["rsi_rule"]))
    row = today[today["asset"] == asset]
    if row[BASE_FEATURES + WINDOW_FEATURES].isna().any(axis=None):
        return None

    day = row["date"].iloc[0]
    result = {
        "asset": asset,
        "date": day.date(),
        "period": get_period(day, pd.Timestamp(models.champion_metadata["last_example_date"])),
    }
    chosen = choose_model(models, day)
    if chosen is None:
        return {**result, "available": False, "needs_labels_until": models.evaluated_metadata["labels_known_until"]}

    alias, model, metadata = chosen
    p_up = predict_up_probability(model, row)

    return {
        **result,
        "available": True,
        "p_up": float(p_up.iloc[0]),
        "signal": int(to_signal(p_up, metadata["threshold"]).iloc[0]),
        "threshold": metadata["threshold"],
        "up_cutoff": metadata["tertiles"][asset][1],
        "model_alias": alias,
        "model_version": metadata["model_version"],
        "labels_known_until": metadata["labels_known_until"],
    }
