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


def get_period(day: pd.Timestamp, champion_trained_until: pd.Timestamp) -> str:
    """
    Name the period of a day, from the point of view of the evaluated model.

    Args:
        day: Day of the prediction.
        champion_trained_until: Last day with a known outcome.

    Returns:
        "train", "validation" or "test", or "live" for the latest days, whose
        next 7 days are not known yet.
    """
    if day <= TRAIN_END:
        return "train"
    if day <= VALIDATION_END:
        return "validation"
    if day <= champion_trained_until:
        return "test"

    return "live"


def predict_latest(
    prices: pd.DataFrame,
    asset: str,
    models: RegisteredModels,
    as_of: pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """
    Predict whether the week after the latest closed day is an "up" week.

    The features are computed only with prices up to as_of. The champion
    predicts the live days; it has already learned from the outcome of every
    earlier day, so those are predicted by the evaluated model, which never saw
    the test. In the train and the validation no model is free of hindsight,
    and in_sample says so.

    Args:
        prices: Daily prices of both assets, from load_prices.
        asset: Ticker, such as "BTC-USD".
        models: Models from load_registered_models.
        as_of: Latest day to consider. None means the last day in prices.

    Returns:
        asset, date, p_up, signal (1 to hold, 0 for cash), threshold,
        up_cutoff (weekly return above which a week is "up"), period,
        in_sample, model_alias and model_version. None if there is no row up
        to as_of or its features are still in the warm-up.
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
    period = get_period(day, pd.Timestamp(models.champion_metadata["trained_until"]))
    if period == "live":
        alias, model, metadata = CHAMPION, models.champion, models.champion_metadata
    else:
        alias, model, metadata = EVALUATED, models.evaluated, models.evaluated_metadata

    p_up = predict_up_probability(model, row)

    return {
        "asset": asset,
        "date": day.date(),
        "p_up": float(p_up.iloc[0]),
        "signal": int(to_signal(p_up, metadata["threshold"]).iloc[0]),
        "threshold": metadata["threshold"],
        "up_cutoff": metadata["tertiles"][asset][1],
        "period": period,
        "in_sample": period in ("train", "validation"),
        "model_alias": alias,
        "model_version": metadata["model_version"],
    }
