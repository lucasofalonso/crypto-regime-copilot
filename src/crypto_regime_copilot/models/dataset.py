import numpy as np
import pandas as pd
from sqlalchemy import Engine

from crypto_regime_copilot.features.model import BASE_FEATURES, WINDOW_FEATURES, add_model_features


HORIZON_DAYS = 7
TARGET = "regime_future_7d"
REGIMES = ["down", "neutral", "up"]

# Fixed dates shared by both assets. Train ends before the 2023 recovery and
# the 2024 ETF rally, so validation and test are regimes the model never saw.
TRAIN_END = pd.Timestamp("2022-12-31")
VALIDATION_END = pd.Timestamp("2023-12-31")
SPLITS = ["train", "validation", "test"]


def load_prices(engine: Engine) -> pd.DataFrame:
    """
    Read the daily closes and volumes of every asset from the database.

    Args:
        engine: Engine for the project's database.

    Returns:
        Frame with the columns asset, date (datetime), close and volume,
        sorted by asset and date.
    """
    prices = pd.read_sql("SELECT asset, date, close, volume FROM prices ORDER BY asset, date", engine)
    prices["date"] = pd.to_datetime(prices["date"])

    return prices


def add_future_return(data: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> pd.Series:
    """
    Compute the return from each close to the close horizon_days later.

    The shift is grouped by asset, so the last rows of one asset never take
    the prices of the next. The last horizon_days rows of each asset have no
    future yet and are NaN.

    Args:
        data: Daily rows with the columns asset and close, sorted by date
            within each asset.
        horizon_days: Number of rows ahead.

    Returns:
        close.shift(-horizon_days) / close - 1, with the index of data.
    """
    return data.groupby("asset")["close"].shift(-horizon_days) / data["close"] - 1


def temporal_split(
    dates: pd.Series,
    has_target: pd.Series,
    train_end: pd.Timestamp = TRAIN_END,
    validation_end: pd.Timestamp = VALIDATION_END,
    horizon_days: int = HORIZON_DAYS,
) -> pd.Series:
    """
    Assign each row to train, validation, test, purge or inference.

    A row's target looks horizon_days ahead, so the last horizon_days rows
    before each boundary have targets that end inside the next split. They
    are marked "purge" and left out of both sides: otherwise the train would
    learn from prices that the validation is later scored on.

    Args:
        dates: Date of each row.
        has_target: Whether each row already has its future return.
        train_end: Last date of the train.
        validation_end: Last date of the validation.
        horizon_days: Days the target looks ahead.

    Returns:
        Split name of each row, with the index of dates. Rows without a
        target are "inference": the model can predict them, not score them.
    """
    target_dates = dates + pd.Timedelta(days=horizon_days)

    split = pd.Series("test", index=dates.index)
    split[dates <= validation_end] = "validation"
    split[dates <= train_end] = "train"
    split[(dates <= train_end) & (target_dates > train_end)] = "purge"
    split[(dates > train_end) & (dates <= validation_end) & (target_dates > validation_end)] = "purge"
    split[~has_target] = "inference"

    return split


def fit_tertiles(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """
    Learn each asset's regime cut-offs from its train rows.

    The tertiles make the three regimes equally frequent in the train of each
    asset; ETH moves more than BTC, so it gets wider cut-offs. They are
    computed once on the train and then frozen for every other split.

    Args:
        train: Train rows with the columns asset and return_future_7d.

    Returns:
        Lower and upper tertile of return_future_7d for each asset.
    """
    return {
        asset: tuple(rows["return_future_7d"].quantile([1 / 3, 2 / 3]))
        for asset, rows in train.groupby("asset")
    }


def label_regime(data: pd.DataFrame, tertiles: dict[str, tuple[float, float]], column: str = "return_future_7d") -> pd.Series:
    """
    Cut a return column into down, neutral and up with each asset's cut-offs.

    Args:
        data: Rows with the column asset and the return column.
        tertiles: Lower and upper cut-off of each asset, from fit_tertiles.
        column: Return column to cut.

    Returns:
        Regime of each row as a string, with the index of data. Rows with a
        NaN return are NaN.
    """
    regimes = [
        pd.cut(rows[column], bins=[-np.inf, *tertiles[asset], np.inf], labels=REGIMES)
        for asset, rows in data.groupby("asset")
    ]

    return pd.concat(regimes).astype(object).reindex(data.index)


def build_dataset(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """
    Build the labeled model dataset from daily prices.

    Steps: compute the features, compute the future return, drop each asset's
    warm-up (the first 199 rows, until the 200-day moving average exists),
    split by date with a purge, learn the tertiles on the train and label
    every row with a target.

    Args:
        prices: Daily prices with the columns asset, date, close and volume.

    Returns:
        The dataset, one row per asset and date with the features, the
        columns return_future_7d, split and regime_future_7d, and the
        tertiles used for the labels.
    """
    features = add_model_features(prices)
    features["return_future_7d"] = add_future_return(features)

    data = features.dropna(subset=BASE_FEATURES + WINDOW_FEATURES).reset_index(drop=True)
    data["split"] = temporal_split(data["date"], data["return_future_7d"].notna())

    tertiles = fit_tertiles(data[data["split"] == "train"])
    data[TARGET] = label_regime(data, tertiles)

    return data, tertiles
