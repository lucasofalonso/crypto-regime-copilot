import os
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

# Read by MLflow when it is imported: no anonymous usage data is sent
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline

from crypto_regime_copilot.backtest.contributions import evaluate_contributions
from crypto_regime_copilot.backtest.strategy import THRESHOLD, evaluate_signals, to_signal
from crypto_regime_copilot.features.model import BASE_FEATURES, FEATURE_VERSION
from crypto_regime_copilot.models.classifiers import (
    C,
    FINAL_FEATURES,
    FOREST_DEPTH,
    fit_binary,
    fit_forest,
    fit_multiclass,
    predict_up_probability,
)
from crypto_regime_copilot.models.dataset import HORIZON_DAYS, TARGET, build_dataset
from crypto_regime_copilot.models.evaluation import evaluate_scores
from crypto_regime_copilot.models.rules import RULE_FEATURES, add_rule_signals, choose_rsi_rule
from crypto_regime_copilot.paths import MLRUNS_DIR


# Name of the MLflow experiment and of the registered model
MODEL_NAME = "regime_up_7d"

# Alias of the version in use. Code that predicts asks for the alias, never for
# a version number, so a new training needs no change there.
CHAMPION = "champion"

# Alias of the model fitted only on the train and the validation, the one the
# test metrics describe. The champion has already learned from the test days, so
# a prediction for a past date must come from this one.
EVALUATED = "evaluated"

# Each classifier with its fit function and the parameters shown in MLflow
CLASSIFIERS = {
    "logreg_multiclass": (fit_multiclass, {"C": C, "features": "base"}),
    "logreg_binary_no_window": (
        lambda rows: fit_binary(rows, BASE_FEATURES + RULE_FEATURES),
        {"C": C, "features": "base + rules"},
    ),
    "logreg_binary": (fit_binary, {"C": C, "features": "base + rules + window"}),
    "random_forest": (fit_forest, {"max_depth": FOREST_DEPTH, "features": "base + rules + window"}),
}

# Each period is predicted by a model that only saw the periods before it
FIT_SPLITS = {"validation": ["train"], "test": ["train", "validation"]}


def set_up_tracking(directory: Path = MLRUNS_DIR) -> None:
    """
    Point MLflow to a local SQLite database and artifact folder.

    Args:
        directory: Folder for both, created if it does not exist.
    """
    directory.mkdir(parents=True, exist_ok=True)
    # Sqlite local db to store names and numbers (parameters, metrics, versions)
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")

    # Search an existing experiment, if None, creates for the first time and set the artifacts location
    if mlflow.get_experiment_by_name(MODEL_NAME) is None:
        mlflow.create_experiment(MODEL_NAME, artifact_location=(directory / "artifacts").as_uri())

    # Let the experiment open to receive runs
    mlflow.set_experiment(MODEL_NAME)


def score_candidates(data: pd.DataFrame, fit_rows: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Score every row with every candidate, and with a baseline that always buys.

    Args:
        data: Rows with the features and the rule signals.
        fit_rows: Labeled rows the classifiers learn from.

    Returns:
        Name and score of each candidate: P(up) for a classifier, 0 or 1 for
        a rule, always 1 for the baseline.
    """
    scores = {"always_buy": pd.Series(1, index=data.index)}
    scores.update({rule: data[rule] for rule in RULE_FEATURES})
    scores.update({name: predict_up_probability(fit(fit_rows), data) for name, (fit, _) in CLASSIFIERS.items()})

    return scores


def evaluate_candidates(data: pd.DataFrame, split: str) -> pd.DataFrame:
    """
    Measure every candidate on one period, as a model and as a strategy.

    Args:
        data: Dataset with the rule signals.
        split: "validation" or "test".

    Returns:
        One row per asset and model with the metrics of evaluate_scores, the
        profit of the weekly deposits and the CAGR, Sharpe ratio and max
        drawdown of a single amount.
    """
    scores = score_candidates(data, data[data["split"].isin(FIT_SPLITS[split])])
    signals = {name: to_signal(score) for name, score in scores.items()}
    rows = data[data["split"] == split]
    period = rows["date"].min(), rows["date"].max()

    deposits = evaluate_contributions(data, signals, *period)[["asset", "strategy", "profit"]]
    single_amount = evaluate_signals(data, signals, *period)[["asset", "strategy", "cagr", "sharpe", "max_drawdown"]]
    money = deposits.merge(single_amount, on=["asset", "strategy"]).rename(columns={"strategy": "model"})

    return evaluate_scores(rows, scores).merge(money, on=["asset", "model"])


def to_mlflow_metrics(results: pd.DataFrame, split: str) -> dict[str, float]:
    """
    Name the metrics of one candidate for MLflow.

    Args:
        results: Rows of one model from evaluate_candidates, one per asset.
        split: Period they were measured on.

    Returns:
        Metrics such as test_auc_btc, plus the mean AUC of the assets, which
        is what chose the model on the validation.
    """
    by_asset = results.set_index("asset").drop(columns="model")
    metrics = {
        f"{split}_{metric}_{asset.split('-')[0].lower()}": float(value)
        for asset, row in by_asset.iterrows()
        for metric, value in row.items()
    }

    return metrics | {f"{split}_auc_mean": float(by_asset["auc"].mean())}


def describe_training_window(rows: pd.DataFrame) -> dict[str, str]:
    """
    Say up to when the data of a training goes.

    The last example is not the last price the model learned from: its label
    is the return of the 7 days after it. Rows are consecutive calendar days
    (validation guarantees it), so that label needs the close 7 days later.

    Args:
        rows: Labeled rows of a training.

    Returns:
        last_example_date, the last row learned from, and labels_known_until,
        the last price used by any label. Only on or after this second date was
        everything the model learned already known.
    """
    last_example = rows["date"].max()

    return {
        "last_example_date": f"{last_example:%Y-%m-%d}",
        "labels_known_until": f"{last_example + pd.Timedelta(days=HORIZON_DAYS):%Y-%m-%d}",
    }


def register_model(rows: pd.DataFrame, metadata: dict[str, Any], alias: str) -> str:
    """
    Fit the binary logistic regression and register it under an alias.

    Args:
        rows: Labeled rows to learn from.
        metadata: What a prediction needs besides the model. The training
            window of rows (describe_training_window) is added to it.
        alias: CHAMPION or EVALUATED.

    Returns:
        Version of the registered model.
    """
    logged = mlflow.sklearn.log_model(
        fit_binary(rows),
        name=alias,
        registered_model_name=MODEL_NAME,
        pip_requirements=[f"{package}=={package_version(package)}" for package in ["scikit-learn", "pandas", "numpy"]],
        metadata={**metadata, **describe_training_window(rows)},
    )
    version = str(logged.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, alias, version)

    return version


def train_and_register(prices: pd.DataFrame) -> str:
    """
    Log every candidate and register the final model, fitted on all the data.

    One MLflow run is created per training, with one nested run per candidate.
    The final model is the binary logistic regression, chosen on the
    validation. It is fitted again on every day whose next 7 days are known,
    so the metrics of the nested runs describe the method, not this exact
    model. The model they do describe, fitted on the train and the validation,
    is registered too, with the alias evaluated: it is the one to use for past
    dates. The cut-offs of the target and the RSI rule stay as learned on the
    train.

    Args:
        prices: Daily prices from load_prices.

    Returns:
        Version of the registered model, which receives the champion alias.
    """
    data, tertiles = build_dataset(prices)
    rsi_rule = choose_rsi_rule(data[data["split"] == "train"])
    data = add_rule_signals(data, rsi_rule)
    labeled = data[data[TARGET].notna()]

    # Everything, besides the model, that a prediction needs or should report
    metadata = {
        "feature_version": FEATURE_VERSION,
        "rsi_rule": list(rsi_rule),
        "tertiles": {asset: [float(cut) for cut in cuts] for asset, cuts in tertiles.items()},
        "threshold": THRESHOLD,
    }
    results = {split: evaluate_candidates(data, split) for split in FIT_SPLITS}

    with mlflow.start_run(run_name=f"training_{prices['date'].max():%Y-%m-%d}"):
        for name in results["test"]["model"].unique():
            with mlflow.start_run(run_name=name, nested=True):
                _, params = CLASSIFIERS.get(name, (None, {}))
                mlflow.log_params({"candidate": name, **params})
                for split, result in results.items():
                    mlflow.log_metrics(to_mlflow_metrics(result[result["model"] == name], split))

        mlflow.log_params({"model": "logreg_binary", "C": C, "rows": len(labeled), **metadata})
        mlflow.set_tag(
            "mlflow.note.content",
            "The champion is fitted on all labeled days, test included. "
            "The metrics of the nested runs describe the evaluated model, fitted on train + validation.",
        )
        register_model(data[data["split"].isin(FIT_SPLITS["test"])], metadata, EVALUATED)

        return register_model(labeled, metadata, CHAMPION)


def load_model(alias: str) -> tuple[Pipeline, dict[str, Any]]:
    """
    Load a registered model and what was saved with it.

    Args:
        alias: CHAMPION or EVALUATED.

    Returns:
        The fitted pipeline, and its metadata: feature_version, rsi_rule,
        tertiles, threshold, last_example_date, labels_known_until and
        model_version.

    Raises:
        mlflow.exceptions.MlflowException: If no model was registered yet.
    """
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, alias).version
    uri = f"models:/{MODEL_NAME}/{version}"

    return mlflow.sklearn.load_model(uri), mlflow.models.get_model_info(uri).metadata | {"model_version": str(version)}


def load_champion() -> tuple[Pipeline, dict[str, Any]]:
    """Load the model in use, fitted on every labeled day."""
    return load_model(CHAMPION)


def load_candidate_metrics() -> dict[str, dict[str, float]]:
    """
    Read the metrics that the training of the champion logged for each candidate.

    They are in the nested runs: the champion's own run has none, because it
    learned from every labeled day and no data is left to measure it.

    Returns:
        Metrics of to_mlflow_metrics by candidate name.
    """
    client = mlflow.MlflowClient()
    run = client.get_run(client.get_model_version_by_alias(MODEL_NAME, CHAMPION).run_id)
    nested = client.search_runs([run.info.experiment_id], f"tags.mlflow.parentRunId = '{run.info.run_id}'")

    return {candidate.data.params["candidate"]: candidate.data.metrics for candidate in nested}
