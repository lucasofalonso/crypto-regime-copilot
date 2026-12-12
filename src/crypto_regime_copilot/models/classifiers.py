import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from crypto_regime_copilot.features.model import BASE_FEATURES, CATEGORICAL_FEATURES, WINDOW_FEATURES
from crypto_regime_copilot.models.dataset import TARGET
from crypto_regime_copilot.models.rules import RULE_FEATURES


# Best mean AUC on the validation among 0.001, 0.01, 0.1 and 1. A larger C fits
# the train better and the validation worse.
C = 0.01

# Best mean AUC on the validation among 2, 3, 5 and 8: deeper trees memorize the train.
FOREST_DEPTH = 2

# Base features, the manual rules as 0/1 inputs and the rolling-window
# statistics: the combination that beat the rules in the walk-forward.
FINAL_FEATURES = BASE_FEATURES + RULE_FEATURES + WINDOW_FEATURES


def build_pipeline(numeric_features: list[str], classifier: ClassifierMixin) -> Pipeline:
    """
    Put a classifier after the preprocessing: standardized numeric features
    and one-hot weekday and month.

    Args:
        numeric_features: Columns to standardize.
        classifier: Unfitted scikit-learn classifier.

    Returns:
        Unfitted pipeline that expects numeric_features + CATEGORICAL_FEATURES.
    """
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def build_logistic_regression(C: float) -> LogisticRegression:
    """
    Build the logistic regression used by both targets.

    class_weight="balanced" weighs each class by the inverse of its
    frequency, so the rarer side is not ignored.

    Args:
        C: Inverse of the regularization strength.

    Returns:
        Unfitted classifier.
    """
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000)


def fit_multiclass(train: pd.DataFrame, numeric_features: list[str] = BASE_FEATURES, C: float = C) -> Pipeline:
    """
    Fit the classifier on the three regimes.

    Args:
        train: Rows with the feature columns and regime_future_7d.
        numeric_features: Numeric columns to use.
        C: Inverse of the regularization strength.

    Returns:
        Fitted pipeline that predicts "down", "neutral" or "up".
    """
    pipeline = build_pipeline(numeric_features, build_logistic_regression(C))

    return pipeline.fit(train[numeric_features + CATEGORICAL_FEATURES], train[TARGET])


def fit_binary(train: pd.DataFrame, numeric_features: list[str] = FINAL_FEATURES, C: float = C) -> Pipeline:
    """
    Fit the classifier on "up" against the other two regimes.

    A long/cash strategy only needs to know whether to buy, so "down" and
    "neutral" are the same decision.

    Args:
        train: Rows with the feature columns and regime_future_7d.
        numeric_features: Numeric columns to use.
        C: Inverse of the regularization strength.

    Returns:
        Fitted pipeline whose class 1 means "up".
    """
    is_up = (train[TARGET] == "up").astype(int)
    pipeline = build_pipeline(numeric_features, build_logistic_regression(C))

    return pipeline.fit(train[numeric_features + CATEGORICAL_FEATURES], is_up)


def fit_forest(train: pd.DataFrame, numeric_features: list[str] = FINAL_FEATURES, max_depth: int = FOREST_DEPTH) -> Pipeline:
    """
    Fit a random forest on "up" against the other two regimes.

    Args:
        train: Rows with the feature columns and regime_future_7d.
        numeric_features: Numeric columns to use.
        max_depth: Maximum depth of each tree.

    Returns:
        Fitted pipeline whose class 1 means "up".
    """
    is_up = (train[TARGET] == "up").astype(int)
    forest = RandomForestClassifier(
        n_estimators=300, max_depth=max_depth, min_samples_leaf=20, class_weight="balanced", random_state=42, n_jobs=-1,
    )

    return build_pipeline(numeric_features, forest).fit(train[numeric_features + CATEGORICAL_FEATURES], is_up)


def predict_up_probability(model: Pipeline, data: pd.DataFrame) -> pd.Series:
    """
    Predict the probability that the next 7 days are an "up" week.

    This is where the model ends. Turning the probability into a position is
    the strategy's job, in backtest.strategy.

    Args:
        model: Pipeline from fit_multiclass, fit_binary or fit_forest.
        data: Rows with the feature columns the model was fitted on.

    Returns:
        P(up) of each row, with the index of data. The balanced class weights
        inflate it above the real frequency of "up": use it to rank and to
        compare with a threshold, not as a calibrated chance.
    """
    classes = list(model.classes_)
    up_column = classes.index("up" if "up" in classes else 1)

    return pd.Series(model.predict_proba(data[list(model.feature_names_in_)])[:, up_column], index=data.index)
