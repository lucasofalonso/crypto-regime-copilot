import pandas as pd
from sklearn.metrics import f1_score, precision_score, roc_auc_score

from crypto_regime_copilot.backtest.strategy import THRESHOLD, to_signal
from crypto_regime_copilot.models.dataset import TARGET


def evaluate_scores(data: pd.DataFrame, scores: dict[str, pd.Series], threshold: float = THRESHOLD) -> pd.DataFrame:
    """
    Measure how well each score separates "up" weeks, with no money involved.

    Args:
        data: Labeled rows with the columns asset and regime_future_7d.
        scores: Name and score of each model, higher meaning more likely
            "up": P(up) for a classifier, 0 or 1 for a manual rule.
        threshold: A day is called "up" when its score is at least this value.

    Returns:
        One row per asset and model with:
        - auc: the probability that a random "up" day gets a higher score than
          a random other day. 0.5 is chance. It does not use the threshold.
        - precision_up: share of the days called "up" that were "up"
          (0 when no day is called "up").
        - f1_up: balance between precision_up and the share of "up" days found.
        - macro_f1: mean of the F1 of "up" and the F1 of the other days.
    """
    rows = []
    for asset, asset_data in data.groupby("asset"):
        is_up = (asset_data[TARGET] == "up").astype(int)
        for name, score in scores.items():
            score = score.loc[asset_data.index]
            called_up = to_signal(score, threshold)
            rows.append({
                "asset": asset,
                "model": name,
                "auc": roc_auc_score(is_up, score),
                "precision_up": precision_score(is_up, called_up, zero_division=0),
                "f1_up": f1_score(is_up, called_up, zero_division=0),
                "macro_f1": f1_score(is_up, called_up, average="macro", zero_division=0),
            })

    return pd.DataFrame(rows)
