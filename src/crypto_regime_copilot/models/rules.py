import pandas as pd

from crypto_regime_copilot.models.dataset import TARGET


# Each rule is a buy signal: 1 means "hold the asset tomorrow", 0 means "stay in cash".
RULE_FEATURES = [
    "pred1_manual_momentum_30d",
    "pred2_manual_momentum_and_btc",
    "pred3_manual_trend_sma200",
    "pred4_manual_rsi",
]

RSI_THRESHOLDS = [30, 40, 50, 60, 70]

# A rule that fires on a handful of days can have a lucky precision; the
# chosen RSI rule must fire on at least this share of the train days.
MIN_COVERAGE = 0.10


def choose_rsi_rule(train: pd.DataFrame, min_coverage: float = MIN_COVERAGE) -> tuple[str, int]:
    """
    Choose the RSI rule with the best train precision of "up".

    Both directions are buy rules: "rsi > threshold" bets on momentum (what
    is strong keeps going up), "rsi < threshold" bets on mean reversion
    (what fell too much bounces).

    Args:
        train: Train rows with the columns rsi_14 and regime_future_7d.
        min_coverage: Minimum share of the train days on which the rule fires.

    Returns:
        Direction (">" or "<") and threshold of the chosen rule.
    """
    is_up = train[TARGET] == "up"
    best_rule, best_precision = None, -1.0
    for threshold in RSI_THRESHOLDS:
        for direction in [">", "<"]:
            signal = train["rsi_14"] > threshold if direction == ">" else train["rsi_14"] < threshold
            if signal.mean() >= min_coverage and is_up[signal].mean() > best_precision:
                best_rule, best_precision = (direction, threshold), is_up[signal].mean()

    return best_rule


def add_rule_signals(data: pd.DataFrame, rsi_rule: tuple[str, int]) -> pd.DataFrame:
    """
    Add the four manual rules as 0/1 columns.

    pred1: the price is above its level 30 days ago (momentum).
    pred2: pred1 and BTC also above its level 30 days ago (market filter).
    pred3: the price is above its 200-day moving average (long trend).
    pred4: the RSI rule chosen on the train.

    Args:
        data: Rows of both assets with the columns asset, date, growth_30d,
            close_to_sma200 and rsi_14.
        rsi_rule: Direction and threshold from choose_rsi_rule.

    Returns:
        Copy of data with the columns of RULE_FEATURES.
    """
    result = data.copy()

    btc_growth_30d = result.loc[result["asset"] == "BTC-USD"].set_index("date")["growth_30d"]
    momentum = result["growth_30d"] > 1
    direction, threshold = rsi_rule
    rsi = result["rsi_14"]

    result["pred1_manual_momentum_30d"] = momentum.astype(int)
    result["pred2_manual_momentum_and_btc"] = (momentum & (result["date"].map(btc_growth_30d) > 1)).astype(int)
    result["pred3_manual_trend_sma200"] = (result["close_to_sma200"] > 0).astype(int)
    result["pred4_manual_rsi"] = ((rsi > threshold) if direction == ">" else (rsi < threshold)).astype(int)

    return result
