import pandas as pd

from crypto_regime_copilot.models.rules import add_rule_signals, choose_rsi_rule


def test_rules_follow_their_conditions():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    data = pd.DataFrame({
        "asset": ["BTC-USD", "BTC-USD", "ETH-USD", "ETH-USD"],
        "date": [*dates, *dates],
        "growth_30d": [1.1, 0.9, 1.2, 1.2],
        "close_to_sma200": [0.05, -0.01, 0.0, 0.3],
        "rsi_14": [65.0, 40.0, 55.0, 70.0],
    })

    result = add_rule_signals(data, (">", 60))

    assert result["pred1_manual_momentum_30d"].tolist() == [1, 0, 1, 1]
    # ETH on the 2nd rises but BTC does not: the market filter blocks it
    assert result["pred2_manual_momentum_and_btc"].tolist() == [1, 0, 1, 0]
    assert result["pred3_manual_trend_sma200"].tolist() == [1, 0, 0, 1]
    assert result["pred4_manual_rsi"].tolist() == [1, 0, 0, 1]


def test_rsi_rule_below_threshold_is_also_a_buy():
    data = pd.DataFrame({"asset": "BTC-USD", "date": pd.to_datetime(["2024-01-01"]), "growth_30d": [1.0],
                         "close_to_sma200": [0.0], "rsi_14": [25.0]})

    assert add_rule_signals(data, ("<", 30))["pred4_manual_rsi"].tolist() == [1]


def test_rsi_rule_ignores_rules_with_too_little_coverage():
    # rsi > 70 is "up" every time but fires on 5 of 110 days;
    # rsi > 60 (17 up in 20 days) is the best rule with enough coverage
    rsi = [75.0] * 5 + [65.0] * 15 + [55.0] * 10 + [45.0] * 30 + [25.0] * 50
    regime = (
        ["up"] * 5
        + ["up"] * 12 + ["down"] * 3
        + ["down"] * 10
        + ["up"] * 10 + ["down"] * 20
        + ["up"] * 10 + ["down"] * 40
    )
    train = pd.DataFrame({"rsi_14": rsi, "regime_future_7d": regime})

    assert choose_rsi_rule(train, min_coverage=0.10) == (">", 60)
