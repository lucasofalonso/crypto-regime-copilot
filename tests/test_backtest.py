import math

import numpy as np
import pandas as pd
import pytest

from crypto_regime_copilot.backtest.metrics import cagr, max_drawdown, sharpe, summarize_backtest, to_equity
from crypto_regime_copilot.backtest.strategy import backtest, backtest_period, describe_action, evaluate_signals

DATES = pd.date_range("2024-01-01", periods=4, freq="D")


def test_position_starts_the_day_after_the_signal():
    close = pd.Series([100.0, 110.0, 121.0, 121.0], index=DATES)
    signal = pd.Series([1, 1, 0, 0], index=DATES)

    result = backtest(close, signal, fee=0.0)

    # Bought at the close of day 0: earns days 1 and 2, out on day 3
    assert result["position"].tolist() == [0, 1, 1, 0]
    assert np.allclose(result["daily_return"], [0.0, 0.10, 0.10, 0.0])


def test_fee_is_paid_on_every_entry_and_exit():
    close = pd.Series([100.0] * 4, index=DATES)
    signal = pd.Series([1, 0, 1, 1], index=DATES)

    result = backtest(close, signal, fee=0.001)

    assert result["trade"].tolist() == [0, 1, 1, 1]
    assert np.allclose(result["daily_return"], [0.0, -0.001, -0.001, -0.001])


def test_backtest_period_starts_in_cash():
    close = pd.Series([100.0, 110.0, 121.0, 133.1], index=DATES)
    signal = pd.Series(1, index=DATES)

    result = backtest_period(close, signal, DATES[2], DATES[3], fee=0.001)

    # The signal before the period is ignored: enters at the close of day 2, pays once
    assert result.index.tolist() == [DATES[2], DATES[3]]
    assert result["position"].tolist() == [0, 1]
    assert np.allclose(result["daily_return"], [0.0, 0.10 - 0.001])


def test_metrics_on_a_known_curve():
    daily_returns = pd.Series([0.10, -0.50, 1.0])
    equity = to_equity(daily_returns)

    assert np.allclose(equity, [1.0, 1.1, 0.55, 1.1])
    assert math.isclose(max_drawdown(equity), -0.50)
    assert math.isclose(cagr(pd.Series([1.0] + [1.0] * 364 + [2.0])), 1.0)


def test_sharpe_of_cash_is_zero():
    assert sharpe(pd.Series([0.0, 0.0, 0.0])) == 0.0


def test_summary_counts_trades_and_exposure():
    close = pd.Series([100.0, 110.0, 121.0, 121.0], index=DATES)
    result = backtest(close, pd.Series([1, 1, 0, 0], index=DATES), fee=0.0)

    summary = summarize_backtest(result)

    assert summary["trades"] == 2
    assert summary["exposure"] == 0.5
    assert math.isclose(summary["total_return"], 0.21)


def test_evaluate_signals_adds_buy_and_hold_per_asset():
    data = pd.DataFrame({
        "asset": ["BTC-USD"] * 4 + ["ETH-USD"] * 4,
        "date": [*DATES, *DATES],
        "close": [100.0, 110.0, 121.0, 121.0, 10.0, 5.0, 5.0, 5.0],
    })
    signals = {"cash": pd.Series(0, index=data.index)}

    result = evaluate_signals(data, signals, DATES[0], DATES[3], fee=0.0).set_index(["asset", "strategy"])

    assert math.isclose(result.loc[("BTC-USD", "buy_and_hold"), "total_return"], 0.21)
    assert math.isclose(result.loc[("ETH-USD", "buy_and_hold"), "total_return"], -0.5)
    assert result.loc[("ETH-USD", "cash"), "total_return"] == 0.0


@pytest.mark.parametrize(
    "previous_signal, signal, action",
    [(0, 1, "buy"), (1, 1, "hold"), (1, 0, "sell"), (0, 0, "stay in cash")],
)
def test_the_action_follows_the_change_of_signal(previous_signal, signal, action):
    assert describe_action(previous_signal, signal) == action
