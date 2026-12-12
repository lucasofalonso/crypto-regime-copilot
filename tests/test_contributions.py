import math

import numpy as np
import pandas as pd

from crypto_regime_copilot.backtest.contributions import simulate_contributions, summarize_contributions
from crypto_regime_copilot.backtest.strategy import backtest, to_signal

DATES = pd.date_range("2024-01-01", periods=4, freq="D")


def test_threshold_is_inclusive():
    assert to_signal(pd.Series([0.49, 0.50, 0.51])).tolist() == [0, 1, 1]


def test_always_buying_is_dollar_cost_averaging():
    close = pd.Series([100.0, 50.0, 100.0, 200.0], index=DATES)

    path = simulate_contributions(close, pd.Series(1, index=DATES), fee=0.0, every_days=2)

    # 100 buys 1 unit at 100 on day 0 and 1 unit at 100 on day 2
    assert path["deposited"].tolist() == [100, 100, 200, 200]
    assert path["value"].tolist() == [100, 50, 200, 400]
    summary = summarize_contributions(path)
    assert summary["profit"] == 1.0
    assert summary["worst_vs_deposited"] == -0.5


def test_signal_zero_sells_and_deposits_wait_in_cash():
    close = pd.Series([100.0, 110.0, 55.0, 55.0], index=DATES)
    signal = pd.Series([1, 0, 0, 1], index=DATES)

    path = simulate_contributions(close, signal, fee=0.0, every_days=2)

    # Sold at 110 before the fall; the day 2 deposit waits in cash until day 3
    assert np.allclose(path["value"], [100, 110, 210, 210])
    assert np.allclose(path["cash"], [0, 110, 210, 0])


def test_fee_is_paid_on_each_purchase_and_sale():
    close = pd.Series([100.0, 100.0], index=DATES[:2])

    path = simulate_contributions(close, pd.Series([1, 0], index=DATES[:2]), fee=0.01, every_days=7)

    assert math.isclose(path["value"].iloc[-1], 100 * 0.99 * 0.99)


def test_one_deposit_matches_the_single_capital_backtest():
    close = pd.Series([100.0, 110.0, 99.0, 120.0], index=DATES)
    signal = pd.Series([1, 1, 0, 1], index=DATES)

    path = simulate_contributions(close, signal, fee=0.0, deposit=1.0, every_days=100)
    equity = (1 + backtest(close, signal, fee=0.0)["daily_return"]).cumprod()

    # Same timing in both simulators: decide and trade at the close of the signal's day
    assert np.allclose(path["value"], equity)
