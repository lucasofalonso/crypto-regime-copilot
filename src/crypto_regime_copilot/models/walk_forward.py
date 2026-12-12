from collections.abc import Callable

import pandas as pd

from crypto_regime_copilot.backtest.strategy import FEE, evaluate_signals
from crypto_regime_copilot.models.dataset import HORIZON_DAYS, TARGET, fit_tertiles, label_regime
from crypto_regime_copilot.models.rules import add_rule_signals, choose_rsi_rule


# Each year is validated by a model trained on every earlier year.
YEARS = [2021, 2022, 2023]

# A strategy receives the fold's train rows and all rows, and returns a 0/1 signal for every row.
Strategy = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]


def prepare_fold(data: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Set up one fold: train up to the end of year - 1, validate on year.

    Everything learned from the target is relearned on the fold's train, so
    no fold peeks at its own validation: the tertiles and the RSI rule. The
    last HORIZON_DAYS days of the train are purged, as in temporal_split.

    Args:
        data: Dataset from build_dataset.
        year: Calendar year to validate on.

    Returns:
        All rows relabeled with the fold's tertiles and rules, and the fold's
        train rows.
    """
    train_end = pd.Timestamp(f"{year - 1}-12-31")
    in_train = data["return_future_7d"].notna() & (data["date"] <= train_end - pd.Timedelta(days=HORIZON_DAYS))

    fold_data = data.copy()
    fold_data[TARGET] = label_regime(fold_data, fit_tertiles(fold_data[in_train]))
    fold_data = add_rule_signals(fold_data, choose_rsi_rule(fold_data[in_train]))

    return fold_data, fold_data[in_train]


def walk_forward(
    data: pd.DataFrame,
    strategies: dict[str, Strategy],
    fee: float = FEE,
    years: list[int] = YEARS,
    evaluate: Callable[..., pd.DataFrame] = evaluate_signals,
) -> pd.DataFrame:
    """
    Backtest each strategy on each validation year with expanding windows.

    Args:
        data: Dataset from build_dataset.
        strategies: Name and function of each strategy.
        fee: Cost of each position change.
        years: Validation years.
        evaluate: How the signals become money: evaluate_signals (a single
            capital) or evaluate_contributions (weekly deposits).

    Returns:
        One row per year, asset and strategy with the metrics of evaluate,
        its baseline included.
    """
    results = []
    for year in years:
        fold_data, fold_train = prepare_fold(data, year)
        signals = {name: strategy(fold_train, fold_data) for name, strategy in strategies.items()}
        metrics = evaluate(fold_data, signals, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"), fee)
        results.append(metrics.assign(year=year))

    return pd.concat(results, ignore_index=True)


def summarize_walk_forward(results: pd.DataFrame) -> pd.DataFrame:
    """
    Show the Sharpe of each year next to its mean, the selection criterion.

    Args:
        results: Frame from walk_forward.

    Returns:
        One row per strategy, columns (asset, year) and (asset, "mean"),
        sorted by the mean Sharpe of BTC.
    """
    per_year = results.pivot_table(index="strategy", columns=["asset", "year"], values="sharpe")
    mean = results.groupby(["strategy", "asset"])["sharpe"].mean().unstack()
    mean.columns = pd.MultiIndex.from_product([mean.columns, ["mean"]])
    summary = pd.concat([per_year, mean], axis=1).sort_index(axis=1)

    return summary.sort_values(summary.columns[summary.columns.get_level_values(1) == "mean"][0], ascending=False)
