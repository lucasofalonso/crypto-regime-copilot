import numpy as np
import pandas as pd
import pytest

from crypto_regime_copilot.backtest.contributions import evaluate_contributions
from crypto_regime_copilot.models.classifiers import fit_binary, fit_forest, fit_multiclass, predict_up_probability
from crypto_regime_copilot.models.dataset import build_dataset
from crypto_regime_copilot.models.evaluation import evaluate_scores
from crypto_regime_copilot.models.rules import RULE_FEATURES, add_rule_signals, choose_rsi_rule
from crypto_regime_copilot.models.structure import (
    N_COMPONENTS,
    N_STATES,
    STRUCTURE_FEATURES,
    assign_states,
    compare_state_counts,
    fit_pca,
    fit_states,
    transition_matrix,
)
from crypto_regime_copilot.models.walk_forward import prepare_fold, walk_forward


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2019-06-01", "2024-03-01", freq="D")
    prices = pd.concat([
        pd.DataFrame({
            "asset": asset,
            "date": dates,
            "close": 100 * np.exp(rng.normal(0, 0.02, len(dates)).cumsum()),
            "volume": rng.uniform(1, 2, len(dates)),
        })
        for asset in ["BTC-USD", "ETH-USD"]
    ], ignore_index=True)
    data, _ = build_dataset(prices)
    return add_rule_signals(data, choose_rsi_rule(data[data["split"] == "train"]))


def test_transition_matrix_rows_sum_to_one_and_skip_the_asset_boundary():
    data = pd.DataFrame({
        "asset": ["BTC-USD"] * 3 + ["ETH-USD"] * 3,
        "date": list(pd.date_range("2024-01-01", periods=3)) * 2,
    })
    states = pd.Series([0, 0, 1, 1, 1, 0])

    transitions = transition_matrix(data, states, n_states=2)

    # BTC: 0->0, 0->1; ETH: 1->1, 1->0. BTC's last day (1) never moves into ETH's first (1)
    assert np.allclose(transitions, [[0.5, 0.5], [0.5, 0.5]])


def test_states_and_pca_on_the_train(dataset):
    train = dataset[dataset["split"] == "train"]

    projection, kmeans = fit_states(train)
    states = assign_states(projection, kmeans, train)
    explained, loadings = fit_pca(train)

    assert set(states.unique()) == set(range(N_STATES))
    assert np.isclose(explained.sum(), 1.0)
    assert explained.is_monotonic_decreasing
    assert loadings.shape == (len(STRUCTURE_FEATURES), len(STRUCTURE_FEATURES))
    assert kmeans.cluster_centers_.shape == (N_STATES, N_COMPONENTS)


def test_state_counts_are_compared_on_the_train(dataset):
    comparison = compare_state_counts(dataset[dataset["split"] == "train"], counts=range(2, 4))

    assert comparison.index.tolist() == [2, 3]
    assert comparison.between(-1, 1).all()


def test_classifiers_give_the_probability_of_up(dataset):
    train = dataset[dataset["split"] == "train"]

    for model, up_class in [(fit_multiclass(train), "up"), (fit_binary(train), 1), (fit_forest(train), 1)]:
        probability = predict_up_probability(model, dataset)

        assert probability.index.equals(dataset.index)
        # Where the model's own prediction is "up", P(up) is the largest class probability
        predicted_up = model.predict(dataset[list(model.feature_names_in_)]) == up_class
        largest = model.predict_proba(dataset[list(model.feature_names_in_)]).max(axis=1)
        assert np.allclose(probability[predicted_up], largest[predicted_up])


def test_auc_is_one_for_a_perfect_score_and_half_for_a_constant():
    data = pd.DataFrame({"asset": "BTC-USD", "regime_future_7d": ["up", "down", "neutral", "up"]})
    scores = {"perfect": pd.Series([0.9, 0.1, 0.2, 0.8]), "constant": pd.Series([1, 1, 1, 1])}

    assert evaluate_scores(data, scores).set_index("model")["auc"].to_dict() == {"perfect": 1.0, "constant": 0.5}


def test_threshold_metrics_count_the_days_called_up():
    data = pd.DataFrame({"asset": "BTC-USD", "regime_future_7d": ["up", "down", "neutral", "up"]})
    scores = {"always": pd.Series([1, 1, 1, 1]), "half": pd.Series([0.9, 0.6, 0.2, 0.1]), "never": pd.Series([0.4, 0.1, 0.2, 0.3])}

    result = evaluate_scores(data, scores).set_index("model")

    assert result["precision_up"].to_dict() == {"always": 0.5, "half": 0.5, "never": 0.0}
    assert result["f1_up"].to_dict() == pytest.approx({"always": 2 / 3, "half": 0.5, "never": 0.0})
    assert result["macro_f1"].to_dict() == pytest.approx({"always": 1 / 3, "half": 0.5, "never": 1 / 3})


def test_fold_learns_only_from_earlier_years(dataset):
    fold_data, fold_train = prepare_fold(dataset, 2022)

    # The last train target (date + 7 days) ends by 2021-12-31
    assert fold_train["date"].max() == pd.Timestamp("2021-12-24")
    assert set(RULE_FEATURES) <= set(fold_data.columns)
    assert fold_data.index.equals(dataset.index)


def test_walk_forward_returns_one_row_per_year_asset_and_strategy(dataset):
    results = walk_forward(dataset, {"pred1": lambda train, data: data["pred1_manual_momentum_30d"]}, years=[2022, 2023])

    assert len(results) == 2 * 2 * 2  # years x assets x (pred1 + buy_and_hold)
    assert set(results["strategy"]) == {"pred1", "buy_and_hold"}


def test_walk_forward_can_evaluate_with_deposits(dataset):
    strategies = {"pred1": lambda train, data: data["pred1_manual_momentum_30d"]}

    results = walk_forward(dataset, strategies, years=[2023], evaluate=evaluate_contributions)

    assert set(results["strategy"]) == {"pred1", "dca"}
    assert (results["deposited"] == 53 * 100).all()  # 365 days, one deposit every 7
