import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError

from crypto_regime_copilot.agent import tools
from crypto_regime_copilot.agent.analogs import PROFILE_COLUMNS, compute_analogs, summarize_outcomes
from crypto_regime_copilot.agent.analysis import DISCLAIMER, expected_hunch, parse_hunch, run_grounded_analysis
from crypto_regime_copilot.agent.context import cap_date
from crypto_regime_copilot.agent.evaluation import (
    check_citations,
    check_dates,
    check_percentages,
    check_tools,
    load_questions,
)
from crypto_regime_copilot.agent.loop import run_agent
from crypto_regime_copilot.agent import tools
from crypto_regime_copilot.agent.tools import TOOL_REGISTRY, TOOLS, execute_tool, summarize_evaluation
from crypto_regime_copilot.models.predict import RegisteredModels, choose_model

MODEL = "gpt-5.4-mini"
CONTEXT = SimpleNamespace(as_of_cap=date(2025, 3, 1), engine=None)

VALUES = {
    "asset": "BTC-USD",
    "date": date(2025, 3, 1),
    "indicator_version": "v1",
    "return_1d": 0.01,
    "return_7d": -0.1,
    "return_30d": None,
    "volatility_30d": 0.02,
    "drawdown_30d": -0.16,
    "volume_zscore_30d": -0.65,
}


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(type="function_call", name=name, arguments=json.dumps(arguments), call_id=call_id)


def message(text):
    return SimpleNamespace(type="message", text=text)


class FakeLLMClient:
    """Plays a script of outputs and records what it receives. The last output repeats."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []
        self.responses = self

    def create(self, **kwargs):
        self.calls.append({**kwargs, "input": list(kwargs["input"])})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if kwargs["tool_choice"] == "none" and item.type == "function_call":
            item = message("Answer with what I have.")
        return SimpleNamespace(
            output=[item],
            output_text=item.text if item.type == "message" else "",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )


@pytest.fixture
def stored_values(monkeypatch):
    """Replace the database: the latest row is always 2025-03-01, and the dates asked are recorded."""
    asked = []
    monkeypatch.setattr(tools, "get_latest_indicators", lambda engine, asset, as_of: asked.append(as_of) or VALUES)
    return asked


# Contracts


def test_every_tool_follows_the_strict_mode_of_the_api():
    for tool in TOOLS:
        parameters = tool["parameters"]
        assert tool["strict"] is True
        assert parameters["additionalProperties"] is False
        # Strict mode has no optional fields: they are required and may be null
        assert set(parameters["required"]) == set(parameters["properties"])


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"asset": "SOL", "as_of": None}, "asset"),
        ({"asset": "BTC-USD", "as_of": "01/03/2025"}, "as_of"),
        ({"asset": "BTC-USD", "as_of": "2025-02-30"}, "as_of"),
        ({"asset": "BTC-USD"}, "as_of"),
        ({"asset": "BTC-USD", "as_of": None, "extra": 1}, "extra"),
    ],
)
def test_invalid_arguments_name_the_field(arguments, field):
    result = execute_tool("get_indicators", json.dumps(arguments), CONTEXT)

    assert result["status"] == "invalid_arguments"
    assert result["errors"][0]["field"] == [field]
    assert result["errors"][0]["message"]


def test_database_error_does_not_leak_its_detail(monkeypatch):
    def fail(*args):
        raise OperationalError("SELECT", {}, Exception("password=secret"))

    monkeypatch.setattr(tools, "get_latest_indicators", fail)

    result = execute_tool("get_indicators", '{"asset": "BTC-USD", "as_of": null}', CONTEXT)

    assert result["status"] == "external_error"
    assert "secret" not in json.dumps(result)


def test_the_verdict_is_written_by_the_code():
    assert "did better than buy-and-hold (Sharpe 0.36 against 0.08)" in tools.compare_strategies("ETH-USD", "buy-and-hold", 0.36, 0.08)
    assert "did NOT do better than pred1" in tools.compare_strategies("ETH-USD", "pred1", 0.36, 0.84)


def test_cap_date_never_passes_the_session_date():
    assert cap_date("2026-12-01", date(2025, 3, 1)) == date(2025, 3, 1)
    assert cap_date("2024-12-01", date(2025, 3, 1)) == date(2024, 12, 1)
    assert cap_date(None, date(2025, 3, 1)) == date(2025, 3, 1)


def test_get_indicators_caps_the_date_and_formats_the_values(stored_values):
    result = execute_tool("get_indicators", '{"asset": "BTC-USD", "as_of": "2026-12-01"}', CONTEXT)

    assert stored_values == [date(2025, 3, 1)]
    assert result["as_of_requested"] == "2026-12-01"
    assert result["as_of_used"] == "2025-03-01"
    assert result["values"]["drawdown_30d"] == "-16.00%"


# Loop


def test_agent_calls_the_tool_and_answers(stored_values):
    client = FakeLLMClient(tool_call("get_indicators", {"asset": "BTC-USD", "as_of": None}), message("Done."))

    result = run_agent("How is BTC?", CONTEXT, client, MODEL)

    assert result["answer"] == "Done."
    assert result["stop_reason"] == "end_turn"
    assert result["call_log"][0]["tool"] == "get_indicators"
    assert result["call_log"][0]["arguments"] == {"asset": "BTC-USD", "as_of": None}
    assert result["call_log"][0]["result"]["status"] == "success"
    # The observation answers the call with the same id
    assert client.calls[1]["input"][-1]["call_id"] == "call_1"
    # Tokens of both calls
    assert (result["input_tokens"], result["output_tokens"]) == (200, 20)
    assert result["cost_usd"] == pytest.approx((200 * 0.75 + 20 * 4.50) / 1_000_000)


def test_unknown_tool_goes_back_to_the_llm():
    client = FakeLLMClient(tool_call("get_news", {}), message("I have no news."))

    result = run_agent("Any news?", CONTEXT, client, MODEL)

    assert result["call_log"][0]["result"]["status"] == "unknown_tool"
    assert result["call_log"][0]["result"]["available_tools"] == list(TOOL_REGISTRY)
    assert result["answer"] == "I have no news."


def test_budget_ends_with_an_answer_and_no_open_call(stored_values):
    client = FakeLLMClient(tool_call("get_indicators", {"asset": "BTC-USD", "as_of": None}))

    result = run_agent("How is BTC?", CONTEXT, client, MODEL, max_tool_calls=2)

    assert len(result["call_log"]) == 2
    assert result["stop_reason"] == "max_tool_calls"
    assert result["answer"] == "Answer with what I have."
    assert [call["tool_choice"] for call in client.calls] == ["auto", "auto", "none"]


def test_history_continues_the_conversation():
    client = FakeLLMClient(message("First."), message("Second."))

    first = run_agent("One?", CONTEXT, client, MODEL)
    second = run_agent("Two?", CONTEXT, client, MODEL, history=first["history"])

    sent = client.calls[1]["input"]
    assert "Today is 2025-03-01" in sent[0]["content"]
    assert [item["content"] for item in sent if isinstance(item, dict) and item["role"] == "user"] == ["One?", "Two?"]
    # The first history was not changed by the second question
    assert len(first["history"]) == 3
    assert len(second["history"]) == 5


# Analogs


@pytest.fixture
def market():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=300)
    indicators = pd.DataFrame(rng.normal(size=(300, 3)), index=dates, columns=PROFILE_COLUMNS)
    closes = pd.Series(100 * np.exp(rng.normal(0, 0.02, 300).cumsum()), index=dates)
    return indicators, closes


def test_analogs_never_use_anything_after_the_day(market):
    indicators, closes = market
    day = indicators.index[200]
    later = indicators.index > day
    changed_indicators, changed_closes = indicators.copy(), closes.copy()
    changed_indicators[later] *= 100
    changed_closes[later] *= 100

    result = compute_analogs(indicators, closes, day, (-0.02, 0.03))
    changed = compute_analogs(changed_indicators, changed_closes, day, (-0.02, 0.03))

    assert result["date"] == day
    assert result["analog_dates"].equals(changed["analog_dates"])
    assert result["analogs"] == changed["analogs"]
    assert result["base_rate"] == changed["base_rate"]
    # The outcome of every candidate was already known on the day
    assert result["analog_dates"].max() <= day - pd.Timedelta(days=7)
    assert result["n_candidates"] == 201 - 7


def test_analogs_are_the_closest_profiles(market):
    indicators, closes = market
    day = indicators.index[200]
    twin = indicators.index[50]
    indicators.loc[twin] = indicators.loc[day]

    result = compute_analogs(indicators, closes, day, (-0.02, 0.03), k=1)

    assert list(result["analog_dates"]) == [twin]


def test_analogs_need_enough_history(market):
    indicators, closes = market

    assert compute_analogs(indicators, closes, indicators.index[20], (-0.02, 0.03)) is None


def test_summarize_outcomes_shares_and_median():
    summary = summarize_outcomes(pd.Series([-0.10, 0.0, 0.01, 0.10]), (-0.02, 0.03))

    assert summary == {"down": 0.25, "neutral": 0.5, "up": 0.25, "median_return": 0.005}


# Grounded analysis


def test_parse_hunch_rejects_a_high_confidence():
    assert parse_hunch("### 4. Hunch\n**down** (confidence: low)\nText") == ("down", "low")
    assert parse_hunch("### 4. Hunch\n**up** (confidence: high)\nText") is None
    assert parse_hunch("No hunch here.") is None


@pytest.mark.parametrize(
    ("momentum", "precedent", "model", "hunch"),
    [
        ("up", "up", "up", ("up", "moderate")),
        ("down", "up", "up", ("up", "low")),
        ("down", "down", "not up", ("down", "moderate")),
        ("down", "down", "up", ("down", "low")),
        ("down", "up", "not up", ("sideways", "low")),
    ],
)
def test_the_hunch_follows_from_the_sources(momentum, precedent, model, hunch):
    call_log = [
        {"result": {"momentum_points_to": momentum}},
        {"result": {"precedent_points_to": precedent}},
        {"result": {"model_points_to": model}},
    ]

    assert expected_hunch(call_log) == hunch


def test_analysis_without_its_tools_is_refused():
    client = FakeLLMClient(message("### 4. Hunch\n**up** (confidence: low)"))

    result = run_grounded_analysis("BTC-USD", CONTEXT, client, MODEL)

    assert result["stop_reason"] == "missing_required_tools"


def play_analysis(monkeypatch, *answers):
    """Run an analysis with fake tools whose sources disagree: the rule gives sideways and low."""
    for spec in TOOL_REGISTRY.values():
        result = {"status": "success", "momentum_points_to": "up", "precedent_points_to": "down", "model_points_to": "not up"}
        monkeypatch.setitem(spec, "handler", lambda context, result=result, **kwargs: result)
    arguments = {"asset": "BTC-USD", "as_of": None}
    client = FakeLLMClient(
        tool_call("get_indicators", arguments),
        tool_call("get_historical_analogs", arguments),
        tool_call("get_prediction", arguments),
        tool_call("search_kb", {"query": "limitations"}),
        *[message(answer) for answer in answers],
    )

    return run_grounded_analysis("BTC-USD", CONTEXT, client, MODEL), client


RIGHT_HUNCH = "### 4. Hunch\n**sideways** (confidence: low)"
WRONG_HUNCH = "### 4. Hunch\n**up** (confidence: low)"


def test_analysis_adds_the_disclaimer_and_restores_the_rules(monkeypatch):
    result, client = play_analysis(monkeypatch, RIGHT_HUNCH)

    assert result["stop_reason"] == "end_turn"
    assert result["hunch"] == ("sideways", "low")
    assert result["answer"].endswith(DISCLAIMER)
    assert "### 4. Hunch" in client.calls[0]["input"][0]["content"]
    assert "### 4. Hunch" not in result["history"][0]["content"]


def test_the_code_writes_the_end_of_the_analysis(monkeypatch):
    result, _ = play_analysis(monkeypatch, f"{RIGHT_HUNCH}\n\nMomentum, precedent and model all point up.")

    assert "all point up" not in result["answer"]
    assert "Where each source points: momentum: up, precedent: down, model: not up." in result["answer"]


def test_a_wrong_hunch_is_corrected_once(monkeypatch):
    result, client = play_analysis(monkeypatch, WRONG_HUNCH, RIGHT_HUNCH)

    assert result["stop_reason"] == "end_turn"
    assert result["hunch"] == ("sideways", "low")
    assert len(result["call_log"]) == 4
    # Four tool calls, the wrong answer and the corrected one
    assert result["input_tokens"] == 600


def test_a_hunch_that_stays_wrong_is_refused(monkeypatch):
    result, _ = play_analysis(monkeypatch, WRONG_HUNCH)

    assert result["stop_reason"] == "invalid_hunch"


# Checks of the evaluation


def test_evaluation_checks_catch_each_kind_of_mistake():
    call_log = [
        {"tool": "search_kb", "arguments": {"query": "x"}, "result": {"chunks": [{"chunk_id": "a_1:b-c", "text": "up 5%"}]}},
        {
            "tool": "get_indicators",
            "arguments": {"asset": "BTC-USD", "as_of": None},
            "result": {"date": "2025-03-01", "values": {"drawdown_30d": "-37.12%"}},
        },
    ]

    assert check_tools(call_log, ["search_kb", "get_indicators(BTC-USD)"], ["get_prediction"])
    assert not check_tools(call_log, ["get_indicators(ETH-USD)"], [])
    assert not check_tools(call_log, [], ["search_kb"])
    assert check_citations("Text [a_1:b-c].", call_log)
    assert not check_citations("Text [a_1:invented].", call_log)
    assert not check_citations("Text [implemented].", call_log)
    assert check_percentages("A fall of 37,12%.", call_log)
    assert not check_percentages("A fall of 37.1%.", call_log)
    assert check_dates(call_log, "2025-03-01")
    assert not check_dates(call_log, "2025-02-28")
    assert not check_dates([{"result": {"last_analog": "2025-02-25"}}], "2025-03-01")


def test_evaluation_questions_use_tools_that_exist():
    for question in load_questions():
        for name in question["expected_tools"] + question["forbidden_tools"]:
            assert name.split("(")[0] in TOOL_REGISTRY


# Which model and which test results existed on a date


def make_models(champion_until="2026-12-12", evaluated_until="2023-12-31"):
    """Registered models without MLflow: only their metadata matters to these tests."""
    def metadata(alias, labels_known_until, last_example_date):
        return {
            "alias": alias,
            "labels_known_until": labels_known_until,
            "last_example_date": last_example_date,
            "model_version": "1",
        }

    return RegisteredModels(
        champion="champion model",
        champion_metadata=metadata("champion", champion_until, "2026-12-05"),
        evaluated="evaluated model",
        evaluated_metadata=metadata("evaluated", evaluated_until, "2023-12-24"),
    )


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        ("2026-12-12", "champion"),
        # After the champion's last example, but before its labels were known
        ("2026-12-08", "evaluated"),
        ("2024-06-01", "evaluated"),
        ("2023-12-31", "evaluated"),
        ("2023-12-30", None),
        ("2022-06-01", None),
    ],
)
def test_a_model_is_used_only_after_all_its_labels_were_known(day, expected):
    chosen = choose_model(make_models(), pd.Timestamp(day))

    assert (chosen[0] if chosen else None) == expected


def test_test_results_are_hidden_before_they_were_known():
    context = SimpleNamespace(models=make_models(), candidate_metrics={})

    result = summarize_evaluation(context, "BTC-USD", date(2026, 12, 11))

    assert result == {
        "status": "not_available_on_date",
        "message": "The test results end on 2026-12-05; they were not known on 2026-12-11.",
    }


def test_test_results_are_given_once_known():
    names = ["logreg_binary", "always_buy", "pred1_manual_momentum_30d"]
    metrics = {
        name: {f"test_{metric}_btc": value for metric in ["auc", "cagr", "sharpe", "max_drawdown"]}
        for name, value in zip(names, [0.6, 0.1, 0.2])
    }
    context = SimpleNamespace(models=make_models(), candidate_metrics=metrics)

    result = summarize_evaluation(context, "BTC-USD", date(2026, 12, 12))

    assert result["status"] == "available"
    assert result["test_period"] == "2024-01-01 to 2026-12-05"
    assert result["verdicts"][0] == "On BTC-USD, the model did better than buy-and-hold (Sharpe 0.60 against 0.10)."


def test_prediction_without_an_available_model_is_no_data(monkeypatch):
    unavailable = {"date": date(2023, 6, 1), "available": False, "needs_labels_until": "2023-12-31"}
    monkeypatch.setattr(tools, "predict_latest", lambda *args, **kwargs: unavailable)
    context = SimpleNamespace(as_of_cap=date(2023, 6, 1), prices=None, models=None)

    result = execute_tool("get_prediction", '{"asset": "BTC-USD", "as_of": null}', context)

    assert result["status"] == "no_data"
    assert result["message"] == (
        "No model trained only on data known on 2023-06-01: the earliest available model needs labels until 2023-12-31."
    )
    assert "p_up" not in result
