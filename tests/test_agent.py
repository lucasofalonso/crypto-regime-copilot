import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError

from crypto_regime_copilot.agent import tools
from crypto_regime_copilot.agent.analogs import PROFILE_COLUMNS, compute_analogs, read_precedent, summarize_outcomes
from crypto_regime_copilot.agent.analysis import DISCLAIMER, run_grounded_analysis
from crypto_regime_copilot.agent.citations import SOURCES_HEADER, cite_sources
from crypto_regime_copilot.agent.context import cap_date
from crypto_regime_copilot.agent.evaluation import (
    check_availability,
    check_cards,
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


def test_analysis_without_its_tools_is_refused():
    client = FakeLLMClient(message("### 1. Current indicators\nText"))

    result = run_grounded_analysis("BTC-USD", CONTEXT, client, MODEL)

    assert result["stop_reason"] == "missing_required_tools"
    assert result["evidence"] is None


TOOL_RESULTS = {
    "get_indicators": {"status": "success", "momentum_30d": "negative"},
    "get_historical_analogs": {"status": "success", "precedent_reading": "mixed"},
    "get_prediction": {"status": "success", "signal": "cash"},
    "search_kb": {"status": "success", "chunks": []},
}


def play_analysis(monkeypatch, answer, results=TOOL_RESULTS):
    """Run an analysis with fake tools that return fixed readings."""
    for name, spec in TOOL_REGISTRY.items():
        monkeypatch.setitem(spec, "handler", lambda context, result=results[name], **kwargs: result)
    arguments = {"asset": "BTC-USD", "as_of": None}
    client = FakeLLMClient(
        tool_call("get_indicators", arguments),
        tool_call("get_historical_analogs", arguments),
        tool_call("get_prediction", arguments),
        tool_call("search_kb", {"query": "limitations"}),
        message(answer),
    )

    return run_grounded_analysis("BTC-USD", CONTEXT, client, MODEL), client


SECTIONS = "### 1. Current indicators\nA\n\n### 2. Historical precedent\nB\n\n### 3. Model\nC"


def test_the_code_writes_the_evidence_summary_and_the_disclaimer(monkeypatch):
    result, client = play_analysis(monkeypatch, SECTIONS)

    summary = "Recent momentum is negative. Historical outcomes are mixed. The model signal is cash."
    assert result["stop_reason"] == "end_turn"
    assert result["answer"] == f"{SECTIONS}\n\n### 4. Evidence summary\n{summary}\n\n### 5. Disclaimer\n{DISCLAIMER}"
    assert "### 3. Model" in client.calls[0]["input"][0]["content"]
    assert "### 3. Model" not in result["history"][0]["content"]


def test_what_the_llm_writes_after_its_sections_is_cut(monkeypatch):
    answer = f"{SECTIONS}\n\n### 4. Hunch\nEverything points up.\n\nThis is not investment advice."

    result, _ = play_analysis(monkeypatch, answer)

    assert "points up" not in result["answer"]
    assert result["answer"].count("not investment advice") == 1


def test_an_unavailable_model_is_a_valid_answer(monkeypatch):
    results = {**TOOL_RESULTS, "get_prediction": {"status": "no_data", "message": "No model"}}

    result, _ = play_analysis(monkeypatch, SECTIONS, results)

    assert result["stop_reason"] == "end_turn"
    assert result["evidence"][2] == "The model signal is not available on this date."


def test_a_failed_source_refuses_the_analysis(monkeypatch):
    results = {**TOOL_RESULTS, "get_historical_analogs": {"status": "no_data", "message": "Not enough history"}}

    result, _ = play_analysis(monkeypatch, SECTIONS, results)

    assert result["stop_reason"] == "missing_required_tools"


@pytest.mark.parametrize(
    ("analogs", "reading"),
    [
        # Fewer up weeks than usual, but because there were more neutral ones, not more down ones
        ({"down": 0.33, "neutral": 0.47, "up": 0.20}, "mixed"),
        ({"down": 0.20, "neutral": 0.33, "up": 0.47}, "leans up"),
        ({"down": 0.47, "neutral": 0.33, "up": 0.20}, "leans down"),
        # More up weeks, but also more down weeks
        ({"down": 0.40, "neutral": 0.13, "up": 0.47}, "mixed"),
        # Up 9 points above the base rate: below the threshold
        ({"down": 0.30, "neutral": 0.28, "up": 0.42}, "mixed"),
    ],
)
def test_the_precedent_reading_is_symmetric(analogs, reading):
    base_rate = {"down": 0.33, "neutral": 0.34, "up": 0.33}

    assert read_precedent(analogs, base_rate) == reading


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
    assert check_percentages("A fall of 37,12%.", call_log)
    assert not check_percentages("A fall of 37.1%.", call_log)
    assert check_dates(call_log, "2025-03-01")
    assert not check_dates(call_log, "2025-02-28")
    assert not check_dates([{"result": {"last_analog": "2025-02-25"}}], "2025-03-01")


def prediction_entry(day, labels_known_until, evaluation):
    result = {
        "status": "success",
        "asset": "BTC-USD",
        "date": day,
        "as_of_used": day,
        "p_up": "0.582",
        "signal": "hold",
        "horizon_days": 7,
        "model_alias": "evaluated",
        "model_version": "7",
        "model_labels_known_until": labels_known_until,
        "evaluation": evaluation,
    }
    return {"tool": "get_prediction", "arguments": {"asset": "BTC-USD", "as_of": day}, "result": result}


HIDDEN = {"status": "not_available_on_date", "message": "The test results end on 2026-12-05."}
KNOWN = {"status": "available", "test_period": "2024-01-01 to 2026-12-05", "verdicts": {}}


@pytest.mark.parametrize(
    "day, labels_known_until, evaluation, valid",
    [
        ("2025-03-01", "2023-12-31", HIDDEN, True),
        ("2025-03-01", "2026-12-12", HIDDEN, False),  # the model did not exist yet
        ("2025-03-01", "2023-12-31", KNOWN, False),  # the test results did not exist yet
        ("2026-12-12", "2026-12-12", KNOWN, True),
        ("2026-12-12", "2026-12-12", {"status": "not_available_on_date", "verdicts": {}}, False),
    ],
)
def test_availability_check_catches_models_and_results_from_the_future(day, labels_known_until, evaluation, valid):
    assert check_availability([prediction_entry(day, labels_known_until, evaluation)]) is valid


def test_cards_check_compares_the_cards_with_the_tool_results(monkeypatch):
    entry = prediction_entry("2025-03-01", "2023-12-31", HIDDEN)
    assert check_cards([entry])

    # A card that rounds 0.582 to 0.58 shows a number that no tool wrote
    rounded = {"asset": "BTC-USD", "date": "2025-03-01", "cards": [{"fields": {"P(up)": "0.58"}}]}
    monkeypatch.setattr("crypto_regime_copilot.agent.evaluation.build_summary", lambda call_log: rounded)
    assert not check_cards([entry])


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


# Default asset and the text of the answers


def test_the_selected_asset_reaches_the_llm_as_a_default():
    client = FakeLLMClient(message("BTC is in a downtrend."))

    run_agent("How is it doing today?", CONTEXT, client, MODEL, default_asset="ETH-USD")

    sent = client.calls[0]["input"][-1]["content"]
    assert sent == "How is it doing today?\n\nDefault asset: ETH-USD. If the question names another asset, use that one."


def test_without_a_selected_asset_the_question_goes_as_it_is():
    client = FakeLLMClient(message("Answer."))

    run_agent("How is BTC doing today?", CONTEXT, client, MODEL)

    assert client.calls[0]["input"][-1]["content"] == "How is BTC doing today?"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "It is not available.\n\nIf you want, I can give you drawdown_30d instead. This is not investment advice.",
            "It is not available.\n\nThis is not investment advice.",
        ),
        (
            "O ETH está fraco.\n\nSe quiser, posso comparar com o BTC.\n\nIsto não é recomendação de investimento.",
            "O ETH está fraco.\n\nIsto não é recomendação de investimento.",
        ),
        ("Nothing to remove. This is not investment advice.", "Nothing to remove. This is not investment advice."),
    ],
)
def test_offers_to_do_more_are_removed(answer, expected):
    client = FakeLLMClient(message(answer))

    assert run_agent("Question?", CONTEXT, client, MODEL)["answer"] == expected


# Numbered citations


def search_entry(*chunk_ids):
    chunks = [
        {"chunk_id": chunk_id, "source": f"kb/indicators/{chunk_id.split(':')[0]}.md", "section": "Pitfalls", "text": "x " * 100}
        for chunk_id in chunk_ids
    ]
    return {"tool": "search_kb", "arguments": {"query": "q"}, "result": {"status": "success", "chunks": chunks}}


def test_citations_are_numbered_in_order_with_their_sources():
    call_log = [search_entry("a:one", "b:two")]

    answer, removed = cite_sources("First [b:two]. Then [a:one; b:two]. Again [b:two].", call_log)

    body, sources = answer.split(SOURCES_HEADER)
    assert body.strip() == "First [1]. Then [2, 1]. Again [1]."
    assert sources.index("[1] kb/indicators/b.md — Pitfalls") < sources.index("[2] kb/indicators/a.md")
    assert removed == []


def test_a_citation_of_a_chunk_not_returned_is_removed_and_fails_the_check():
    call_log = [search_entry("a:one")]

    answer, removed = cite_sources("Text [a:invented]. Also [implemented].", call_log)

    assert answer == "Text. Also."
    assert removed == ["a:invented", "implemented"]
    assert not check_citations({"answer": answer, "removed_citations": removed})


def test_numbered_citations_with_their_sources_pass_the_check():
    answer, removed = cite_sources("Text [a:one].", [search_entry("a:one")])

    assert check_citations({"answer": answer, "removed_citations": removed})
    assert not check_citations({"answer": answer.replace("Text [1]", "Text [2]"), "removed_citations": removed})


def test_an_answer_without_citations_has_no_sources():
    assert cite_sources("Text.", []) == ("Text.", [])


def test_the_sources_come_after_the_disclaimer_of_an_analysis(monkeypatch):
    results = {**TOOL_RESULTS, "search_kb": {"status": "success", "chunks": search_entry("drawdown_30d:pitfalls")["result"]["chunks"]}}
    answer = (
        "### 1. Current indicators\nDown [drawdown_30d:pitfalls].\n\n### 2. Historical precedent\nMixed.\n\n"
        "### 3. Model\nCash."
    )

    result, _ = play_analysis(monkeypatch, answer, results)

    body, sources = result["answer"].split(SOURCES_HEADER)
    assert body.rstrip().endswith(DISCLAIMER)
    assert "Down [1]." in body
    assert "[1] kb/indicators/drawdown_30d.md" in sources
