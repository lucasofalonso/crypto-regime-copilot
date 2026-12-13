"""Tests of the summary cards, with tool results written by hand."""

from crypto_regime_copilot.app.summary import NOT_AVAILABLE, NOT_CONSULTED, build_summary, list_sources

ARGUMENTS = {"asset": "BTC-USD", "as_of": None}

INDICATORS = {
    "status": "success",
    "asset": "BTC-USD",
    "date": "2026-12-12",
    "momentum_30d": "negative",
    "values": {"return_1d": "0.50%", "return_7d": "-3.10%", "return_30d": "-20.00%", "drawdown_30d": "-25.40%"},
}
PREDICTION = {
    "status": "success",
    "asset": "BTC-USD",
    "date": "2026-12-12",
    "p_up": "0.405",
    "signal": "cash",
    "horizon_days": 7,
    "model_alias": "champion",
    "model_version": "8",
}
ANALOGS = {
    "status": "success",
    "asset": "BTC-USD",
    "date": "2026-12-12",
    "precedent_reading": "mixed",
    "next_7_days": {
        f"{regime}_weeks": {"analogs": analogs, "base_rate": base, "difference": "+0.00 percentage points"}
        for regime, analogs, base in [("down", "40.00%", "33.00%"), ("neutral", "30.00%", "34.00%"), ("up", "30.00%", "33.00%")]
    },
}
SEARCH = {"status": "success", "chunks": [{"chunk_id": "drawdown_30d:pitfalls"}, {"chunk_id": "return_30d:pitfalls"}]}


def call(tool, result, arguments=ARGUMENTS):
    return {"tool": tool, "arguments": arguments, "result": result}


def test_card_numbers_are_the_tool_outputs():
    call_log = [call("get_indicators", INDICATORS), call("get_prediction", PREDICTION), call("get_historical_analogs", ANALOGS)]

    summary = build_summary(call_log)

    momentum, model, outcomes = summary["cards"]
    assert (summary["asset"], summary["date"]) == ("BTC-USD", "2026-12-12")
    assert momentum["fields"] == {"return_7d": "-3.10%", "return_30d": "-20.00%", "drawdown_30d": "-25.40%"}
    assert momentum["reading"] == "negative"
    assert model["fields"] == {"P(up)": "0.405", "signal": "cash", "horizon": "7 days"}
    assert "version 8" in model["source"]
    assert outcomes["fields"]["down weeks"] == "40.00% vs 33.00%"
    assert outcomes["reading"] == "mixed"


def test_a_conceptual_question_has_no_cards():
    assert build_summary([call("search_kb", SEARCH, {"query": "drawdown"})]) is None


def test_a_missing_or_failed_tool_is_not_available():
    unavailable = {"status": "no_data", "message": "No model trained only on data known on 2023-06-01."}

    summary = build_summary([call("get_indicators", INDICATORS), call("get_prediction", unavailable)])

    _, model, outcomes = summary["cards"]
    assert set(model["fields"].values()) == {NOT_AVAILABLE}
    assert model["note"] == unavailable["message"]
    assert set(outcomes["fields"].values()) == {NOT_AVAILABLE}
    assert outcomes["note"] == NOT_CONSULTED


def test_cards_follow_the_asset_of_the_answer():
    eth = {**INDICATORS, "asset": "ETH-USD", "values": {**INDICATORS["values"], "return_7d": "9.99%"}}
    call_log = [call("get_indicators", INDICATORS), call("get_indicators", eth, {"asset": "ETH-USD", "as_of": None})]

    summary = build_summary(call_log)

    assert summary["asset"] == "ETH-USD"
    assert summary["cards"][0]["fields"]["return_7d"] == "9.99%"


def test_sources_list_tools_and_notes_once():
    call_log = [call("search_kb", SEARCH, {"query": "a"}), call("search_kb", SEARCH, {"query": "b"}), call("get_indicators", INDICATORS)]

    assert list_sources(call_log) == {
        "tools": ["search_kb", "get_indicators"],
        "notes": ["drawdown_30d:pitfalls", "return_30d:pitfalls"],
    }
