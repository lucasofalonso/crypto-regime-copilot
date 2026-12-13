"""
Summary cards of one answer: what the tools returned, without the LLM.

Pure functions, without Gradio, so the cards can be tested. They read only the
call_log of the answer they belong to: a value never comes from an earlier one.
"""

from typing import Any

NOT_AVAILABLE = "Not available"
NOT_CONSULTED = "This answer did not consult this source."

DATA_TOOLS = ["get_indicators", "get_prediction", "get_historical_analogs"]

# Where each statement of a card comes from, shown on the card
SOURCES = {
    "get_indicators": "Stored indicators (v1), computed from daily closes",
    "get_historical_analogs": "The 30 most similar past days, against every past day",
    "get_prediction": "Regime model: binary logistic regression on price and volume features",
}

# Name of the model in each alias, for the reader
MODEL_ALIASES = {
    "champion": "final model, trained on every day with a known outcome",
    "evaluated": "the model of the test, trained until the end of 2023",
}


def find_asset(call_log: list[dict[str, Any]]) -> str | None:
    """Asset of the last successful data call: the one the answer is about."""
    assets = [
        entry["arguments"]["asset"]
        for entry in call_log
        if entry["tool"] in DATA_TOOLS
        and isinstance(entry["arguments"], dict)
        and entry["result"].get("status") == "success"
    ]

    return assets[-1] if assets else None


def find_result(call_log: list[dict[str, Any]], tool: str, asset: str) -> dict[str, Any] | None:
    """Last result of a tool for an asset, successful or not; None if it was not called."""
    results = [
        entry["result"]
        for entry in call_log
        if entry["tool"] == tool and isinstance(entry["arguments"], dict) and entry["arguments"].get("asset") == asset
    ]

    return results[-1] if results else None


def describe_missing(result: dict[str, Any] | None) -> str:
    """Say why a card has no values: the source was not consulted, or it answered with an error."""
    if result is None:
        return NOT_CONSULTED

    return result.get("message", result["status"])


def momentum_card(result: dict[str, Any] | None) -> dict[str, Any]:
    card = {"title": "Recent momentum", "source": SOURCES["get_indicators"], "reading": NOT_AVAILABLE}
    names = ["return_7d", "return_30d", "drawdown_30d"]
    if result is None or result["status"] != "success":
        return {**card, "fields": dict.fromkeys(names, NOT_AVAILABLE), "note": describe_missing(result)}

    return {**card, "reading": result["momentum_30d"], "fields": {name: result["values"][name] for name in names}}


def model_card(result: dict[str, Any] | None) -> dict[str, Any]:
    card = {"title": "Model signal", "source": SOURCES["get_prediction"], "reading": NOT_AVAILABLE}
    names = ["P(up)", "signal", "horizon"]
    if result is None or result["status"] != "success":
        return {**card, "fields": dict.fromkeys(names, NOT_AVAILABLE), "note": describe_missing(result)}

    return {
        **card,
        "source": f"{card['source']}; {MODEL_ALIASES[result['model_alias']]} (version {result['model_version']})",
        "reading": result["signal"],
        "fields": {"P(up)": result["p_up"], "signal": result["signal"], "horizon": f"{result['horizon_days']} days"},
        "note": "P(up) is not a calibrated score: it only ranks days against the 0.5 threshold.",
    }


def outcomes_card(result: dict[str, Any] | None) -> dict[str, Any]:
    card = {"title": "Historical outcomes", "source": SOURCES["get_historical_analogs"], "reading": NOT_AVAILABLE}
    names = ["down weeks", "neutral weeks", "up weeks"]
    if result is None or result["status"] != "success":
        return {**card, "fields": dict.fromkeys(names, NOT_AVAILABLE), "note": describe_missing(result)}

    weeks = result["next_7_days"]
    fields = {
        f"{regime} weeks": f"{weeks[f'{regime}_weeks']['analogs']} vs {weeks[f'{regime}_weeks']['base_rate']}"
        for regime in ["down", "neutral", "up"]
    }

    return {**card, "reading": result["precedent_reading"], "fields": fields, "note": "similar days vs all days"}


def build_summary(call_log: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Gather the numbers of an answer into three cards.

    Args:
        call_log: Calls of one answer.

    Returns:
        asset, date and cards (momentum, model and historical outcomes), each
        with a title, its source, a reading and fields. A tool that was not
        called, or failed, gives "Not available". None when no data tool
        succeeded, as in a conceptual question.
    """
    asset = find_asset(call_log)
    if asset is None:
        return None

    results = {tool: find_result(call_log, tool, asset) for tool in DATA_TOOLS}
    dates = [result["date"] for result in results.values() if result and result.get("status") == "success"]

    return {
        "asset": asset,
        "date": dates[0],
        "cards": [
            momentum_card(results["get_indicators"]),
            model_card(results["get_prediction"]),
            outcomes_card(results["get_historical_analogs"]),
        ],
    }


def list_sources(call_log: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The tools called and the notes they returned, in order and without repeats."""
    tools = list(dict.fromkeys(entry["tool"] for entry in call_log))
    notes = [
        chunk["chunk_id"]
        for entry in call_log
        if entry["tool"] == "search_kb"
        for chunk in entry["result"].get("chunks", [])
    ]

    return {"tools": tools, "notes": list(dict.fromkeys(notes))}
