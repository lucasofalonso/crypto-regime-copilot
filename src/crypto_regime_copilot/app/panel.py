"""
HTML of the panel "How the answer was built".

It shows the call_log, which is what the agent really did, and not what the
LLM says it did: first a summary of the numbers, then every call, folded. Every text is escaped, because part of it comes from the LLM.
"""

import json
from html import escape
from typing import Any

from crypto_regime_copilot.app.summary import build_summary, list_sources

EMPTY_PANEL = (
    '<div class="empty"><h3>How the answer was built</h3>'
    "<p>Ask a question. Each tool that the agent calls appears here, with its arguments and its result.</p></div>"
)
WAITING_PANEL = '<div class="empty"><h3>Working…</h3><p>The agent is calling its tools.</p></div>'

STOP_REASONS = {
    "end_turn": "the agent finished by itself",
    "max_tool_calls": "the budget of tool calls ended",
    "missing_required_tools": "a required tool was not used",
}

# A failed check hides the analysis and shows one of these instead
ANALYSIS_WARNINGS = {
    "missing_required_tools": (
        "⚠️ The analysis was discarded: the agent did not use all its sources (indicators, precedent, model and "
        "notes) with success. The panel shows what it called. Try again."
    ),
}


def render_fields(fields: dict[str, Any]) -> str:
    items = "".join(f"<dt>{escape(str(name))}</dt><dd>{escape(str(value))}</dd>" for name, value in fields.items())

    return f'<dl class="fields">{items}</dl>'


def summarize_result(tool: str, result: dict[str, Any]) -> dict[str, Any]:
    """
    Choose the few fields of a tool result that explain the answer.

    Args:
        tool: Name of the tool.
        result: Its result, successful or not.

    Returns:
        Names and values to show. The complete result stays one click away.
    """
    if result["status"] != "success":
        return {key: value for key, value in result.items() if key != "status"}

    if tool == "search_kb":
        # The notes found and their similarity to the query
        return {chunk["chunk_id"]: f"{chunk['similarity']:.2f}" for chunk in result["chunks"]}

    if tool == "get_indicators":
        return {"date": result["date"], **result["values"]}

    if tool == "get_prediction":
        return {
            "date": f"{result['date']} ({result['period']})",
            "P(up)": result["p_up"],
            "signal": result["signal"],
            "model": result["model"],
        }

    if tool == "get_historical_analogs":
        up = result["next_7_days"]["up_weeks"]
        return {
            "similar days": result["n_analogs"],
            "up weeks after them": f"{up['analogs']} (all days: {up['base_rate']})",
            "reading": result["precedent_reading"],
        }

    return {}


def render_call(number: int, entry: dict[str, Any]) -> str:
    """Render one tool call: arguments, status, summary and the complete result, folded."""
    arguments = json.dumps(entry["arguments"], ensure_ascii=False)
    result = entry["result"]
    status = result["status"]
    tone = "info" if status == "success" else "exclude"

    # The most important thing to see about the date limit is when it acted
    requested, used = result.get("as_of_requested"), result.get("as_of_used")
    capped = ""
    if requested and requested != used:
        capped = f'<div class="alert">Asked for {escape(requested)}, limited to {escape(used)} by the code.</div>'

    return (
        '<div class="card"><div class="panel-head">'
        f"<b>{number}. {escape(entry['tool'])}</b>"
        f'<span class="pill {tone}">{escape(status)}</span></div>'
        f'<p class="query">{escape(arguments)}</p>{capped}'
        f"{render_fields(summarize_result(entry['tool'], result))}"
        "<details><summary>Complete result</summary>"
        f"<pre>{escape(json.dumps(result, ensure_ascii=False, indent=2))}</pre></details></div>"
    )


# Discreet color of each reading, from the palette of the app
TONES = {
    "positive": "up",
    "leans up": "up",
    "hold": "up",
    "negative": "down",
    "leans down": "down",
    "cash": "flat",
    "mixed": "flat",
}


def render_card(card: dict[str, Any]) -> str:
    note = f'<p class="card-note">{escape(card["note"])}</p>' if card.get("note") else ""

    return (
        f'<div class="card summary {TONES.get(card["reading"], "none")}">'
        f'<div class="panel-head"><b>{escape(card["title"])}</b>'
        f'<span class="pill reading">{escape(card["reading"])}</span></div>'
        f"{render_fields(card['fields'])}{note}"
        f'<p class="card-source">Source: {escape(card["source"])}</p></div>'
    )


def render_sources(sources: dict[str, list[str]]) -> str:
    notes = ", ".join(escape(note) for note in sources["notes"]) or "none"

    return (
        '<div class="card"><b>Sources consulted</b>'
        f"{render_fields({'tools': ', '.join(sources['tools']) or 'none', 'notes': notes})}</div>"
    )


def render_panel(result: dict[str, Any]) -> str:
    """
    Render what happened in the last turn, the summary first.

    Args:
        result: Result of run_agent or run_grounded_analysis, or a recorded one.

    Returns:
        HTML with the summary cards, the evidence summary of an analysis, the
        sources consulted and, folded, the cost and every tool call.
    """
    summary = build_summary(result["call_log"])
    parts = []
    if summary:
        parts.append(f'<p class="summary-head">{escape(summary["asset"])} · {escape(summary["date"])}</p>')
        parts.extend(render_card(card) for card in summary["cards"])
    if result.get("evidence"):
        evidence = " ".join(escape(sentence) for sentence in result["evidence"])
        parts.append(f'<div class="card"><b>Evidence summary</b><p>{evidence}</p></div>')
    parts.append(render_sources(list_sources(result["call_log"])))

    cost = "unknown" if result["cost_usd"] is None else f"US$ {result['cost_usd']:.4f}"
    stop_reason = result["stop_reason"]
    details = render_fields({
        "analysis date": result["as_of_cap"],
        "stop reason": f"{stop_reason}: {STOP_REASONS.get(stop_reason, '')}",
        "tokens": f"{result['input_tokens']:,} in, {result['output_tokens']:,} out",
        "cost": cost,
    })
    calls = "".join(render_call(number, entry) for number, entry in enumerate(result["call_log"], start=1))
    parts.append(
        '<details class="run-details"><summary>Tool calls, tokens and cost</summary>'
        f'<div class="card">{details}</div>{calls or "<p>No tool was called.</p>"}</details>'
    )

    return f'<div class="panel">{"".join(parts)}</div>'
