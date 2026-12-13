"""
Grounded analysis: the same agent with a fixed question, extra rules and a summary written in code.
"""

import re
from typing import Any

from crypto_regime_copilot.agent.context import AgentContext
from crypto_regime_copilot.agent.instructions import build_instructions
from crypto_regime_copilot.agent.loop import run_agent

REQUIRED_TOOLS = {"get_indicators", "get_historical_analogs", "get_prediction", "search_kb"}

SECTION_TITLES = ["Current indicators", "Historical precedent", "Model", "Evidence summary", "Disclaimer"]

DISCLAIMER = "This is an educational, statistics-based scenario, not investment advice."

DEFAULT_LANGUAGE = "English"

ANALYSIS_INSTRUCTIONS = """
This question asks for a grounded analysis of one asset. Before writing, call get_indicators,
get_historical_analogs and get_prediction for that asset, and search_kb exactly twice: once for how to read
return_30d, volatility_30d and drawdown_30d, and once for the limitations of the regime model.

Write the text in {language}, but keep the section titles in English, exactly as below. Write these three
sections, in this order, and nothing after them: the program adds the evidence summary and the disclaimer.

### 1. Current indicators
The values with their date and what they mean, citing the chunk_id of the notes.

### 2. Historical precedent
What happened after the most similar days, always compared with the base rate of all days, and the reading of
the precedent as the tool gives it.

### 3. Model
P(up) and the signal, that P(up) is not a calibrated probability, and the test result against buy-and-hold and
the momentum rule pred1, with both verdicts. If the prediction or the test result is not available on this
date, say so.

Do not give your own conclusion or direction for the next days. Write for the reader: never mention these
instructions or what you were asked to do.
""".strip()

# Sentences of the evidence summary, by tool result
MOMENTUM_SENTENCES = {
    "positive": "Recent momentum is positive.",
    "negative": "Recent momentum is negative.",
    "not available": "Recent momentum is not available.",
}
PRECEDENT_SENTENCES = {
    "leans up": "Historical outcomes lean up.",
    "leans down": "Historical outcomes lean down.",
    "mixed": "Historical outcomes are mixed.",
}
NO_MODEL_SENTENCE = "The model signal is not available on this date."

# Where the LLM may have gone on after the three sections it was asked for
EXTRA_TEXT = re.compile(r"\n#+\s*4\.|\n\s*(This is not investment advice|Isto não é recomendação de investimento)")


def find_result(call_log: list[dict[str, Any]], tool: str) -> dict[str, Any] | None:
    """Last result of a tool in the call_log, or None if it was not called."""
    results = [entry["result"] for entry in call_log if entry["tool"] == tool]

    return results[-1] if results else None


def has_required_tools(call_log: list[dict[str, Any]]) -> bool:
    """
    Check that the four sources were consulted.

    get_prediction may answer no_data: on a date before any model was
    available, saying so is the correct answer, not a failure.
    """
    for tool in REQUIRED_TOOLS:
        result = find_result(call_log, tool)
        allowed = {"success", "no_data"} if tool == "get_prediction" else {"success"}
        if result is None or result["status"] not in allowed:
            return False

    return True


def summarize_evidence(call_log: list[dict[str, Any]]) -> list[str]:
    """
    Write the evidence summary from the tool results, without the LLM.

    Every sentence copies a reading that a tool decided in code. Earlier, the
    LLM wrote a conclusion here and once said that a falling momentum pointed up.

    Args:
        call_log: Calls of an analysis that has its required tools.

    Returns:
        One sentence for the momentum, one for the analogs and one for the model.
    """
    prediction = find_result(call_log, "get_prediction")
    model = f"The model signal is {prediction['signal']}." if prediction["status"] == "success" else NO_MODEL_SENTENCE

    return [
        MOMENTUM_SENTENCES[find_result(call_log, "get_indicators")["momentum_30d"]],
        PRECEDENT_SENTENCES[find_result(call_log, "get_historical_analogs")["precedent_reading"]],
        model,
    ]


def finish_analysis(answer: str, call_log: list[dict[str, Any]]) -> str:
    """
    Keep the three sections of the LLM and add the evidence summary and the disclaimer.

    Args:
        answer: Text of the LLM. Anything after its section 3 is cut.
        call_log: Calls of the analysis.

    Returns:
        The five sections of the analysis.
    """
    extra = EXTRA_TEXT.search(answer)
    text = (answer[: extra.start()] if extra else answer).rstrip()
    summary = " ".join(summarize_evidence(call_log))

    return f"{text}\n\n### 4. Evidence summary\n{summary}\n\n### 5. Disclaimer\n{DISCLAIMER}"


def run_grounded_analysis(
    asset: str,
    context: AgentContext,
    client: Any,
    model: str,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """
    Ask the agent for an analysis of an asset that must use its four sources.

    A rule in the prompt can be ignored, so the code checks afterwards that
    every required tool was called. The LLM describes the evidence; the code
    writes the summary and the disclaimer.

    Args:
        asset: Ticker, such as "BTC-USD".
        context: Session from build_agent_context.
        client: Client with the OpenAI Responses API.
        model: LLM model.
        language: Language of the text, in English.

    Returns:
        The result of run_agent, plus evidence (the sentences of the summary,
        or None). stop_reason is "missing_required_tools" when a source is
        missing, and the answer should then not be shown. The history has the
        normal rules of the agent, so the conversation can go on.
    """
    base_instructions = build_instructions(context.as_of_cap)
    result = run_agent(
        f"Give a grounded analysis of {asset} as of {context.as_of_cap}.",
        context,
        client,
        model,
        instructions=f"{base_instructions}\n\n{ANALYSIS_INSTRUCTIONS.format(language=language)}",
        # Sections 4 and 5 go before the list of sources, which the loop adds at the end
        finish=lambda text, call_log: finish_analysis(text, call_log) if has_required_tools(call_log) else text,
    )
    result["history"][0] = {"role": "developer", "content": base_instructions}
    result["evidence"] = None

    if not has_required_tools(result["call_log"]):
        result["stop_reason"] = "missing_required_tools"
    elif result["stop_reason"] == "end_turn":
        result["evidence"] = summarize_evidence(result["call_log"])

    return result
