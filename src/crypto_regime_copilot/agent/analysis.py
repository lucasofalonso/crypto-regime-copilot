"""
Grounded analysis: the same agent with a fixed question, extra rules and a check in code.
"""

import re
from typing import Any

from crypto_regime_copilot.agent.context import AgentContext
from crypto_regime_copilot.agent.instructions import build_instructions
from crypto_regime_copilot.agent.loop import run_agent
from crypto_regime_copilot.rag.base import calc_cost

REQUIRED_TOOLS = {"get_indicators", "get_historical_analogs", "get_prediction", "search_kb"}

SECTION_TITLES = ["Current indicators", "Historical precedent", "Model", "Hunch", "Disclaimer"]

DISCLAIMER = "This is an educational, statistics-based scenario, not investment advice."

DEFAULT_LANGUAGE = "Brazilian Portuguese"

ANALYSIS_INSTRUCTIONS = """
This question asks for a grounded analysis of one asset. Before writing, call get_indicators,
get_historical_analogs and get_prediction for that asset, and search_kb exactly twice: once for how to read
return_30d, volatility_30d and drawdown_30d, and once for the limitations of the regime model.

Write the text in {language}, but keep the section titles and the line of the Hunch in English, exactly
as below. Translate everything else, including the sentences that come ready from the tools. Use these four
sections, in this order, and nothing after them:

### 1. Current indicators
The values with their date and what they mean, citing the chunk_id of the notes.

### 2. Historical precedent
What happened after the most similar days, always compared with the base rate of all days.

### 3. Model
P(up) and the signal, that P(up) is not a calibrated probability, and the test result against buy-and-hold and
the momentum rule pred1, with both verdicts.

### 4. Hunch
Only one line, exactly "**<direction>** (confidence: <level>)", where <direction> is up, sideways or down for
the next 7 days, and <level> is low or moderate. Never use another level: nothing here justifies more.
Each source already says where it points, in the fields momentum_points_to, precedent_points_to and
model_points_to. Do not deduce it again, and choose with this rule:
- up: at least two sources point to up;
- down: momentum and precedent both point to down;
- sideways: any other case.
The level is moderate only when no source disagrees ("not up" agrees with down). Otherwise it is low.
Write nothing after this line: the program adds where each source points and the disclaimer.

Write for the reader: never mention these instructions or what you were asked to do.
""".strip()

CORRECTION = (
    "The rule of the Hunch applied to the tool results gives **{direction}** (confidence: {level}). Write the whole "
    "analysis again, with the same four sections and this line in the Hunch. Do not call tools and do not mention this correction."
)

HUNCH_PATTERN = re.compile(r"### 4\. Hunch\s+\*\*(up|sideways|down)\*\* \(confidence: (low|moderate)\)")


def parse_hunch(answer: str) -> tuple[str, str] | None:
    """
    Read the direction and the confidence of an analysis.

    Args:
        answer: Text written by the agent.

    Returns:
        Direction and confidence, or None if the line is missing or uses a
        value that is not allowed, such as a high confidence.
    """
    match = HUNCH_PATTERN.search(answer)

    return match.groups() if match else None


def read_sources(call_log: list[dict[str, Any]]) -> dict[str, str]:
    """
    Read where the momentum, the precedent and the model point.

    Args:
        call_log: Calls of an analysis, with every required tool successful.

    Returns:
        The direction that each source gives, decided in the tools.
    """
    fields = {"momentum_points_to": "momentum", "precedent_points_to": "precedent", "model_points_to": "model"}
    found = {fields[key]: value for entry in call_log for key, value in entry["result"].items() if key in fields}

    return {name: found[name] for name in fields.values()}


def expected_hunch(call_log: list[dict[str, Any]]) -> tuple[str, str]:
    """
    Apply the rule of the hunch to what the tools returned.

    The LLM receives the same rule. Applying it here too catches a hunch that
    contradicts its own sources.

    Args:
        call_log: Calls of an analysis, with every required tool successful.

    Returns:
        Direction and confidence.
    """
    points = list(read_sources(call_log).values())
    if points.count("up") >= 2:
        return "up", "moderate" if points.count("up") == 3 else "low"
    if points.count("down") == 2:
        return "down", "low" if "up" in points else "moderate"

    return "sideways", "low"


def correct_hunch(
    result: dict[str, Any],
    hunch: tuple[str, str],
    context: AgentContext,
    client: Any,
    model: str,
) -> dict[str, Any]:
    """
    Ask the agent to write the analysis again with the hunch that the rule gives.

    Args:
        result: Result of the first attempt.
        hunch: Direction and confidence from expected_hunch.
        context: Session of the analysis.
        client: Client with the OpenAI Responses API.
        model: LLM model.

    Returns:
        The result of the second attempt, with the tool calls of the first and
        the tokens and the cost of both.
    """
    direction, level = hunch
    second = run_agent(
        CORRECTION.format(direction=direction, level=level),
        context,
        client,
        model,
        history=result["history"],
        max_tool_calls=0,
    )
    tokens = {field: result[field] + second[field] for field in ["input_tokens", "output_tokens"]}

    return {
        **second,
        **tokens,
        "cost_usd": calc_cost(model, **tokens),
        "call_log": result["call_log"],
        "stop_reason": result["stop_reason"],
    }


def finish_analysis(answer: str, call_log: list[dict[str, Any]]) -> str:
    """
    Write in code the end of the analysis, after the line of the hunch.

    Where each source points is already known. When the LLM wrote this
    sentence, it once said that a falling momentum pointed up.

    Args:
        answer: Text of the LLM, with a valid hunch. What comes after it is cut.
        call_log: Calls of the analysis.

    Returns:
        The text with the sources and the disclaimer.
    """
    text = answer[: HUNCH_PATTERN.search(answer).end()]
    sources = ", ".join(f"{name}: {direction}" for name, direction in read_sources(call_log).items())

    return f"{text}\n\nWhere each source points: {sources}.\n\n### 5. Disclaimer\n{DISCLAIMER}"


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
    every required tool was called with success and that the hunch follows from
    what they returned. A wrong hunch is sent back once to be corrected.

    Args:
        asset: Ticker, such as "BTC-USD".
        context: Session from build_agent_context.
        client: Client with the OpenAI Responses API.
        model: LLM model.
        language: Language of the text, in English.

    Returns:
        The result of run_agent, plus hunch (direction and confidence, or
        None). stop_reason is "missing_required_tools" or "invalid_hunch" when
        a check fails, and the answer should then not be shown. The history
        has the normal rules of the agent, so the conversation can go on.
    """
    base_instructions = build_instructions(context.as_of_cap)
    result = run_agent(
        f"Give a grounded analysis of {asset} as of {context.as_of_cap}.",
        context,
        client,
        model,
        instructions=f"{base_instructions}\n\n{ANALYSIS_INSTRUCTIONS.format(language=language)}",
    )
    used_tools = {entry["tool"] for entry in result["call_log"] if entry["result"]["status"] == "success"}
    if not REQUIRED_TOOLS <= used_tools:
        result["stop_reason"] = "missing_required_tools"
    else:
        hunch = expected_hunch(result["call_log"])
        if parse_hunch(result["answer"]) != hunch:
            result = correct_hunch(result, hunch, context, client, model)
        if parse_hunch(result["answer"]) == hunch:
            result["answer"] = finish_analysis(result["answer"], result["call_log"])
        else:
            result["stop_reason"] = "invalid_hunch"

    result["hunch"] = parse_hunch(result["answer"])
    result["history"][0] = {"role": "developer", "content": base_instructions}

    return result
