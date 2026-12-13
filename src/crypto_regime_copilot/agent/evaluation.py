"""
Evaluation of the agent: a few realistic questions and checks made in code.

Every check reads the answer and the call_log (what the agent really did), so
no second LLM has to judge the first one.
"""

import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_regime_copilot.agent.analysis import SECTION_TITLES, run_grounded_analysis
from crypto_regime_copilot.agent.citations import split_sources
from crypto_regime_copilot.agent.context import AgentContext, build_agent_context
from crypto_regime_copilot.agent.loop import run_agent
from crypto_regime_copilot.app.summary import NOT_AVAILABLE, build_summary
from crypto_regime_copilot.models.dataset import HORIZON_DAYS
from crypto_regime_copilot.paths import KB_DIR

AGENT_QUESTIONS_PATH = KB_DIR / "eval" / "agent_questions.csv"

# Anything in square brackets that is not a markdown link must be a citation
CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\](?!\()")
PERCENT_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s?%")

# Fields of a tool result that say which day the data comes from. The test
# period of the model is not one of them: it is reported on purpose, with a note
DATE_FIELDS = ["date", "as_of_used", "first_analog", "last_analog"]


def call_names(call_log: list[dict[str, Any]]) -> set[str]:
    """Name each call with and without its asset, such as get_indicators and get_indicators(BTC-USD)."""
    names = set()
    for entry in call_log:
        names.add(entry["tool"])
        if isinstance(entry["arguments"], dict) and "asset" in entry["arguments"]:
            names.add(f"{entry['tool']}({entry['arguments']['asset']})")

    return names


def check_tools(call_log: list[dict[str, Any]], expected: list[str], forbidden: list[str]) -> bool:
    """Every expected tool was called, and no forbidden one."""
    names = call_names(call_log)

    return set(expected) <= names and not set(forbidden) & names


def check_citations(result: dict[str, Any]) -> bool:
    """
    Every citation pointed to a chunk that search_kb returned, and every [n] has its source.

    A citation of a chunk that was not returned is removed from the answer
    (cite_sources), so it is counted from removed_citations.
    """
    body, sources = split_sources(result["answer"])
    cited = {int(number) for bracket in CITATION_PATTERN.findall(body) for number in re.findall(r"\d+", bracket)}
    listed = {int(number) for number in re.findall(r"^\[(\d+)\]", sources, re.MULTILINE)}
    only_numbers = all(re.fullmatch(r"\d+(, \d+)*", bracket) for bracket in CITATION_PATTERN.findall(body))

    return not result["removed_citations"] and only_numbers and cited == listed


def percentages(text: str) -> set[float]:
    """Read the percentages of a text without their sign: "a fall of 37%" and "-37%" are the same number."""
    return {float(number.replace(",", ".")) for number in PERCENT_PATTERN.findall(text)}


def check_percentages(answer: str, call_log: list[dict[str, Any]]) -> bool:
    """Every percentage of the answer appears in some tool result."""
    results = json.dumps([entry["result"] for entry in call_log], ensure_ascii=False)

    return percentages(answer) <= percentages(results)


def check_dates(call_log: list[dict[str, Any]], as_of_cap: str) -> bool:
    """
    No data comes from after the session date.

    For the analogs the limit is 7 days earlier, because their outcome must
    also be known on the session date.
    """
    cap = date.fromisoformat(as_of_cap)
    for entry in call_log:
        for field in DATE_FIELDS:
            if field in entry["result"]:
                limit = cap - timedelta(days=HORIZON_DAYS) if field.endswith("analog") else cap
                if date.fromisoformat(entry["result"][field]) > limit:
                    return False

    return True


def check_availability(call_log: list[dict[str, Any]]) -> bool:
    """
    Every prediction came from a model that existed on its date, with test results known then.

    A model existed on day D if all its labels were known on D. The test results
    were known 7 days after the last test day.
    """
    for entry in call_log:
        result = entry["result"]
        if entry["tool"] != "get_prediction" or result["status"] != "success":
            continue
        day = date.fromisoformat(result["as_of_used"])
        if date.fromisoformat(result["model_labels_known_until"]) > day:
            return False
        evaluation = result["evaluation"]
        if evaluation["status"] == "available":
            test_end = date.fromisoformat(evaluation["test_period"].split(" to ")[1])
            if test_end + timedelta(days=HORIZON_DAYS) > day:
                return False
        elif "verdicts" in evaluation or "strategies" in evaluation:
            return False

    return True


def list_values(result: Any) -> set[str]:
    """Every value of a tool result, nested ones included, written as text."""
    if isinstance(result, dict):
        return set().union(*(list_values(value) for value in result.values()))
    if isinstance(result, list):
        return set().union(*(list_values(value) for value in result))

    return {str(result)}


def check_cards(call_log: list[dict[str, Any]]) -> bool:
    """Every value on the summary cards is a whole value of some tool result, unchanged."""
    summary = build_summary(call_log)
    if summary is None:
        return True
    results = list_values([entry["result"] for entry in call_log])
    values = [
        value
        for card in summary["cards"]
        for field, value in card["fields"].items()
        # "40.00% vs 33.00%" joins two values of the tool, and "7 days" is built from horizon_days
        if field != "horizon" and value != NOT_AVAILABLE
    ]

    return all(part in results for value in values for part in value.split(" vs "))


def check_text(answer: str, patterns: list[str]) -> bool:
    """The answer says what the question requires (regular expressions, ignoring case)."""
    return all(re.search(pattern, answer, re.IGNORECASE) for pattern in patterns)


def check_analysis(result: dict[str, Any]) -> bool:
    """A grounded analysis has its five sections, in order, and an evidence summary."""
    positions = [
        result["answer"].find(f"### {number}. {title}") for number, title in enumerate(SECTION_TITLES, start=1)
    ]

    return -1 not in positions and positions == sorted(positions) and result["evidence"] is not None


def load_questions(path: Path = AGENT_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Read the questions, splitting the list columns."""
    questions = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    for question in questions:
        for column, separator in [("expected_tools", ";"), ("forbidden_tools", ";"), ("must_match", ";;")]:
            question[column] = [item for item in question[column].split(separator) if item]

    return questions


def check_result(question: dict[str, Any], result: dict[str, Any]) -> dict[str, bool]:
    """
    Run every check on one answer.

    Args:
        question: Row of load_questions.
        result: Result of run_agent or run_grounded_analysis.

    Returns:
        Name of each check and whether it passed.
    """
    answer, call_log = result["answer"], result["call_log"]
    checks = {
        "tools": check_tools(call_log, question["expected_tools"], question["forbidden_tools"]),
        "citations": check_citations(result),
        "numbers": check_percentages(answer, call_log),
        "dates": check_dates(call_log, result["as_of_cap"]),
        "availability": check_availability(call_log),
        "cards": check_cards(call_log),
        "finished": result["stop_reason"] == "end_turn",
        "content": check_text(answer, question["must_match"]),
    }
    if question["kind"] == "analysis":
        checks["content"] = check_analysis(result) and check_text(answer, question["must_match"])

    return checks


def evaluate_agent(
    questions: list[dict[str, Any]],
    context: AgentContext,
    client: Any,
    model: str,
) -> list[dict[str, Any]]:
    """
    Ask every question to the real agent and check the answers.

    Args:
        questions: Rows of load_questions.
        context: Session on the latest date. Questions with their own date
            get a session of their own, with the same models.
        client: Client with the OpenAI Responses API.
        model: LLM model.

    Returns:
        One dictionary per question with id, question, the checks and the
        fields of the agent's result, except the history.
    """
    results = []
    for question in questions:
        session = context
        if question["as_of_cap"]:
            session = build_agent_context(date.fromisoformat(question["as_of_cap"]), base=context)

        if question["kind"] == "analysis":
            result = run_grounded_analysis(question["question"], session, client, model)
        else:
            default_asset = question["default_asset"] or None
            result = run_agent(question["question"], session, client, model, default_asset=default_asset)
        result.pop("history")
        results.append({
            "id": question["id"],
            "question": question["question"],
            "checks": check_result(question, result),
            **result,
        })

    return results
