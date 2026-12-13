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
from crypto_regime_copilot.agent.context import AgentContext, build_agent_context
from crypto_regime_copilot.agent.loop import run_agent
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


def check_citations(answer: str, call_log: list[dict[str, Any]]) -> bool:
    """Everything in square brackets is a chunk_id that search_kb really returned."""
    found = {
        chunk["chunk_id"]
        for entry in call_log
        if entry["tool"] == "search_kb"
        for chunk in entry["result"].get("chunks", [])
    }

    return set(CITATION_PATTERN.findall(answer)) <= found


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
        "citations": check_citations(answer, call_log),
        "numbers": check_percentages(answer, call_log),
        "dates": check_dates(call_log, result["as_of_cap"]),
        "finished": result["stop_reason"] == "end_turn",
        "content": check_text(answer, question["must_match"]),
    }
    if question["kind"] == "analysis":
        checks["content"] = check_analysis(result)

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

        run = run_grounded_analysis if question["kind"] == "analysis" else run_agent
        result = run(question["question"], session, client, model)
        result.pop("history")
        results.append({
            "id": question["id"],
            "question": question["question"],
            "checks": check_result(question, result),
            **result,
        })

    return results
