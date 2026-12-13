"""
Where the answers of the interface come from: the real agent or a file.

Both classes have the same methods, so the interface does not need to know
which one it is using. Nothing here imports Gradio.
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from crypto_regime_copilot.agent.analysis import run_grounded_analysis
from crypto_regime_copilot.agent.context import AgentContext, build_agent_context
from crypto_regime_copilot.agent.evaluation import load_questions
from crypto_regime_copilot.agent.loop import run_agent
from crypto_regime_copilot.paths import RECORDED_ANSWERS_PATH
from crypto_regime_copilot.rag.base import get_llm_client, get_llm_model

# Questions of the evaluation shown as examples: one per kind of answer
# (concept, current values, forecast, model against a baseline, two tools)
EXAMPLE_IDS = ["1", "2", "3", "4", "5"]

ASSETS = ["BTC-USD", "ETH-USD"]
# Name on the screen and name sent to the LLM
LANGUAGES = {"English": "English", "Português": "Brazilian Portuguese"}


def get_example_questions() -> list[str]:
    """Take the example questions from the evaluation, so the interface shows what was really tested."""
    return [question["question"] for question in load_questions() if question["id"] in EXAMPLE_IDS]


def name_analysis(asset: str, language: str) -> str:
    """Build the message that represents a grounded analysis in the chat and in the recorded file."""
    return f"Grounded analysis of {asset} ({language})"


class LiveBackend:
    """Answer with the real agent: needs the API key, the database and the registered models."""

    def __init__(self) -> None:
        self.base_context = build_agent_context()
        self.client = get_llm_client()
        self.model = get_llm_model()
        self.last_date = self.base_context.as_of_cap.isoformat()
        self.examples = get_example_questions()
        # One session per date, shared by everyone who picks that date
        self.get_session = lru_cache(maxsize=32)(self._build_session)

    def _build_session(self, as_of: str) -> AgentContext:
        return build_agent_context(date.fromisoformat(as_of), base=self.base_context)

    def ask(self, question: str, as_of: str, history: list[Any] | None, asset: str = ASSETS[0]) -> dict[str, Any]:
        session = self.get_session(as_of)
        return run_agent(question, session, self.client, self.model, history=history, default_asset=asset)

    def analyze(self, asset: str, language: str, as_of: str) -> dict[str, Any]:
        return run_grounded_analysis(
            asset, self.get_session(as_of), self.client, self.model, language=LANGUAGES[language]
        )


class RecordedBackend:
    """Answer with what the real agent said when scripts/record_demo.py ran: needs only the file."""

    def __init__(self, path: Path = RECORDED_ANSWERS_PATH) -> None:
        entries = json.loads(path.read_text(encoding="utf-8"))
        self.answers = {(entry["as_of_cap"], entry["question"]): entry for entry in entries}
        self.dates = sorted({entry["as_of_cap"] for entry in entries}, reverse=True)
        self.last_date = self.dates[0]
        self.examples = list(dict.fromkeys(e["question"] for e in entries if e["kind"] == "question"))

    def ask(self, question: str, as_of: str, history: list[Any] | None, asset: str = ASSETS[0]) -> dict[str, Any]:
        # A recorded answer has no history, and was recorded with the first asset as the default
        return {**self.answers[as_of, question], "history": None}

    def analyze(self, asset: str, language: str, as_of: str) -> dict[str, Any]:
        return self.ask(name_analysis(asset, language), as_of, None)
