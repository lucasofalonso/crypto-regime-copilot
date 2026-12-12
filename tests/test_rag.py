from datetime import date
from types import SimpleNamespace

import pytest

from crypto_regime_copilot.features.market import INDICATOR_COLUMNS
from crypto_regime_copilot.rag.base import RAGBase, calc_cost, get_llm_model
from crypto_regime_copilot.rag.context import (
    NO_VALUES_TEXT,
    WARM_UP_TEXT,
    build_context,
    format_chunk,
    format_indicator,
    format_indicator_values,
)

CHUNKS = [
    {"chunk_id": "drawdown_30d:pitfalls", "status": "implemented", "text": "Drawdown text."},
    {"chunk_id": "max_drawdown:what-it-measures", "status": "planned", "text": "Max drawdown text."},
    {"chunk_id": "conventions:closed-utc-days", "status": None, "text": "Conventions text."},
]

VALUES = {
    "asset": "BTC-USD",
    "date": date(2026, 12, 8),
    "indicator_version": "v1",
    "return_1d": -0.002234,
    "return_7d": -0.206705,
    "return_30d": None,
    "volatility_30d": 0.040269,
    "drawdown_30d": -0.371237,
    "volume_zscore_30d": -0.523030,
}


class FakeLLMClient:
    """Records the messages it receives and answers with a fixed text."""

    def __init__(self):
        self.calls = []
        self.responses = self

    def create(self, model, input):
        self.calls.append({"model": model, "input": input})
        return SimpleNamespace(
            output_text="Fixed answer.",
            usage=SimpleNamespace(input_tokens=1_000, output_tokens=200),
        )


class FakeRAG(RAGBase):
    """Retrieval without database: fixed chunks and values."""

    def search(self, query, num_results=5):
        return CHUNKS[:num_results]

    def get_indicator_values(self, asset, as_of=None):
        return VALUES if asset == "BTC-USD" else None


def test_format_indicator_shows_fractions_as_percentages():
    assert format_indicator("drawdown_30d", -0.371237) == "-37.12%"
    assert format_indicator("volume_zscore_30d", -0.52303) == "-0.52"


def test_format_indicator_marks_volatility_as_daily():
    assert format_indicator("volatility_30d", 0.040269) == "4.03% (daily, not annualized)"


def test_format_indicator_turns_null_into_warm_up():
    assert format_indicator("return_30d", None) == WARM_UP_TEXT


def test_format_chunk_spells_out_statuses_without_a_value():
    implemented, planned, concept = (format_chunk(chunk) for chunk in CHUNKS)

    assert implemented.startswith("[drawdown_30d:pitfalls] (status: implemented)\n")
    assert planned.startswith("[max_drawdown:what-it-measures] (status: planned - not computed yet by this project)\n")
    model_feature = format_chunk({"chunk_id": "growth_Xd:pitfalls", "status": "model_feature", "text": "Growth text."})
    assert model_feature.startswith("[growth_Xd:pitfalls] (status: model_feature - computed for the regime model, not stored: no value available)\n")
    # Concept notes have no status: only the id
    assert concept.startswith("[conventions:closed-utc-days]\n")


def test_format_indicator_values_lists_every_indicator_under_a_dated_header():
    lines = format_indicator_values(VALUES).split("\n")

    assert lines[0] == "## Indicator values (BTC-USD, 2026-12-08, indicator_version v1)"
    assert [line.split(":")[0] for line in lines[1:]] == INDICATOR_COLUMNS
    assert f"return_30d: {WARM_UP_TEXT}" in lines


def test_format_indicator_values_without_a_row():
    assert format_indicator_values(None) == f"## Indicator values\n{NO_VALUES_TEXT}"


def test_build_context_puts_the_knowledge_base_before_the_values():
    context = build_context(CHUNKS, VALUES)

    assert context.startswith("## Knowledge base\n\n[drawdown_30d:pitfalls]")
    assert context.index("[conventions:closed-utc-days]") < context.index("## Indicator values (BTC-USD")


def test_calc_cost_uses_the_price_per_million_tokens():
    assert calc_cost("gpt-5.4-mini", 1_000_000, 1_000_000) == pytest.approx(0.75 + 4.50)
    assert calc_cost("unknown-model", 1_000, 200) is None


def test_get_llm_model_rejects_an_empty_value(monkeypatch):
    # An existing variable, even empty, is not overwritten by the .env file
    monkeypatch.setenv("LLM_MODEL", "")

    with pytest.raises(ValueError, match="LLM_MODEL"):
        get_llm_model()


def test_rag_base_fails_before_calling_the_llm():
    client = FakeLLMClient()
    rag = RAGBase(client, model="gpt-5.4-mini")

    with pytest.raises(NotImplementedError):
        rag.rag("What does drawdown_30d mean?", "BTC-USD")
    assert client.calls == []


def test_rag_sends_instructions_and_prompt_and_reports_its_sources():
    client = FakeLLMClient()
    rag = FakeRAG(client, instructions="Rules.", model="gpt-5.4-mini")

    result = rag.rag("What does drawdown_30d mean?", "BTC-USD")

    messages = client.calls[0]["input"]
    assert messages[0] == {"role": "developer", "content": "Rules."}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == result["prompt"]
    assert result["prompt"].startswith("QUESTION: What does drawdown_30d mean?\n\nCONTEXT:\n## Knowledge base")

    assert result["answer"] == "Fixed answer."
    assert result["chunk_ids"] == [chunk["chunk_id"] for chunk in CHUNKS]
    assert result["indicator_date"] == date(2026, 12, 8)
    assert result["cost_usd"] == pytest.approx((1_000 * 0.75 + 200 * 4.50) / 1_000_000)


def test_rag_without_indicator_values_says_so_in_the_prompt():
    rag = FakeRAG(FakeLLMClient(), model="gpt-5.4-mini")

    result = rag.rag("What does drawdown_30d mean?", "BTC")

    assert result["indicator_date"] is None
    assert NO_VALUES_TEXT in result["prompt"]
